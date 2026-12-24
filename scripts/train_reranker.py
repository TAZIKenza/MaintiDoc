import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "data" / "reranker" / "annotations.jsonl"
OUTPUT_DIR = ROOT_DIR / "models" / "reranker-finetuned"

BASE_MODEL = "BAAI/bge-reranker-v2-m3"

EPOCHS = 1
BATCH_SIZE = 2
LEARNING_RATE = 1e-5
MAX_LENGTH = 512
SEED = 42

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)
MLFLOW_EXPERIMENT = "MaintiDoc-Reranker"


def load_training_examples():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET_PATH}"
        )

    examples = []

    with DATASET_PATH.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            item = json.loads(line)

            if item.get("split") != "train":
                continue

            query = item["query"].strip()
            positive = item["positive"].strip()
            negative = item["negative"].strip()

            if not query or not positive or not negative:
                raise ValueError(
                    f"Exemple incomplet à la ligne {line_number}."
                )

            examples.append(
                InputExample(
                    guid=f"{item['topic']}-positive",
                    texts=[query, positive],
                    label=1.0,
                )
            )

            examples.append(
                InputExample(
                    guid=f"{item['topic']}-negative",
                    texts=[query, negative],
                    label=0.0,
                )
            )

    if not examples:
        raise ValueError("Aucun exemple d'entraînement disponible.")

    return examples


def compute_model_hash(model_dir):
    digest = hashlib.sha256()

    files = sorted(
        path for path in model_dir.rglob("*")
        if path.is_file() and path.name != "training_metadata.json"
    )

    for path in files:
        digest.update(
            path.relative_to(model_dir).as_posix().encode("utf-8")
        )

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

    return digest.hexdigest()


def train():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Le dossier de sortie existe déjà : {OUTPUT_DIR}\n"
            "Aucun fichier ne sera écrasé. "
            "Choisir explicitement un autre dossier avant de continuer."
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    random.seed(SEED)
    torch.manual_seed(SEED)

    with mlflow.start_run(run_name="reranker-training") as run:
        started_at = time.perf_counter()

        examples = load_training_examples()
        training_pairs = len(examples) // 2

        mlflow.log_params({
            "base_model": BASE_MODEL,
            "dataset": str(DATASET_PATH.relative_to(ROOT_DIR)),
            "training_pairs": training_pairs,
            "binary_examples": len(examples),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
            "device": "cpu",
            "seed": SEED,
            "validation_used": False,
        })

        print("\n========== DATASET ==========")
        print(f"Paires d'entraînement : {training_pairs}")
        print(f"Exemples binaires : {len(examples)}")
        print(f"Batch size : {BATCH_SIZE}")
        print(f"Epochs : {EPOCHS}")

        generator = torch.Generator()
        generator.manual_seed(SEED)

        model = CrossEncoder(
            BASE_MODEL,
            device="cpu",
            max_length=MAX_LENGTH,
        )

        if model.num_labels != 1:
            raise ValueError(
                f"Une sortie est attendue, obtenu : {model.num_labels}"
            )

        train_dataloader = DataLoader(
            examples,
            shuffle=True,
            batch_size=BATCH_SIZE,
            collate_fn=model.smart_batching_collate,
            generator=generator,
        )

        warmup_steps = max(
            1,
            int(len(train_dataloader) * 0.1),
        )

        mlflow.log_param("warmup_steps", warmup_steps)
        mlflow.set_tags({
            "project": "MaintiDoc",
            "task": "reranker-fine-tuning",
            "validation_status": "no_independent_validation",
        })

        print("\n========== CONFIGURATION ==========")
        print(f"Modèle initial : {BASE_MODEL}")
        print(f"Device : {model.device}")
        print(f"Longueur maximale : {MAX_LENGTH}")
        print(f"Learning rate : {LEARNING_RATE}")
        print(f"Warmup steps : {warmup_steps}")
        print(f"Sortie : {OUTPUT_DIR}")

        print("\n========== ENTRAÎNEMENT ==========")

        model.fit(
            train_dataloader=train_dataloader,
            evaluator=None,
            epochs=EPOCHS,
            activation_fct=torch.nn.Identity(),
            warmup_steps=warmup_steps,
            optimizer_params={"lr": LEARNING_RATE},
            weight_decay=0.01,
            output_path=None,
            save_best_model=False,
            use_amp=False,
            show_progress_bar=True,
        )

        training_duration = time.perf_counter() - started_at

        print("\n========== SAUVEGARDE ==========")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

        model.save_pretrained(
            str(OUTPUT_DIR),
            create_model_card=False,
            safe_serialization=True,
        )

        model_hash = compute_model_hash(OUTPUT_DIR)
        created_at = datetime.now(timezone.utc).isoformat()
        model_version = (
            "reranker-" +
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )

        metadata = {
            "base_model": BASE_MODEL,
            "dataset": str(DATASET_PATH.relative_to(ROOT_DIR)),
            "training_pairs": training_pairs,
            "binary_examples": len(examples),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_length": MAX_LENGTH,
            "device": "cpu",
            "seed": SEED,
            "validation_used": False,
            "evaluation_note": (
                "Experimental pilot. The dataset comes from one fictional "
                "manual and does not provide an independent validation set."
            ),
            "created_at": created_at,
            "model_version": model_version,
            "model_sha256": model_hash,
            "mlflow_run_id": run.info.run_id,
        }

        metadata_path = OUTPUT_DIR / "training_metadata.json"

        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        mlflow.log_metrics({
            "training_pairs": training_pairs,
            "binary_examples": len(examples),
            "training_duration_seconds": training_duration,
        })

        mlflow.set_tags({
            "model_version": model_version,
            "model_sha256": model_hash,
        })

        mlflow.log_artifacts(
            str(OUTPUT_DIR),
            artifact_path="reranker",
        )

        print("\n========== MLFLOW ==========")
        print("Tracking URI :", MLFLOW_TRACKING_URI)
        print("Run ID :", run.info.run_id)
        print("Model version :", model_version)
        print("Model SHA-256 :", model_hash)
        print("Durée :", round(training_duration, 2), "secondes")

        print("\nModèle sauvegardé :", OUTPUT_DIR)
        print("Métadonnées :", metadata_path)
        print("Entraînement terminé.")


if __name__ == "__main__":
    train()
