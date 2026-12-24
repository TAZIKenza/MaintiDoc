"""Fine-tuning du reranker avec un vrai jeu de validation.

Entraînement : pages 2, 3, 4. Validation : pages 5 et 6 (jamais apprises).
"""
import json
import random
import sys
from pathlib import Path
from urllib.request import urlopen

from validate_reranker_data import load_benchmark_questions, normalize_text

ROOT = Path(__file__).resolve().parents[1]
ANCIEN = ROOT / "data" / "reranker" / "annotations.jsonl"
NOUVEAU = ROOT / "data" / "reranker" / "annotations_v2.jsonl"
SORTIE = ROOT / "models" / "reranker-finetuned-v2"
RAPPORT = ROOT / "reports" / "finetuning_v2.json"
BASE = "BAAI/bge-reranker-v2-m3"
PAGES_VALIDATION = {5, 6}

# (question, passage qui contient la réponse). À RELIRE avant de lancer.
QUESTIONS = [
    ("Combien de contrôleurs possède la baie SAN-LAB 2000 ?", "page_0002_table_01"),
    ("Sous quelle forme le stockage est-il présenté aux hôtes ?", "page_0002_text"),
    ("Quels contrôles préalables concernent la sauvegarde ?", "page_0002_text"),
    ("Quelles actions en production sont exclues pour cet équipement ?", "page_0002_table_01"),
    ("À quoi correspond un WWPN ?", "page_0003_table_01"),
    ("Que désigne le LUN masking ?", "page_0003_table_01"),
    ("Qu'est-ce qu'une carte HBA ?", "page_0003_table_01"),
    ("Avec quoi comparer le zoning lors d'une perte de chemin ?", "page_0003_text"),
    ("Qui doit valider avant de modifier le réseau FC ?", "page_0003_text"),
    ("Que surveiller sur un volume LUN lent ?", "page_0004_table_01"),
    ("Quel symptôme indique une perte de liaison de l'enceinte ?", "page_0004_table_01"),
    ("Faut-il lancer une reconstruction automatique pour un disque en alerte ?", "page_0004_text"),
    ("Quelles données relever sur l'alerte d'un disque fragile ?", "page_0004_text"),
    ("Que veut dire le code AL-04 ?", "page_0005_table_01"),
    ("Quelle couleur a l'état nominal AL-00 ?", "page_0005_table_01"),
    ("Qui contacter en priorité si un volume est indisponible ?", "page_0005_table_01"),
    ("Une image d'un panneau suffit-elle pour trouver la panne ?", "page_0005_text"),
    ("Peut-on appliquer les couleurs du simulateur à une vraie baie ?", "page_0005_text"),
    ("Quelle information noter en premier lors du traitement d'une alerte ?", "page_0006_text"),
    ("Que faire si des alertes se contredisent ?", "page_0006_text"),
    ("L'assistant a-t-il le droit de supprimer un LUN ?", "page_0006_table_01"),
    ("La lecture des journaux autorisés demande-t-elle un contrôle d'accès ?", "page_0006_table_01"),
]


def page(element_id):
    return int(element_id.split("_")[1])


def groupe(element_id):
    return "validation" if page(element_id) in PAGES_VALIDATION else "train"


def preparer_donnees():
    anciens = [
        json.loads(ligne)
        for ligne in ANCIEN.read_text(encoding="utf-8-sig").splitlines()
        if ligne.strip()
    ]
    passages = {a["positive_element_id"]: a["positive"] for a in anciens}
    questions = [(a["query"], a["positive_element_id"]) for a in anciens] + QUESTIONS
    interdites = load_benchmark_questions()
    hasard = random.Random(42)
    exemples = []

    for question, bon in questions:
        if normalize_text(question) in interdites:
            raise ValueError(f"Question du benchmark : {question}")

        # Passage faux : même groupe, mais autre page.
        faux = sorted(
            e for e in passages
            if groupe(e) == groupe(bon) and page(e) != page(bon)
        )

        for mauvais in hasard.sample(faux, 2):
            exemples.append({
                "query": question,
                "positive": passages[bon],
                "negative": passages[mauvais],
                "positive_element_id": bon,
                "negative_element_id": mauvais,
                "split": groupe(bon),
            })

    NOUVEAU.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in exemples),
        encoding="utf-8",
    )
    return exemples


def evaluer(modele, exemples):
    """Part des cas où le bon passage a un meilleur score que le mauvais."""
    bons = modele.predict([(e["query"], e["positive"][:700]) for e in exemples])
    faux = modele.predict([(e["query"], e["negative"][:700]) for e in exemples])
    ecarts = [float(b) - float(f) for b, f in zip(bons, faux)]
    return {
        "exactitude": sum(e > 0 for e in ecarts) / len(ecarts),
        "ecart_moyen": sum(ecarts) / len(ecarts),
    }


def envoyer_mlflow(resultats):
    try:
        urlopen("http://localhost:5000/health", timeout=3)
        import mlflow

        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("MaintiDoc-Reranker")
        with mlflow.start_run(run_name="reranker-v2"):
            mlflow.log_params({"base_model": BASE, "epochs": 1, "lr": 1e-5})
            for nom in ("avant", "apres"):
                for cle, valeur in resultats[nom].items():
                    mlflow.log_metric(f"{nom}_{cle}", valeur)
    except Exception as erreur:
        print("MLflow ignoré :", type(erreur).__name__)


def main():
    exemples = preparer_donnees()
    train = [e for e in exemples if e["split"] == "train"]
    validation = [e for e in exemples if e["split"] == "validation"]
    print(f"Train : {len(train)} | Validation : {len(validation)}")

    if "--verifier" in sys.argv:
        return

    if SORTIE.exists():
        raise SystemExit(f"Le dossier existe déjà : {SORTIE}")

    import torch
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    random.seed(42)
    torch.manual_seed(42)
    modele = CrossEncoder(BASE, device="cpu", max_length=512)
    resultats = {"avant": evaluer(modele, validation)}
    print("Avant :", resultats["avant"])

    paires = []
    for e in train:
        paires.append(InputExample(texts=[e["query"], e["positive"]], label=1.0))
        paires.append(InputExample(texts=[e["query"], e["negative"]], label=0.0))

    chargeur = DataLoader(
        paires, shuffle=True, batch_size=2,
        collate_fn=modele.smart_batching_collate,
    )
    modele.fit(
        train_dataloader=chargeur,
        epochs=1,
        activation_fct=torch.nn.Identity(),
        warmup_steps=max(1, len(chargeur) // 10),
        optimizer_params={"lr": 1e-5},
        use_amp=False,
    )

    resultats["apres"] = evaluer(modele, validation)
    print("Après :", resultats["apres"])

    modele.save_pretrained(str(SORTIE))
    RAPPORT.parent.mkdir(exist_ok=True)
    RAPPORT.write_text(json.dumps(resultats, indent=2), encoding="utf-8")
    envoyer_mlflow(resultats)
    print("Modèle :", SORTIE)


if __name__ == "__main__":
    main()