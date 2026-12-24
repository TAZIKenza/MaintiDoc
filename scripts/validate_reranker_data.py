import ast
import json
import re
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "data" / "reranker" / "annotations.jsonl"
BENCHMARK_PATH = ROOT_DIR / "scripts" / "evaluate_retrieval.py"

ALLOWED_ELEMENT_IDS = {
    f"page_{page:04d}_{kind}"
    for page in range(2, 7)
    for kind in ("table_01", "text")
}

REQUIRED_FIELDS = {
    "query",
    "positive",
    "negative",
    "positive_element_id",
    "negative_element_id",
    "topic",
    "split",
    "rationale",
}

TEXT_FIELDS = REQUIRED_FIELDS - {"split"}
ALLOWED_SPLITS = {"train", "validation"}


def normalize_text(value):
    return re.sub(r"\s+", " ", value.strip().casefold())


def load_benchmark_questions():
    source = BENCHMARK_PATH.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BENCHMARK":
                    benchmark = ast.literal_eval(node.value)
                    return {
                        normalize_text(item["question"])
                        for item in benchmark
                    }

    raise ValueError("Constante BENCHMARK introuvable.")


def validate_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET_PATH}"
        )

    benchmark_questions = load_benchmark_questions()

    records = []
    errors = []
    seen_examples = set()
    split_by_element = {}

    with DATASET_PATH.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                errors.append(f"Ligne {line_number} : ligne vide.")
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(
                    f"Ligne {line_number} : JSON invalide ({exc})."
                )
                continue

            if not isinstance(item, dict):
                errors.append(
                    f"Ligne {line_number} : un objet JSON est attendu."
                )
                continue

            missing = REQUIRED_FIELDS - item.keys()
            if missing:
                errors.append(
                    f"Ligne {line_number} : champs manquants "
                    f"{sorted(missing)}."
                )
                continue

            invalid_fields = []

            for field in TEXT_FIELDS:
                if not isinstance(item[field], str) or not item[field].strip():
                    invalid_fields.append(field)

            if invalid_fields:
                errors.append(
                    f"Ligne {line_number} : champs texte invalides "
                    f"{sorted(invalid_fields)}."
                )
                continue

            if not isinstance(item["split"], str) or item["split"] not in ALLOWED_SPLITS:
                errors.append(
                    f"Ligne {line_number} : split invalide."
                )
                continue

            positive_id = item["positive_element_id"]
            negative_id = item["negative_element_id"]

            if positive_id not in ALLOWED_ELEMENT_IDS:
                errors.append(
                    f"Ligne {line_number} : passage positif non autorisé "
                    f"'{positive_id}'."
                )

            if negative_id not in ALLOWED_ELEMENT_IDS:
                errors.append(
                    f"Ligne {line_number} : passage négatif non autorisé "
                    f"'{negative_id}'."
                )

            if positive_id == negative_id:
                errors.append(
                    f"Ligne {line_number} : passages positif et négatif identiques."
                )

            normalized_query = normalize_text(item["query"])

            if normalized_query in benchmark_questions:
                errors.append(
                    f"Ligne {line_number} : question exacte déjà présente "
                    "dans le benchmark."
                )

            example_key = (
                normalized_query,
                positive_id,
                negative_id,
            )

            if example_key in seen_examples:
                errors.append(
                    f"Ligne {line_number} : exemple dupliqué."
                )
            seen_examples.add(example_key)

            for element_id in (positive_id, negative_id):
                if element_id not in ALLOWED_ELEMENT_IDS:
                    continue

                previous_split = split_by_element.get(element_id)

                if previous_split and previous_split != item["split"]:
                    errors.append(
                        f"Ligne {line_number} : fuite entre splits pour "
                        f"le passage '{element_id}'."
                    )
                else:
                    split_by_element[element_id] = item["split"]

            records.append(item)

    if not records:
        errors.append("Le dataset ne contient aucun exemple valide.")

    if records:
        splits = {item["split"] for item in records}

        # if splits != ALLOWED_SPLITS:
        #     errors.append(
        #         "Les deux splits train et validation doivent être présents."
        #     )
        if "train" not in splits or not splits.issubset(ALLOWED_SPLITS):
            errors.append(
                "Le split train est obligatoire. Le split validation est facultatif."
            )

    if errors:
        print("\n========== ERREURS DE VALIDATION ==========")
        for error in errors:
            print(f"- {error}")

        print(f"\nNombre d'erreurs : {len(errors)}")
        return False

    print("\n========== DATASET VALIDE ==========")
    print(f"Exemples : {len(records)}")
    print(
        "Train :",
        sum(item["split"] == "train" for item in records),
    )
    print(
        "Validation :",
        sum(item["split"] == "validation" for item in records),
    )
    print(f"Passages distincts : {len(split_by_element)}")
    print("Aucune question exacte du benchmark détectée.")
    print("Aucun passage partagé entre les deux splits.")
    return True


if __name__ == "__main__":
    try:
        success = validate_dataset()
    except Exception as exc:
        print(f"Erreur : {exc}")
        success = False

    sys.exit(0 if success else 1)
