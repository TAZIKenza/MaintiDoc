import json
import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "validate_reranker_data.py"
)

SPEC = importlib.util.spec_from_file_location(
    "validate_reranker_data",
    MODULE_PATH,
)

validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


def make_record(
    query="Comment vérifier les chemins FC ?",
    positive_id="page_0003_text",
    negative_id="page_0005_text",
    split="train",
):
    return {
        "query": query,
        "positive": "Vérifier les chemins FC et les ports.",
        "negative": "Consulter les codes des alarmes.",
        "positive_element_id": positive_id,
        "negative_element_id": negative_id,
        "topic": "fibre_channel",
        "split": split,
        "rationale": "Le passage positif répond directement à la question.",
    }


def write_dataset(tmp_path, lines):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return path


def configure_validator(monkeypatch, tmp_path, benchmark=None):
    path = tmp_path / "annotations.jsonl"
    monkeypatch.setattr(validator, "DATASET_PATH", path)
    monkeypatch.setattr(
        validator,
        "load_benchmark_questions",
        lambda: benchmark or set(),
    )
    return path


def test_valid_dataset_is_accepted(tmp_path, monkeypatch):
    path = configure_validator(monkeypatch, tmp_path)

    train = make_record(
        positive_id="page_0002_text",
        negative_id="page_0003_text",
        split="train",
    )
    validation = make_record(
        query="Quelle procédure suivre avant une intervention ?",
        positive_id="page_0004_text",
        negative_id="page_0005_text",
        split="validation",
    )

    path.write_text(
        json.dumps(train, ensure_ascii=False) + "\n"
        + json.dumps(validation, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert validator.validate_dataset() is True


def test_benchmark_question_is_rejected(tmp_path, monkeypatch):
    question = "Question déjà présente dans le benchmark ?"
    path = configure_validator(
        monkeypatch,
        tmp_path,
        benchmark={question.casefold()},
    )

    train = make_record(query=question)
    validation = make_record(
        query="Question indépendante de validation ?",
        positive_id="page_0004_text",
        negative_id="page_0005_text",
        split="validation",
    )

    path.write_text(
        json.dumps(train, ensure_ascii=False) + "\n"
        + json.dumps(validation, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert validator.validate_dataset() is False


def test_passage_shared_between_splits_is_rejected(
    tmp_path,
    monkeypatch,
):
    path = configure_validator(monkeypatch, tmp_path)

    train = make_record(
        positive_id="page_0002_text",
        negative_id="page_0003_text",
        split="train",
    )
    validation = make_record(
        query="Question de validation indépendante ?",
        positive_id="page_0004_text",
        negative_id="page_0002_text",
        split="validation",
    )

    path.write_text(
        json.dumps(train, ensure_ascii=False) + "\n"
        + json.dumps(validation, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert validator.validate_dataset() is False


def test_malformed_json_is_rejected(tmp_path, monkeypatch):
    path = configure_validator(monkeypatch, tmp_path)

    path.write_text(
        '{"query": "JSON incomplet"\n',
        encoding="utf-8",
    )

    assert validator.validate_dataset() is False
