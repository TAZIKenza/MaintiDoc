import pytest

from maintidoc import reranking
from maintidoc import generation


@pytest.mark.parametrize(
    ("modality", "expected"),
    [
        ("text", 0),
        ("table", 0),
        ("table_row", 0),
        ("ocr_text", 1),
        ("visual_description", 2),
        ("unknown", 3),
    ],
)
def test_evidence_priority(modality, expected):
    item = {"modality": modality}

    assert reranking.get_evidence_priority(item) == expected


def test_rerank_prioritizes_documentary_evidence(monkeypatch):
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            # Le VLM a volontairement le meilleur score.
            return [0.01, 0.99, 0.50]

    monkeypatch.setattr(
        reranking,
        "get_reranker",
        lambda: FakeReranker()
    )

    candidates = [
        {"modality": "text", "text": "Texte du manuel"},
        {"modality": "visual_description", "text": "Note VLM"},
        {"modality": "ocr_text", "text": "Texte OCR"},
    ]

    results = reranking.rerank(
        "Question SAN",
        candidates,
        top_k=3
    )

    assert [item["modality"] for item in results] == [
        "text",
        "ocr_text",
        "visual_description",
    ]


@pytest.mark.parametrize(
    "modality",
    ["text", "table", "table_row"],
)
def test_native_documentary_evidence_is_reliable(modality):
    item = {
        "modality": modality,
        "text": "Contenu du manuel",
    }

    assert generation.is_reliable_evidence(item) is True


@pytest.mark.parametrize(
    "modality",
    ["ocr_text", "visual_description"],
)
def test_unverified_secondary_evidence_is_rejected(modality):
    item = {
        "modality": modality,
        "text": "Note non vérifiée",
        "human_verified": False,
    }

    assert generation.is_reliable_evidence(item) is False


@pytest.mark.parametrize(
    "modality",
    ["ocr_text", "visual_description"],
)
def test_human_verified_secondary_evidence_is_reliable(modality):
    item = {
        "modality": modality,
        "text": "Note vérifiée",
        "human_verified": True,
    }

    assert generation.is_reliable_evidence(item) is True


def test_build_evidence_excludes_unverified_notes():
    hits = [
        {
            "modality": "text",
            "text": "Texte natif",
            "document_id": "SAN-MAN-001",
            "page": 3,
            "element_id": "page_03_text",
        },
        {
            "modality": "ocr_text",
            "text": "OCR non vérifié",
            "human_verified": False,
        },
        {
            "modality": "visual_description",
            "text": "VLM non vérifié",
            "human_verified": False,
        },
    ]

    evidence = generation.build_evidence(hits)

    assert len(evidence) == 1
    assert evidence[0]["type"] == "text"
    assert evidence[0]["content"] == "Texte natif"


def test_build_evidence_accepts_human_verified_notes():
    hits = [
        {
            "modality": "ocr_text",
            "text": "OCR vérifié",
            "human_verified": True,
        },
    ]

    evidence = generation.build_evidence(hits)

    assert len(evidence) == 1
    assert evidence[0]["type"] == "ocr_text"
    assert evidence[0]["verification"] == "verification_humaine"


def test_no_reliable_evidence_does_not_call_ollama(monkeypatch):
    def forbidden_client(*args, **kwargs):
        pytest.fail("Ollama ne doit pas être appelé sans preuve fiable.")

    monkeypatch.setattr(
        generation,
        "Client",
        forbidden_client
    )

    hits = [
        {
            "modality": "ocr_text",
            "text": "OCR non vérifié",
            "human_verified": False,
        },
        {
            "modality": "visual_description",
            "text": "VLM non vérifié",
            "human_verified": False,
        },
    ]

    result = generation.answer_from_evidence(
        "Question SAN",
        hits
    )

    assert result["status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert result["clarification_question"] is not None


def test_rerank_rejects_non_positive_top_k():
    with pytest.raises(ValueError, match="top_k"):
        reranking.rerank("Question SAN", [], top_k=0)


def test_rerank_ignores_candidates_without_text(monkeypatch):
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            assert len(pairs) == 1
            return [0.8]

    monkeypatch.setattr(
        reranking,
        "get_reranker",
        lambda: FakeReranker(),
    )

    candidates = [
        {"modality": "text", "text": "Passage utile"},
        {"modality": "text", "text": ""},
        {"modality": "text", "text": None},
    ]

    results = reranking.rerank(
        "Question SAN",
        candidates,
        top_k=5,
    )

    assert len(results) == 1
    assert results[0]["text"] == "Passage utile"


def test_rerank_rejects_wrong_number_of_scores(monkeypatch):
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return []

    monkeypatch.setattr(
        reranking,
        "get_reranker",
        lambda: FakeReranker(),
    )

    candidates = [
        {"modality": "text", "text": "Passage utile"},
    ]

    with pytest.raises(ValueError, match="nombre de scores"):
        reranking.rerank("Question SAN", candidates)


@pytest.mark.parametrize("invalid_score", [float("nan"), float("inf"), float("-inf")])
def test_rerank_rejects_non_finite_scores(monkeypatch, invalid_score):
    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return [invalid_score]

    monkeypatch.setattr(
        reranking,
        "get_reranker",
        lambda: FakeReranker(),
    )

    candidates = [
        {"modality": "text", "text": "Passage utile"},
    ]

    with pytest.raises(ValueError, match="non fini"):
        reranking.rerank("Question SAN", candidates)

def test_fuse_rankings_combines_rrf_and_crossencoder_positions():
    rrf_candidates = [
        {"element_id": "A", "text": "Passage A"},
        {"element_id": "B", "text": "Passage B"},
        {"element_id": "C", "text": "Passage C"},
    ]

    crossencoder_candidates = [
        {"element_id": "B", "text": "Passage B"},
        {"element_id": "A", "text": "Passage A"},
        {"element_id": "C", "text": "Passage C"},
    ]

    results = reranking.fuse_rankings(
        rrf_candidates,
        crossencoder_candidates,
    )

    assert [item["element_id"] for item in results] == ["A", "B", "C"]
    assert results[0]["rrf_original_rank"] == 1
    assert results[0]["crossencoder_rank"] == 2
    assert results[1]["rrf_original_rank"] == 2
    assert results[1]["crossencoder_rank"] == 1
    assert results[0]["fusion_score"] == pytest.approx(results[1]["fusion_score"])


def test_fuse_rankings_keeps_only_common_candidates():
    rrf_candidates = [
        {"element_id": "A", "text": "Passage A"},
        {"element_id": "B", "text": "Passage B"},
        {"element_id": "C", "text": "Passage C"},
    ]

    crossencoder_candidates = [
        {"element_id": "B", "text": "Passage B"},
        {"element_id": "D", "text": "Passage D"},
    ]

    results = reranking.fuse_rankings(
        rrf_candidates,
        crossencoder_candidates,
    )

    assert len(results) == 1
    assert results[0]["element_id"] == "B"


def test_fuse_rankings_handles_empty_candidates():
    assert reranking.fuse_rankings([], []) == []
    assert reranking.fuse_rankings(
        [{"element_id": "A", "text": "Passage A"}],
        [],
    ) == []
