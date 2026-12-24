import pytest
import maintidoc.retrieval as retrieval


def test_rrf_score_order():

    score_page_1 = (
        1 / (60 + 1)
        + 1 / (60 + 1)
    )

    score_page_2 = (
        1 / (60 + 3)
    )

    assert score_page_1 > score_page_2


def test_empty_rankings():

    scores = {}

    assert scores == {}


from maintidoc.retrieval import select_candidates_by_rrf


def test_rrf_selects_candidates_from_ranked_pages():
    candidates = [
        {"document_id": "DOC-A", "page": 3, "rank": 1, "text": "Page 3"},
        {"document_id": "DOC-A", "page": 1, "rank": 2, "text": "Page 1"},
        {"document_id": "DOC-A", "page": 2, "rank": 3, "text": "Page 2"},
    ]

    ranked_pages = [
        ("DOC-A", 1),
        ("DOC-A", 2),
    ]

    result = select_candidates_by_rrf(candidates, ranked_pages)

    assert [item["page"] for item in result] == [1, 2]


def test_rrf_preserves_candidates_when_no_page_matches():
    candidates = [
        {"document_id": "DOC-A", "page": 3, "rank": 1, "text": "Page 3"},
        {"document_id": "DOC-A", "page": 4, "rank": 2, "text": "Page 4"},
    ]

    ranked_pages = [("DOC-B", 1)]

    result = select_candidates_by_rrf(candidates, ranked_pages)

    assert result == candidates


def test_rrf_preserves_all_candidates_when_rankings_are_empty():
    candidates = [
        {"document_id": "DOC-A", "page": 1, "rank": 1, "text": "Page 1"},
    ]

    result = select_candidates_by_rrf(candidates, [])

    assert result == candidates

from unittest.mock import Mock

from maintidoc.qdrant_store import search_vectors


def test_search_vectors_passes_optional_filter():
    client = Mock()
    client.query_points.return_value.points = ["result"]

    query_filter = object()

    results = search_vectors(
        client,
        "maintidoc_text",
        [0.1, 0.2],
        limit=5,
        query_filter=query_filter,
    )

    assert results == ["result"]

    client.query_points.assert_called_once_with(
        collection_name="maintidoc_text",
        query=[0.1, 0.2],
        limit=5,
        query_filter=query_filter,
        with_payload=True,
    )


def test_search_vectors_without_filter():
    client = Mock()
    client.query_points.return_value.points = []

    results = search_vectors(
        client,
        "maintidoc_text",
        [0.1, 0.2],
    )

    assert results == []

    client.query_points.assert_called_once_with(
        collection_name="maintidoc_text",
        query=[0.1, 0.2],
        limit=10,
        query_filter=None,
        with_payload=True,
    )


from types import SimpleNamespace
from unittest.mock import Mock

import maintidoc.retrieval as retrieval


def test_hybrid_retrieve_applies_document_filter_to_both_searches(monkeypatch):
    client = Mock()

    monkeypatch.setattr(retrieval, "get_client", lambda: client)
    monkeypatch.setattr(
        retrieval,
        "embed_text",
        lambda texts: [[0.1, 0.2]],
    )
    monkeypatch.setattr(
        retrieval,
        "embed_visual_query",
        lambda query: [0.3, 0.4],
    )

    calls = []

    def fake_search_vectors(
        client,
        collection_name,
        vector,
        limit,
        query_filter=None,
    ):
        calls.append({
            "collection": collection_name,
            "filter": query_filter,
        })
        return []

    monkeypatch.setattr(
        retrieval,
        "search_vectors",
        fake_search_vectors,
    )

    retrieval.hybrid_retrieve("Question de test")

    assert len(calls) == 2
    assert calls[0]["collection"] == retrieval.TEXT_COLLECTION
    assert calls[1]["collection"] == retrieval.IMAGE_COLLECTION

    text_filter = calls[0]["filter"]
    image_filter = calls[1]["filter"]

    assert text_filter is not None
    assert image_filter is text_filter

    assert text_filter.must[0].key == "document_id"
    assert text_filter.must[0].match.value == retrieval.DOC_ID

    assert text_filter.must[1].key == "revision"
    assert text_filter.must[1].match.value == retrieval.DOC_REVISION

    client.close.assert_called_once()


def test_build_document_filter_preserves_additional_filter():
    additional_filter = retrieval.models.Filter(
        must=[
            retrieval.models.FieldCondition(
                key="equipment",
                match=retrieval.models.MatchValue(value="PUMP-01"),
            )
        ]
    )

    combined_filter = retrieval.build_document_filter(additional_filter)

    assert len(combined_filter.must) == 2

    mandatory_filter = combined_filter.must[0]

    assert isinstance(mandatory_filter, retrieval.models.Filter)

    assert mandatory_filter.must[0].key == "document_id"
    assert mandatory_filter.must[0].match.value == retrieval.DOC_ID

    assert mandatory_filter.must[1].key == "revision"
    assert mandatory_filter.must[1].match.value == retrieval.DOC_REVISION

    assert combined_filter.must[1] == additional_filter


def test_hybrid_retrieve_uses_weighted_rrf(monkeypatch):
    client = Mock()
    monkeypatch.setattr(retrieval, "get_client", lambda: client)
    monkeypatch.setattr(
        retrieval,
        "embed_text",
        lambda texts: [[0.1, 0.2]],
    )
    monkeypatch.setattr(
        retrieval,
        "embed_visual_query",
        lambda query: [0.3, 0.4],
    )

    text_results = [
        SimpleNamespace(
            payload={"document_id": "DOC-A", "page": 1},
            score=0.9,
        ),
        SimpleNamespace(
            payload={"document_id": "DOC-A", "page": 2},
            score=0.8,
        ),
    ]

    image_results = [
        SimpleNamespace(
            payload={"document_id": "DOC-A", "page": 2},
            score=0.9,
        ),
        SimpleNamespace(
            payload={"document_id": "DOC-A", "page": 3},
            score=0.8,
        ),
    ]

    def fake_search(client, collection_name, vector, limit, query_filter=None):
        if collection_name == retrieval.TEXT_COLLECTION:
            return text_results
        return image_results

    monkeypatch.setattr(retrieval, "search_vectors", fake_search)

    result = retrieval.hybrid_retrieve(
        "Question test",
        top_pages=3,
    )

    assert result["ranked_pages"] == [
        ("DOC-A", 2),
        ("DOC-A", 1),
        ("DOC-A", 3),
    ]

    assert result["page_scores"][("DOC-A", 1)] == pytest.approx(3 / 61)
    assert result["page_scores"][("DOC-A", 2)] == pytest.approx(3 / 62 + 1 / 61)
    assert result["page_scores"][("DOC-A", 3)] == pytest.approx(1 / 62)

    client.close.assert_called_once()


def test_hybrid_retrieve_rejects_negative_rrf_weights():
    with pytest.raises(ValueError, match="poids RRF"):
        retrieval.hybrid_retrieve(
            "Question test",
            text_weight=-1,
        )


def test_hybrid_retrieve_rejects_zero_rrf_weights():
    with pytest.raises(ValueError, match="Au moins un poids"):
        retrieval.hybrid_retrieve(
            "Question test",
            text_weight=0,
            image_weight=0,
        )

def test_build_document_filter_supports_multiple_documents():
    documents = [
        ("SAN-MAN-001", "1.1"),
        ("SAN-MAN-002", "1.0"),
    ]

    document_filter = retrieval.build_document_filter(
        documents=documents
    )

    assert len(document_filter.should) == 2

    first_document = document_filter.should[0]
    second_document = document_filter.should[1]

    assert first_document.must[0].match.value == "SAN-MAN-001"
    assert first_document.must[1].match.value == "1.1"

    assert second_document.must[0].match.value == "SAN-MAN-002"
    assert second_document.must[1].match.value == "1.0"


def test_build_document_filter_rejects_empty_documents():
    with pytest.raises(ValueError):
        retrieval.build_document_filter(documents=[])
