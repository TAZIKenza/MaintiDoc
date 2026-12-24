from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import models

from maintidoc.qdrant_store import (
    sync_document_points,
    delete_document_points
)


def make_point(point_id, document_id="SAN-MAN-001"):
    return models.PointStruct(
        id=point_id,
        vector=[0.1, 0.2],
        payload={
            "document_id": document_id,
            "element_id": point_id
        }
    )


def make_client(existing_ids):
    client = Mock()
    records = [
        SimpleNamespace(id=point_id)
        for point_id in existing_ids
    ]
    client.scroll.return_value = (records, None)
    return client


def test_sync_inserts_points_and_deletes_obsolete_ids():
    client = make_client(["keep", "obsolete"])

    result = sync_document_points(
        client,
        "maintidoc_text",
        "SAN-MAN-001",
        [make_point("keep"), make_point("new")]
    )

    client.upsert.assert_called_once()
    client.delete.assert_called_once()

    deleted = client.delete.call_args.kwargs["points_selector"]

    assert isinstance(deleted, models.PointIdsList)
    assert deleted.points == ["obsolete"]
    assert result == {"upserted": 2, "deleted": 1}


def test_sync_filters_existing_points_by_document_id():
    client = make_client(["old"])

    sync_document_points(
        client,
        "maintidoc_text",
        "SAN-MAN-001",
        [make_point("new")]
    )

    qdrant_filter = client.scroll.call_args.kwargs["scroll_filter"]

    conditions = qdrant_filter.must

    assert any(
        condition.key == "document_id"
        and condition.match.value == "SAN-MAN-001"
        for condition in conditions
    )

    deleted = client.delete.call_args.kwargs["points_selector"]
    assert isinstance(deleted, models.PointIdsList)
    assert deleted.points == ["old"]


def test_sync_does_not_delete_if_upsert_fails():
    client = make_client(["old"])
    client.upsert.side_effect = RuntimeError("Simulated failure")

    with pytest.raises(RuntimeError):
        sync_document_points(
            client,
            "maintidoc_text",
            "SAN-MAN-001",
            [make_point("new")]
        )

    client.delete.assert_not_called()


def test_sync_rejects_empty_points():
    client = make_client(["old"])

    with pytest.raises(ValueError, match="aucun nouveau point"):
        sync_document_points(
            client,
            "maintidoc_text",
            "SAN-MAN-001",
            []
        )

    client.scroll.assert_not_called()
    client.upsert.assert_not_called()
    client.delete.assert_not_called()


def test_sync_rejects_points_from_another_document():
    client = make_client(["old"])

    with pytest.raises(ValueError, match="ne correspond pas"):
        sync_document_points(
            client,
            "maintidoc_text",
            "SAN-MAN-001",
            [make_point("foreign", "OTHER-DOCUMENT")]
        )

    client.scroll.assert_not_called()
    client.upsert.assert_not_called()
    client.delete.assert_not_called()


def test_delete_document_points_only_deletes_target_document():
    client = make_client(["image-1", "image-2"])
    client.collection_exists.return_value = True

    result = delete_document_points(
        client,
        "maintidoc_images",
        "SAN-MAN-001"
    )

    assert result == {"deleted": 2}
    client.delete.assert_called_once()

    qdrant_filter = client.scroll.call_args.kwargs["scroll_filter"]

    assert any(
        condition.key == "document_id"
        and condition.match.value == "SAN-MAN-001"
        for condition in qdrant_filter.must
    )


def test_delete_document_points_returns_zero_if_collection_missing():
    client = Mock()
    client.collection_exists.return_value = False

    result = delete_document_points(
        client,
        "maintidoc_images",
        "SAN-MAN-001"
    )

    assert result == {"deleted": 0}
    client.scroll.assert_not_called()
    client.delete.assert_not_called()


def test_delete_document_points_rejects_empty_document_id():
    client = Mock()

    with pytest.raises(ValueError, match="document_id"):
        delete_document_points(
            client,
            "maintidoc_images",
            ""
        )

    client.scroll.assert_not_called()
    client.delete.assert_not_called()


def test_delete_document_points_rejects_invalid_batch_size():
    client = Mock()

    with pytest.raises(ValueError, match="batch_size"):
        delete_document_points(
            client,
            "maintidoc_images",
            "SAN-MAN-001",
            batch_size=0
        )

    client.scroll.assert_not_called()
    client.delete.assert_not_called()
