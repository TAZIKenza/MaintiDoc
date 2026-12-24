
import json
from pathlib import Path

import pytest
from PIL import Image

from maintidoc import ingestion


def test_project_data_directories():
    root = Path(__file__).resolve().parents[1]

    assert (root / "data" / "raw").exists()
    assert (root / "data" / "extracted").exists()


def prepare_extraction(
    tmp_path,
    image_path=None,
    document_id=None,
    revision=None,
    image_document_id=None,
    image_revision=None,
):
    extracted_dir = tmp_path / "data" / "extracted"
    extracted_dir.mkdir(parents=True)

    if document_id is None:
        document_id = ingestion.DOC_ID

    if revision is None:
        revision = ingestion.DOC_REVISION

    texts = [
        {
            "document_id": document_id,
            "revision": revision,
            "element_id": "page_01_text",
            "text": "Présentation du système SAN.",
        }
    ]

    tables = []
    images = []

    if image_path is not None:
        images.append(
            {
                "document_id": (
                    image_document_id
                    if image_document_id is not None
                    else document_id
                ),
                "revision": (
                    image_revision
                    if image_revision is not None
                    else revision
                ),
                "element_id": "page_01_image",
                "image_path": str(image_path),
            }
        )

    for filename, data in [
        ("texts.json", texts),
        ("tables.json", tables),
        ("images.json", images),
    ]:
        (extracted_dir / filename).write_text(
            json.dumps(data),
            encoding="utf-8",
        )

    return extracted_dir


def test_ingest_success_with_one_image(tmp_path, monkeypatch):
    root = tmp_path
    extracted_dir = prepare_extraction(
        root,
        "data/extracted/images/image.png",
    )

    image_path = root / "data" / "extracted" / "images" / "image.png"
    image_path.parent.mkdir(parents=True)

    Image.new("RGB", (20, 20)).save(image_path)

    pdf_path = root / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "ROOT_DIR", root)
    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {"pages": 1})

    monkeypatch.setattr(
        ingestion,
        "embed_text",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
    )

    received_images = []

    def fake_embed_images(images):
        received_images.extend(images)
        return [[0.4, 0.5, 0.6] for _ in images]

    monkeypatch.setattr(ingestion, "embed_images", fake_embed_images)

    class FakeClient:
        closed = False

        def close(self):
            self.closed = True

    client = FakeClient()

    monkeypatch.setattr(ingestion, "get_client", lambda: client)

    collections = []
    monkeypatch.setattr(
        ingestion,
        "ensure_collection",
        lambda client, name, size: collections.append((name, size)),
    )

    sync_calls = []

    def fake_sync(client, collection, document_id, points, batch_size):
        sync_calls.append((collection, document_id, points))
        return {"upserted": len(points), "deleted": 0}

    monkeypatch.setattr(
        ingestion,
        "sync_document_points",
        fake_sync,
    )

    result = ingestion.ingest(pdf_path)

    assert len(received_images) == 1
    assert result["text_sync"]["upserted"] == 1
    assert result["image_sync"]["upserted"] == 1
    assert len(sync_calls) == 2
    assert client.closed is True


def test_ingest_missing_image_stops_before_qdrant(tmp_path, monkeypatch):
    root = tmp_path
    extracted_dir = prepare_extraction(
        root,
        "data/extracted/images/missing.png",
    )

    pdf_path = root / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "ROOT_DIR", root)
    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {"pages": 1})

    monkeypatch.setattr(
        ingestion,
        "embed_text",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
    )

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(FileNotFoundError, match="Image extraite introuvable"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False


def test_ingest_rejects_incorrect_text_vector_count(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(tmp_path)

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {})

    monkeypatch.setattr(
        ingestion,
        "embed_text",
        lambda texts: [],
    )

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(ValueError, match="Nombre de vecteurs texte incompatible"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False


def test_ingest_without_images_deletes_old_image_points(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(tmp_path)

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {"pages": 1})

    monkeypatch.setattr(
        ingestion,
        "embed_text",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
    )

    class FakeClient:
        closed = False

        def close(self):
            self.closed = True

    client = FakeClient()
    monkeypatch.setattr(ingestion, "get_client", lambda: client)

    monkeypatch.setattr(
        ingestion,
        "ensure_collection",
        lambda *args: None,
    )

    monkeypatch.setattr(
        ingestion,
        "sync_document_points",
        lambda *args, **kwargs: {"upserted": 1, "deleted": 0},
    )

    deleted_calls = []

    def fake_delete(client, collection, document_id, batch_size):
        deleted_calls.append((collection, document_id))
        return {"deleted": 2}

    monkeypatch.setattr(
        ingestion,
        "delete_document_points",
        fake_delete,
    )

    result = ingestion.ingest(pdf_path)

    assert result["image_sync"] == {"deleted": 2}
    assert deleted_calls == [
        ("maintidoc_images", "SAN-MAN-001")
    ]
    assert client.closed is True


def test_ingest_rejects_wrong_document_id(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(
        tmp_path,
        document_id="UNKNOWN-DOCUMENT",
    )

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {})

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(ValueError, match="identifiant du document"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False


def test_ingest_rejects_wrong_revision(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(
        tmp_path,
        revision="9.9",
    )

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {})

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(ValueError, match="révision du document"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False


def test_ingest_rejects_missing_revision(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(
        tmp_path,
        revision=None,
    )

    # On retire réellement le champ revision du JSON.
    texts_file = extracted_dir / "texts.json"
    texts = json.loads(texts_file.read_text(encoding="utf-8"))
    texts[0].pop("revision")
    texts_file.write_text(json.dumps(texts), encoding="utf-8")

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {})

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(ValueError, match="une seule révision identifiée"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False


def test_ingest_rejects_image_with_wrong_revision(tmp_path, monkeypatch):
    extracted_dir = prepare_extraction(
        tmp_path,
        image_path="unused.png",
        image_revision="9.9",
    )

    pdf_path = tmp_path / "manual.pdf"
    pdf_path.touch()

    monkeypatch.setattr(ingestion, "EXTRACTED_DIR", extracted_dir)
    monkeypatch.setattr(ingestion, "extract_pdf", lambda path: {})

    qdrant_called = False

    def fake_get_client():
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("Qdrant ne doit pas être appelé.")

    monkeypatch.setattr(ingestion, "get_client", fake_get_client)

    with pytest.raises(ValueError, match="images ne correspondent pas à la révision"):
        ingestion.ingest(pdf_path)

    assert qdrant_called is False
