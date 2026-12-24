
import json
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from PIL import Image
from qdrant_client.models import PointStruct

from .config import (
    PDF_PATH,
    EXTRACTED_DIR,
    ROOT_DIR,
    TEXT_COLLECTION,
    IMAGE_COLLECTION,
    BATCH_SIZE,
    DOC_ID,
    DOC_REVISION,
)

from .document_processing import extract_pdf

from .embeddings import (
    embed_text,
    embed_images
)

from .qdrant_store import (
    get_client,
    ensure_collection,
    sync_document_points,
    delete_document_points
)


def stable_id(document_id, element_id):
    """Generate a stable UUID for a document element."""
    return str(
        uuid5(
            NAMESPACE_URL,
            f"MaintiDoc:{document_id}:{element_id}"
        )
    )


def load_json(filename, extracted_dir=None):
    base_dir = Path(extracted_dir) if extracted_dir is not None else EXTRACTED_DIR
    path = base_dir / filename

    if not path.exists():
        return []

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def resolve_image_path(image_path):
    """Resolve absolute or project-relative image paths."""
    path = Path(image_path)

    if not path.is_absolute():
        path = ROOT_DIR / path

    return path.resolve()



def build_table_row_documents(tables):
    """Create one searchable document for each non-header table row."""
    row_documents = []

    for table in tables:
        rows = table.get("rows", [])
        parent_id = table.get("element_id")

        if not isinstance(rows, list) or len(rows) < 2:
            continue

        if not parent_id:
            raise ValueError("Table sans element_id.")

        headers = rows[0]

        if not isinstance(headers, list):
            raise ValueError(f"En-têtes invalides : {parent_id}")

        for row_number, row in enumerate(rows[1:], start=2):
            if not isinstance(row, list):
                raise ValueError(f"Ligne invalide : {parent_id}")

            values = [
                str(value).strip() if value is not None else ""
                for value in row
            ]

            if not any(values):
                continue

            pairs = []

            for column_index, value in enumerate(values):
                if not value:
                    continue

                header = (
                    str(headers[column_index]).strip()
                    if column_index < len(headers)
                    and headers[column_index] is not None
                    else ""
                )

                if not header:
                    header = f"Colonne {column_index + 1}"

                pairs.append(f"{header}: {value}")

            if not pairs:
                continue

            row_text = (
                f"Tableau {parent_id}, page {table.get('page')}. "
                + " | ".join(pairs)
            )

            document = {
                key: value
                for key, value in table.items()
                if key not in {"rows", "text", "element_id", "modality"}
            }


            document.update({
                "element_id": f"{parent_id}_row_{row_number:03d}",
                "parent_element_id": parent_id,
                "row_index": row_number,
                "table_headers": [
                    str(header).strip() if header is not None else ""
                    for header in headers
                ],
                "modality": "table_row",
                "text": row_text,
            })

            row_documents.append(document)

    return row_documents

def ingest(
    pdf_path=PDF_PATH,
    document_id=DOC_ID,
    revision=DOC_REVISION,
    extracted_dir=None,
):
    """Extract and synchronize a PDF in Qdrant."""

    pdf_path = Path(pdf_path)
    expected_document_id = document_id
    expected_revision = revision

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Manuel PDF absent : {pdf_path}"
        )

    if extracted_dir is None:
        if document_id != DOC_ID or revision != DOC_REVISION:
            raise ValueError(
                "Un dossier d'extraction dédié est obligatoire "
                "pour un nouveau document."
            )
        output_dir = EXTRACTED_DIR
        extraction = extract_pdf(pdf_path)
    else:
        output_dir = Path(extracted_dir)
        extraction = extract_pdf(
            pdf_path,
            document_id=expected_document_id,
            revision=expected_revision,
            output_dir=output_dir,
        )

    texts = load_json("texts.json", output_dir)
    tables = load_json("tables.json", output_dir)
    images = load_json("images.json", output_dir)

    text_documents = [
        item
        for item in texts
        if item.get("text", "").strip()
    ]

    text_documents.extend(
        item
        for item in tables
        if item.get("text", "").strip()
    )

    table_row_documents = build_table_row_documents(tables)
    text_documents.extend(table_row_documents)
        # Notes OCR : seulement celles vérifiées par un humain.
    text_documents.extend(
        note
        for note in load_json("ocr_notes.json", output_dir)
        if note.get("human_verified")
        and note.get("document_id") == document_id
        and note.get("revision") == revision
    )

    if not text_documents:
        raise ValueError(
            "Aucun contenu textuel exploitable."
        )

    # Validation de l'identité documentaire.
    document_ids = {
        item.get("document_id")
        for item in text_documents
    }

    if len(document_ids) != 1 or None in document_ids:
        raise ValueError(
            "Les éléments textuels doivent appartenir "
            "à un seul document identifié."
        )

    document_id = next(iter(document_ids))

    if document_id != expected_document_id:
        raise ValueError(
            "L'identifiant du document ne correspond pas à la configuration active."
        )

    # Validation de la révision documentaire.
    revisions = {
        item.get("revision")
        for item in text_documents
    }

    if len(revisions) != 1 or None in revisions:
        raise ValueError(
            "Les éléments textuels doivent appartenir "
            "à une seule révision identifiée."
        )

    revision = next(iter(revisions))

    if revision != expected_revision:
        raise ValueError(
            "La révision du document ne correspond pas à la configuration active."
        )

    # Validation des métadonnées des images.
    for item in images:
        if item.get("document_id") != document_id:
            raise ValueError(
                "Les images ne correspondent pas au document."
            )

        if item.get("revision") != revision:
            raise ValueError(
                "Les images ne correspondent pas à la révision "
                "du document."
            )

    # 2. Prepare text vectors.
    text_vectors = embed_text(
        [item["text"] for item in text_documents]
    )

    if len(text_vectors) != len(text_documents):
        raise ValueError(
            "Nombre de vecteurs texte incompatible."
        )

    text_points = []

    for item, vector in zip(text_documents, text_vectors):
        text_points.append(
            PointStruct(
                id=stable_id(
                    item["document_id"],
                    item["element_id"]
                ),
                vector=vector,
                payload=dict(item)
            )
        )

    # 3. Prepare image vectors before modifying Qdrant.
    valid_images = []
    image_objects = []

    try:
        for item in images:
            image_path = resolve_image_path(
                item["image_path"]
            )


            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image extraite introuvable : {image_path}"
                )

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            image_objects.append(image)

            image_payload = dict(item)
            image_payload["image_path"] = (
                image_path.relative_to(
                    ROOT_DIR.resolve()
                ).as_posix()
            )

            valid_images.append(image_payload)

        image_points = []

        if valid_images:
            image_vectors = embed_images(image_objects)

            if len(image_vectors) != len(valid_images):
                raise ValueError(
                    "Nombre de vecteurs image incompatible."
                )

            for item, vector in zip(valid_images, image_vectors):
                image_points.append(
                    PointStruct(
                        id=stable_id(
                            item["document_id"],
                            item["element_id"]
                        ),
                        vector=vector,
                        payload=item
                    )
                )

    finally:
        for image in image_objects:
            image.close()

    # 4. Connect to Qdrant and validate collections.
    client = get_client()

    try:
        ensure_collection(
            client,
            TEXT_COLLECTION,
            len(text_vectors[0])
        )

        if image_points:
            ensure_collection(
                client,
                IMAGE_COLLECTION,
                len(image_points[0].vector)
            )

        # 5. Synchronize text collection.
        text_result = sync_document_points(
            client,
            TEXT_COLLECTION,
            document_id,
            text_points,
            batch_size=BATCH_SIZE
        )


        # 6. Synchronize image collection.
        if image_points:
            image_result = sync_document_points(
                client,
                IMAGE_COLLECTION,
                document_id,
                image_points,
                batch_size=BATCH_SIZE
            )
        else:
            image_result = delete_document_points(
                client,
                IMAGE_COLLECTION,
                document_id,
                batch_size=BATCH_SIZE
            )

        return {
            "document": str(pdf_path),
            "document_id": document_id,
            "text_sync": text_result,
            "image_sync": image_result,
            "extraction": extraction
        }

    finally:
        client.close()


if __name__ == "__main__":
    print(
        json.dumps(
            ingest(),
            ensure_ascii=False,
            indent=2
        )
    )
