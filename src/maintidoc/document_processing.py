import hashlib
import json
from pathlib import Path

import fitz

from .config import EXTRACTED_DIR, DOC_ID, DOC_REVISION, ROOT_DIR


from .logging_config import get_logger

logger = get_logger("document_processing")


def _reconstruct_table_rows(page, table):
    """Reconstruct table rows using PDF cell geometry and word positions."""

    cells = [cell for cell in table.cells if cell is not None]

    if not cells:
        return []

    row_positions = sorted({round(cell[1], 2) for cell in cells})
    col_positions = sorted({round(cell[0], 2) for cell in cells})

    if len(row_positions) != table.row_count or len(col_positions) != table.col_count:
        raise ValueError("Table geometry does not match declared dimensions.")

    words = page.get_text("words", sort=True)
    rows = []

    for row_y in row_positions:
        row = []

        for col_x in col_positions:
            cell = next(
                (
                    item for item in cells
                    if round(item[0], 2) == col_x
                    and round(item[1], 2) == row_y
                ),
                None,
            )

            if cell is None:
                row.append("")
                continue

            x0, y0, x1, y1 = cell

            cell_words = [
                word for word in words
                if x0 <= (word[0] + word[2]) / 2 <= x1
                and y0 <= (word[1] + word[3]) / 2 <= y1
            ]

            cell_words.sort(key=lambda word: (round(word[1], 1), word[0]))
            row.append(" ".join(word[4] for word in cell_words).strip())

        rows.append(row)

    return rows

def extract_pdf(
    pdf_path,
    document_id=DOC_ID,
    revision=DOC_REVISION,
    output_dir=None,
):
    """
    Extract page text, tables and images from a PDF.

    Returns structured extraction metadata.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF introuvable : {pdf_path}"
        )

    output_dir = Path(output_dir) if output_dir is not None else EXTRACTED_DIR

    images_dir = output_dir / "images"
    tables_dir = output_dir / "tables"
    pages_dir = output_dir / "pages"

    images_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pages_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_hash = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    doc = fitz.open(pdf_path)

    text_records = []
    table_records = []
    image_records = []

    try:

        for page_number, page in enumerate(
            doc,
            start=1
        ):

            # -------------------------
            # Extraction du texte
            # -------------------------

            text = page.get_text(
                "text",
                sort=True
            ).strip()

            text_records.append({
                "document_id": document_id,
                "revision": revision,
                "document_hash": file_hash,
                "page": page_number,
                "element_id": (
                    f"page_{page_number:04d}_text"
                ),
                "modality": "text",
                "text": text
            })

            (pages_dir / f"page_{page_number:04d}.txt").write_text(
                text,
                encoding="utf-8"
            )

            # -------------------------
            # Extraction des tableaux
            # -------------------------

            try:

                table_finder = page.find_tables()

                for table_index, table in enumerate(
                    table_finder.tables,
                    start=1
                ):

                    rows = _reconstruct_table_rows(page, table)

                    if not rows:
                        continue

                    normalized_rows = []

                    for row in rows:

                        normalized_rows.append([
                            str(cell or "")
                            for cell in row
                        ])

                    table_text = "\n".join(
                        " | ".join(row)
                        for row in normalized_rows
                    )

                    element_id = (
                        f"page_{page_number:04d}_"
                        f"table_{table_index:02d}"
                    )

                    record = {
                        "document_id": document_id,
                        "revision": revision,
                        "document_hash": file_hash,
                        "page": page_number,
                        "element_id": element_id,
                        "modality": "table",
                        "rows": normalized_rows,
                        "text": table_text
                    }

                    table_records.append(record)

                    (tables_dir / f"{element_id}.txt").write_text(
                        table_text,
                        encoding="utf-8"
                    )

            except Exception:

                logger.warning("Table extraction failed.")

            # -------------------------
            # Extraction des images
            # -------------------------

            for image_index, image_info in enumerate(
                page.get_images(full=True),
                start=1
            ):

                try:

                    xref = image_info[0]

                    image_data = doc.extract_image(xref)

                    image_bytes = image_data["image"]

                    extension = image_data["ext"]

                    element_id = (
                        f"page_{page_number:04d}_"
                        f"image_{image_index:02d}"
                    )

                    image_path = (
                        images_dir
                        / f"{element_id}.{extension}"
                    )

                    image_path.write_bytes(
                        image_bytes
                    )

                    image_records.append({
                        "document_id": document_id,
                        "revision": revision,
                        "document_hash": file_hash,
                        "page": page_number,
                        "element_id": element_id,
                        "modality": "image",
                        "image_path": image_path.relative_to(ROOT_DIR).as_posix(),
                        "image_hash": hashlib.sha256(
                            image_bytes
                        ).hexdigest()
                    })

                except Exception:

                    logger.warning("Image extraction failed.")

    finally:

        doc.close()

    # -------------------------
    # Sauvegarde JSON
    # -------------------------

    datasets = {
        "texts.json": text_records,
        "tables.json": table_records,
        "images.json": image_records
    }

    for filename, records in datasets.items():

        (output_dir / filename).write_text(
            json.dumps(
                records,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    return {
        "document": str(pdf_path),
        "document_hash": file_hash,
        "pages": len(text_records),
        "tables": len(table_records),
        "images": len(image_records),
        "output_dir": str(output_dir)
    }
