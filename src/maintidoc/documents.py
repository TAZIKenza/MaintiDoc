import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import PROCESSED_DIR, ROOT_DIR


DOCUMENTS_DB_PATH = PROCESSED_DIR / "maintidoc_documents.sqlite3"


def _connect():
    DOCUMENTS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DOCUMENTS_DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_documents_db():
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                revision TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                extracted_dir TEXT NOT NULL,
                uploaded_by TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_status
            ON documents(status)
        """)


def list_documents(active_only=True):
    init_documents_db()

    query = "SELECT * FROM documents"
    if active_only:
        query += " WHERE status = 'active'"
    query += " ORDER BY created_at DESC"

    with _connect() as db:
        return [dict(row) for row in db.execute(query).fetchall()]

def register_document(
    document_id,
    filename,
    revision,
    pdf_path,
    extracted_dir,
    uploaded_by,
):
    init_documents_db()

    if not all([
        document_id,
        filename,
        revision,
        pdf_path,
        extracted_dir,
        uploaded_by,
    ]):
        raise ValueError("Tous les champs du document sont obligatoires.")

    created_at = datetime.now(timezone.utc).isoformat()

    try:
        with _connect() as db:
            db.execute("""
                INSERT INTO documents (
                    document_id, filename, revision,
                    pdf_path, extracted_dir, uploaded_by,
                    status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
            """, (
                document_id,
                filename,
                revision,
                str(pdf_path),
                str(extracted_dir),
                uploaded_by,
                created_at,
            ))
    except sqlite3.IntegrityError as error:
        raise ValueError(
            "Cet identifiant de document existe déjà."
        ) from error


def get_document(document_id):
    init_documents_db()

    with _connect() as db:
        row = db.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()

    return dict(row) if row else None


def set_document_status(document_id, status):
    if status not in {"active", "inactive"}:
        raise ValueError("Statut invalide.")

    init_documents_db()

    with _connect() as db:
        cursor = db.execute(
            "UPDATE documents SET status = ? WHERE document_id = ?",
            (status, document_id),
        )

        if cursor.rowcount == 0:
            raise ValueError("Document introuvable.")
