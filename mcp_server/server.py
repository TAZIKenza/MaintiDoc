import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP


ROOT = Path(__file__).resolve().parents[1]

DB_PATH = (
    ROOT
    / "data"
    / "processed"
    / "maintidoc_mcp.sqlite3"
)

mcp = FastMCP("MaintiDoc")


def connect():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DB_PATH
    )

    connection.row_factory = (
        sqlite3.Row
    )

    return connection


def initialize_database():

    with connect() as db:

        db.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            incident_id TEXT PRIMARY KEY,
            date TEXT,
            equipment TEXT,
            description TEXT,
            status TEXT
        )
        """)

        db.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            equipment_id TEXT,
            title TEXT,
            description TEXT,
            evidence TEXT,
            status TEXT,
            created_at TEXT,
            idempotency_key TEXT UNIQUE
        )
        """)

        demo_data = [
            (
                "INC-001",
                "2026-10-01",
                "Fabric-A",
                "Incident fictif de démonstration",
                "closed"
            ),
            (
                "INC-002",
                "2026-10-02",
                "Disk-B03",
                "Observation fictive de pré-alerte",
                "closed"
            ),
            (
                "INC-003",
                "2026-10-03",
                "Volume-DB",
                "Observation fictive de capacité",
                "closed"
            )
        ]

        db.executemany(
            """
            INSERT OR IGNORE INTO incidents
            VALUES (?, ?, ?, ?, ?)
            """,
            demo_data
        )


initialize_database()


@mcp.tool()
def get_equipment_history(
    equipment_id: str
) -> dict:
    """Return demo incidents matching an equipment."""

    if (
        not isinstance(equipment_id, str)
        or not equipment_id.strip()
        or len(equipment_id) > 100
    ):
        return {
            "ok": False,
            "error": "Identifiant invalide."
        }

    equipment_id = equipment_id.strip()

    with connect() as db:
        rows = db.execute(
            """
            SELECT *
            FROM incidents
            WHERE lower(equipment) LIKE ?
            ORDER BY date DESC
            """,
            (f"%{equipment_id.lower()}%",)
        ).fetchall()

    return {
        "ok": True,
        "items": [dict(row) for row in rows]
    }


@mcp.tool()
def get_open_tickets() -> dict:
    """
    Return tickets awaiting approval or open.
    """

    with connect() as db:

        rows = db.execute(
            """
            SELECT *
            FROM tickets
            WHERE status IN (
                'PENDING_APPROVAL',
                'OPEN'
            )
            ORDER BY created_at DESC
            """
        ).fetchall()

    return {
        "ok": True,
        "items": [
            dict(row)
            for row in rows
        ]
    }


def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    evidence: list[str],
    idempotency_key: str
) -> dict:
    """Create a demo ticket draft."""

    required_fields = {
        "equipment_id": (equipment_id, 100),
        "title": (title, 180),
        "description": (description, 4000),
        "idempotency_key": (idempotency_key, 200),
    }

    for field, (value, max_length) in required_fields.items():
        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            return {
                "ok": False,
                "error": f"Champ obligatoire invalide : {field}."
            }

        if len(value) > max_length:
            return {
                "ok": False,
                "error": f"Champ trop long : {field}."
            }

    if (
        not isinstance(evidence, list)
        or not evidence
        or len(evidence) > 30
        or not all(
            isinstance(item, str)
            and item.strip()
            and len(item) <= 1000
            for item in evidence
        )
    ):
        return {
            "ok": False,
            "error": "Preuves invalides : 1 à 30 textes non vides de 1000 caractères maximum."
        }

    equipment_id = equipment_id.strip()
    title = title.strip()
    description = description.strip()
    idempotency_key = idempotency_key.strip()
    evidence = [item.strip() for item in evidence]

    with connect() as db:
        existing = db.execute(
            """
            SELECT ticket_id, status
            FROM tickets
            WHERE idempotency_key = ?
            """,
            (idempotency_key,)
        ).fetchone()

        if existing:
            return {
                "ok": True,
                "existing": True,
                **dict(existing)
            }

        ticket_id = (
            "DRAFT-"
            + uuid.uuid4().hex[:8].upper()
        )

        db.execute(
            """
            INSERT INTO tickets
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                equipment_id,
                title,
                description,
                "; ".join(evidence),
                "PENDING_APPROVAL",
                datetime.now(timezone.utc).isoformat(),
                idempotency_key
            )
        )

    return {
        "ok": True,
        "ticket_id": ticket_id,
        "status": "PENDING_APPROVAL",
        "message": (
            "Brouillon créé. "
            "Validation humaine obligatoire."
        )
    }

def approve_ticket(
    ticket_id: str,
    approval_phrase: str
) -> dict:
    """
    Refuse toute approbation en l'absence d'une authentification humaine.

    La phrase textuelle seule ne constitue pas une preuve d'autorisation.
    """

    return {
        "ok": False,
        "error": (
            "Approbation désactivée : "
            "aucun mécanisme d'authentification humaine n'est configuré."
        )
    }


@mcp.tool()
def system_limits() -> dict:
    """
    Return safety boundaries of the prototype.
    """

    return {
        "ok": True,
        "automated_operations": [],
        "message": (
            "MaintiDoc ne pilote pas de SAN réel."
        )
    }


if __name__ == "__main__":

    mcp.run()
