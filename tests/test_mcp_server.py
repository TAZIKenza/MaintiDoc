from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mcp_server.server as server


def test_mcp_server_file_exists():
    assert (ROOT / "mcp_server" / "server.py").exists()


def test_server_syntax():
    file = ROOT / "mcp_server" / "server.py"
    source = file.read_text(encoding="utf-8")
    compile(source, str(file), "exec")


def fail_if_database_accessed():
    raise AssertionError("La base ne doit pas être appelée pour une entrée invalide.")


@pytest.mark.parametrize(
    "equipment_id",
    [123, "", "   ", "A" * 101],
)
def test_get_equipment_history_rejects_invalid_ids(monkeypatch, equipment_id):
    monkeypatch.setattr(server, "connect", fail_if_database_accessed)

    result = server.get_equipment_history(equipment_id)

    assert result["ok"] is False
    assert "error" in result


def test_get_equipment_history_returns_matching_incident():
    result = server.get_equipment_history("Disk-B03")

    assert result["ok"] is True
    assert any(
        item["equipment"] == "Disk-B03"
        for item in result["items"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"equipment_id": ""},
        {"equipment_id": "A" * 101},
        {"title": "   "},
        {"title": "A" * 181},
        {"description": ""},
        {"description": "A" * 4001},
        {"idempotency_key": ""},
        {"idempotency_key": "K" * 201},
        {"evidence": []},
        {"evidence": [123]},
        {"evidence": ["preuve"] * 31},
        {"evidence": ["A" * 1001]},
    ],
)
def test_create_ticket_rejects_invalid_data_without_database_access(
    monkeypatch,
    changes,
):
    monkeypatch.setattr(server, "connect", fail_if_database_accessed)

    arguments = {
        "equipment_id": "Disk-B03",
        "title": "Alerte disque",
        "description": "Pré-alerte observée.",
        "evidence": ["Alerte fictive de démonstration"],
        "idempotency_key": "TEST-AUTOMATED-VALIDATION",
    }
    arguments.update(changes)

    result = server.create_ticket(**arguments)

    assert result["ok"] is False
    assert "error" in result


@pytest.mark.parametrize(
    "ticket_id, approval_phrase",
    [
        ("DRAFT-12345678", "APPROVE MaintiDoc ticket DRAFT-12345678"),
        ("DRAFT-12345678", ""),
        ("UNKNOWN", "APPROVE MaintiDoc ticket UNKNOWN"),
    ],
)
def test_approve_ticket_is_disabled_without_human_authentication(
    monkeypatch,
    ticket_id,
    approval_phrase,
):
    monkeypatch.setattr(server, "connect", fail_if_database_accessed)

    result = server.approve_ticket(ticket_id, approval_phrase)

    assert result["ok"] is False
    assert "authentification humaine" in result["error"]
