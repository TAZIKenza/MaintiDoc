import pytest

from maintidoc import mcp_client
from maintidoc.mcp_client import (
    TOOL_ARGUMENTS,
    _validate_arguments,
    call_mcp_tool,
)


def test_public_tool_contract():
    assert set(TOOL_ARGUMENTS) == {
        "get_equipment_history",
        "get_open_tickets",
        "system_limits",
    }


@pytest.mark.parametrize(
    "tool_name",
    ["create_ticket", "approve_ticket", "delete_equipment"],
)
def test_sensitive_or_unknown_tools_are_blocked(tool_name):
    result = call_mcp_tool(tool_name, {})

    assert result["ok"] is False


def test_get_open_tickets_arguments():
    _validate_arguments("get_open_tickets", {})


def test_system_limits_arguments():
    _validate_arguments("system_limits", {})


def test_history_requires_equipment_id():
    with pytest.raises(ValueError):
        _validate_arguments("get_equipment_history", {})


def test_history_rejects_extra_arguments():
    with pytest.raises(ValueError):
        _validate_arguments(
            "get_equipment_history",
            {
                "equipment_id": "Fabric-A",
                "extra": "not allowed",
            },
        )


@pytest.mark.parametrize(
    "equipment_id",
    ["", "   ", None, 123],
)
def test_history_rejects_invalid_equipment_id(equipment_id):
    with pytest.raises(ValueError):
        _validate_arguments(
            "get_equipment_history",
            {"equipment_id": equipment_id},
        )


def test_history_rejects_too_long_equipment_id():
    with pytest.raises(ValueError):
        _validate_arguments(
            "get_equipment_history",
            {"equipment_id": "A" * 101},
        )


def test_history_accepts_valid_equipment_id():
    _validate_arguments(
        "get_equipment_history",
        {"equipment_id": "Disk-B03"},
    )


def test_arguments_must_be_dictionary():
    with pytest.raises(ValueError):
        _validate_arguments("get_open_tickets", None)


def test_public_tools_reject_unexpected_arguments():
    with pytest.raises(ValueError):
        _validate_arguments(
            "get_open_tickets",
            {"unexpected": True},
        )


def test_create_ticket_never_reaches_mcp_execution(monkeypatch):
    def unexpected_execution(*args, **kwargs):
        raise AssertionError(
            "La création de ticket ne doit pas atteindre MCP."
        )

    monkeypatch.setattr(
        mcp_client,
        "_execute_mcp_tool",
        unexpected_execution,
    )

    result = call_mcp_tool(
        "create_ticket",
        {
            "equipment_id": "Disk-B03",
            "title": "Vérification du disque",
            "description": "Anomalie constatée.",
            "evidence": ["Document SAN page 12"],
            "idempotency_key": "test-001",
        },
    )

    assert result["ok"] is False


def test_approve_ticket_never_reaches_mcp_execution(monkeypatch):
    def unexpected_execution(*args, **kwargs):
        raise AssertionError(
            "L'approbation ne doit jamais atteindre MCP."
        )

    monkeypatch.setattr(
        mcp_client,
        "_execute_mcp_tool",
        unexpected_execution,
    )

    result = call_mcp_tool(
        "approve_ticket",
        {
            "ticket_id": "DRAFT-TEST",
            "approval_phrase": "APPROVE MaintiDoc ticket DRAFT-TEST",
        },
    )

    assert result["ok"] is False
