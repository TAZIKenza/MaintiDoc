from maintidoc.policy import authorize_mcp_tool


def test_history_is_allowed():
    assert authorize_mcp_tool("get_equipment_history", role="technician")["allowed"]


def test_open_tickets_is_allowed():
    assert authorize_mcp_tool("get_open_tickets", role="technician")["allowed"]


def test_system_limits_is_allowed():
    assert authorize_mcp_tool("system_limits", role="technician")["allowed"]


def test_create_ticket_is_not_exposed():
    result = authorize_mcp_tool("create_ticket")

    assert result["allowed"] is False
    assert "non autorisé" in result["reason"].lower()


def test_approve_ticket_is_forbidden():
    result = authorize_mcp_tool("approve_ticket")

    assert result["allowed"] is False
    assert "validation humaine" in result["reason"].lower()


def test_unknown_tool_is_forbidden():
    assert authorize_mcp_tool("delete_equipment")["allowed"] is False



def test_viewer_cannot_use_mcp_tools():
    assert not authorize_mcp_tool(
        "get_equipment_history",
        role="viewer",
    )["allowed"]

    assert not authorize_mcp_tool(
        "get_open_tickets",
        role="viewer",
    )["allowed"]

    assert not authorize_mcp_tool(
        "system_limits",
        role="viewer",
    )["allowed"]


def test_admin_can_use_mcp_tools():
    assert authorize_mcp_tool(
        "get_equipment_history",
        role="admin",
    )["allowed"]


def test_approve_ticket_is_forbidden_for_every_role():
    for role in ("admin", "technician", "viewer"):
        result = authorize_mcp_tool(
            "approve_ticket",
            role=role,
        )
        assert result["allowed"] is False
