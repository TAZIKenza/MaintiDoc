from maintidoc.planner import plan_intent
from maintidoc.policy import (
    authorize_intent,
    authorize_mcp_tool,
)


def test_empty_question_is_unclear():
    assert plan_intent("")["intent"] == "unclear"


def test_equipment_history():
    result = plan_intent("Donne-moi l'historique de Fabric-A")

    assert result["intent"] == "equipment_history"
    assert result["equipment_id"] == "Fabric-A"


def test_open_tickets():
    result = plan_intent("Affiche les tickets ouverts")

    assert result["intent"] == "open_tickets"


def test_ticket_request():
    result = plan_intent("Créer un ticket pour Disk-B03")

    assert result["intent"] == "ticket_request"
    assert result["equipment_id"] == "Disk-B03"


def test_document_question():
    result = plan_intent("Comment fonctionne le multipathing SAN ?")

    assert result["intent"] == "doc_question"


def test_out_of_scope():
    result = plan_intent("Donne-moi une recette de gâteau")

    assert result["intent"] == "out_of_scope"


def test_approve_ticket_is_forbidden():
    result = authorize_mcp_tool("approve_ticket")

    assert result["allowed"] is False


def test_unknown_tool_is_forbidden():
    result = authorize_mcp_tool("delete_equipment")

    assert result["allowed"] is False


def test_create_ticket_is_not_exposed_through_mcp():
    result = authorize_mcp_tool("create_ticket")

    assert result["allowed"] is False
    assert result["allowed"] is False


def test_ticket_request_remains_recognized_without_mcp_execution():
    result = plan_intent("Cr\u00e9er un ticket pour Disk-B03")

    assert result["intent"] == "ticket_request"
    assert result["equipment_id"] == "Disk-B03"



def test_equipment_history_french_disk_identifier():
    result = plan_intent(
        "Que rapporte l'historique concernant le disque B03 ?"
    )

    assert result["intent"] == "equipment_history"
    assert result["equipment_id"] == "Disk-B03"


def test_equipment_history_spaced_disk_identifier():
    result = plan_intent(
        "Donne-moi l'historique de Disk B03"
    )

    assert result["intent"] == "equipment_history"
    assert result["equipment_id"] == "Disk-B03"


def test_equipment_history_hyphenated_disk_identifier():
    result = plan_intent(
        "Donne-moi l'historique de Disk-B03"
    )

    assert result["intent"] == "equipment_history"
    assert result["equipment_id"] == "Disk-B03"
