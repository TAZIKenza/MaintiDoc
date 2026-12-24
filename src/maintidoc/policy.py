ROLES = {"admin", "technician", "viewer"}

ALLOWED_INTENTS = {
    "doc_question",
    "equipment_history",
    "open_tickets",
    "ticket_request",
}

ROLE_INTENTS = {
    "admin": ALLOWED_INTENTS,
    "technician": ALLOWED_INTENTS,
    "viewer": {
        "doc_question",
    },
}

ALLOWED_MCP_TOOLS = {
    "get_equipment_history",
    "get_open_tickets",
    "system_limits",
}

ROLE_MCP_TOOLS = {
    "admin": ALLOWED_MCP_TOOLS,
    "technician": ALLOWED_MCP_TOOLS,
    "viewer": set(),
}

FORBIDDEN_MCP_TOOLS = {
    "approve_ticket",
}


def authorize_intent(intent: str, role: str = "viewer") -> dict:
    if role not in ROLES:
        return {
            "allowed": False,
            "reason": "Rôle utilisateur invalide ou non reconnu.",
        }

    if intent == "out_of_scope":
        return {
            "allowed": False,
            "reason": "Cette demande est hors du périmètre MaintiDoc.",
        }

    if intent not in ALLOWED_INTENTS:
        return {
            "allowed": False,
            "reason": "L'intention n'est pas suffisamment claire.",
        }

    if intent not in ROLE_INTENTS[role]:
        return {
            "allowed": False,
            "reason": (
                "Votre rôle ne permet pas d'effectuer cette opération."
            ),
        }

    return {
        "allowed": True,
        "reason": "Intention autorisée.",
    }


def authorize_mcp_tool(
    tool_name: str,
    role: str = "viewer",
) -> dict:
    if tool_name in FORBIDDEN_MCP_TOOLS:
        return {
            "allowed": False,
            "reason": "L'approbation d'un ticket exige une validation humaine.",
        }

    if role not in ROLES:
        return {
            "allowed": False,
            "reason": "Rôle utilisateur invalide ou non reconnu.",
        }

    if tool_name not in ALLOWED_MCP_TOOLS:
        return {
            "allowed": False,
            "reason": "Outil MCP non autorisé.",
        }

    if tool_name not in ROLE_MCP_TOOLS[role]:
        return {
            "allowed": False,
            "reason": (
                "Votre rôle ne permet pas d'utiliser cet outil."
            ),
        }

    return {
        "allowed": True,
        "reason": "Outil MCP autorisé.",
    }
