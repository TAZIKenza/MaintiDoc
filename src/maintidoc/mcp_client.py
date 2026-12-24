import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .policy import authorize_mcp_tool
from .logging_config import get_logger


logger = get_logger("mcp_client")


ROOT_DIR = Path(__file__).resolve().parents[2]
SERVER_MODULE = "mcp_server.server"


# Contrat strict des outils MCP publics.
TOOL_ARGUMENTS = {
    "get_equipment_history": {"equipment_id"},
    "get_open_tickets": set(),
    "system_limits": set(),
}


def _validate_arguments(tool_name: str, arguments: dict) -> None:
    if tool_name not in TOOL_ARGUMENTS:
        raise ValueError("Outil MCP inconnu ou non exposé.")

    if not isinstance(arguments, dict):
        raise ValueError("Les arguments doivent être un dictionnaire.")

    expected = TOOL_ARGUMENTS[tool_name]

    if set(arguments) != expected:
        raise ValueError(
            f"Arguments invalides pour {tool_name}. "
            f"Attendus : {sorted(expected)}."
        )

    if tool_name == "get_equipment_history":
        equipment_id = arguments["equipment_id"]

        if not isinstance(equipment_id, str) or not equipment_id.strip():
            raise ValueError("Identifiant équipement invalide.")

        if len(equipment_id) > 100:
            raise ValueError("Identifiant équipement trop long.")


def _extract_result(result: Any) -> dict:
    """Convertit le résultat MCP en dictionnaire Python."""

    if getattr(result, "isError", False):
        return {
            "ok": False,
            "error": "Le serveur MCP a signalé une erreur.",
        }

    structured = getattr(result, "structuredContent", None)

    if isinstance(structured, dict):
        return structured

    for item in getattr(result, "content", []):
        text = getattr(item, "text", None)

        if not text:
            continue

        try:
            parsed = json.loads(text)

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            continue

    return {
        "ok": False,
        "error": "Format de réponse MCP non reconnu.",
    }


async def _call_mcp_tool_async(
    tool_name: str,
    arguments: dict,
) -> dict:
    """Ouvre une session MCP, appelle un outil public et ferme la session."""

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", SERVER_MODULE],
        cwd=str(ROOT_DIR),
        env=None,
    )

    async with stdio_client(server_params) as (
        read_stream,
        write_stream,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            available_tools = await session.list_tools()

            tool_names = {
                tool.name
                for tool in available_tools.tools
            }

            if tool_name not in tool_names:
                return {
                    "ok": False,
                    "error": f"Outil absent du serveur MCP : {tool_name}.",
                }

            result = await session.call_tool(
                tool_name,
                arguments=arguments,
            )

            return _extract_result(result)


def _execute_mcp_tool(tool_name: str, arguments: dict) -> dict:
    """Exécute un outil MCP public après validation."""

    try:
        _validate_arguments(tool_name, arguments)

        return asyncio.run(
            _call_mcp_tool_async(tool_name, arguments)
        )

    except Exception:
        logger.error("MCP tool execution failed.")
        return {
            "ok": False,
            "error": "Une erreur technique est survenue lors de l'appel MCP.",
        }


def call_mcp_tool(
    tool_name: str,
    arguments: dict | None = None,
    role: str = "viewer",
) -> dict:
    """Interface g?n?rale des outils MCP publics avec contr?le RBAC."""

    authorization = authorize_mcp_tool(tool_name, role)

    if not authorization["allowed"]:
        return {
            "ok": False,
            "error": authorization["reason"],
        }

    return _execute_mcp_tool(
        tool_name,
        arguments if arguments is not None else {},
    )
