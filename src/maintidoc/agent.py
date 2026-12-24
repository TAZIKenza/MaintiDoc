from typing import TypedDict
import time

from qdrant_client import models

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from .retrieval import hybrid_retrieve, select_candidates_by_rrf
from .reranking import rerank, fuse_rankings
from .generation import answer_from_evidence, is_reliable_evidence
from .planner import plan_intent
from .policy import authorize_intent
from .mcp_client import call_mcp_tool
from .logging_config import get_logger
from .monitoring import record_question
from .documents import list_documents, can_read
from .config import DOC_ID, DOC_REVISION


logger = get_logger("agent")


# Le tableau des questions de test ne doit pas servir de preuve.
TEST_ELEMENT_IDS = ["page_0007_table_02"] + [
    f"page_0007_table_02_row_{number:03d}" for number in range(2, 14)
]

HIDE_TEST_TABLE = models.Filter(
    must_not=[
        models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=DOC_ID),
                ),
                models.FieldCondition(
                    key="element_id",
                    match=models.MatchAny(any=TEST_ELEMENT_IDS),
                ),
            ]
        )
    ]
)


class MaintiDocState(TypedDict, total=False):
    question: str
    role: str
    query: str
    attempt: int
    intent: str
    equipment_id: str | None
    retrieval: dict
    answer: dict


def make_answer(
    status,
    answer,
    citations=None,
    uncertainties=None,
    clarification_question=None,
    clarification_type=None,
):
    return {
        "status": status,
        "answer": answer,
        "citations": citations or [],
        "uncertainties": uncertainties or [],
        "clarification_question": clarification_question,
        "clarification_type": clarification_type,
    }


def analyze_question(state):

    question = state.get("question", "").strip()

    if not question:
        return {
            "answer": make_answer(
                "needs_clarification",
                "La question est vide.",
                clarification_question=(
                    "Veuillez poser une question sur la documentation SAN."
                ),
            )
        }

    plan = plan_intent(question)
    intent = plan["intent"]
    equipment_id = plan.get("equipment_id")

    role = state.get("role", "viewer")
    authorization = authorize_intent(intent, role)

    if not authorization["allowed"]:
        return {
            "answer": make_answer(
                "needs_clarification"
                if intent == "unclear"
                else "out_of_scope",
                authorization["reason"],
                clarification_question=(
                    "Précisez votre question concernant le stockage SAN."
                    if intent == "unclear"
                    else None
                ),
            )
        }

    if intent == "equipment_history" and not equipment_id:
        return {
            "answer": make_answer(
                "needs_clarification",
                "Je peux consulter l'historique d'un équipement.",
                clarification_question=(
                    "Quel est l'identifiant de l'équipement ? "
                    "Exemple : Fabric-A, Disk-B03 ou Volume-DB."
                ),
                clarification_type="equipment_id",
            )
        }

    if intent == "ticket_request":
        return {
            "answer": make_answer(
                "needs_clarification",
                (
                    "Je peux préparer un brouillon de ticket, "
                    "mais je ne créerai rien sans votre confirmation."
                ),
                clarification_question=(
                    "Décrivez le problème rencontré sur l'équipement "
                    "et indiquez les éléments qui permettent de le constater. "
                    "Exemple : Disk-B03 présente une anomalie de capacité "
                    "et une alerte a été observée."
                ),
            )
        }

    return {
        "query": question,
        "intent": intent,
        "equipment_id": equipment_id,
        "attempt": 0,
    }


def retrieve_node(state):
    role = state.get("role", "viewer")

    # Le manuel SAN principal et les documents actifs.
    candidates = {(DOC_ID, DOC_REVISION)}
    candidates.update(
        (doc["document_id"], doc["revision"])
        for doc in list_documents(active_only=True)
    )

    # On ne garde que les documents autorisés pour ce rôle.
    allowed_documents = sorted(
        item for item in candidates if can_read(item[0], role)
    )

    if not allowed_documents:
        return {"retrieval": {}}

    result = hybrid_retrieve(
        state["query"],
        documents=allowed_documents,
        text_filter=HIDE_TEST_TABLE,
    )

    return {
        "retrieval": result
    }


def rewrite_node(state):

    question = state["question"]

    return {
        "query": (
            question
            + " SAN maintenance "
            + "technical procedure troubleshooting"
        ),
        "attempt": state.get("attempt", 0) + 1,
    }


def history_node(state):

    result = call_mcp_tool(
        "get_equipment_history",
        {
            "equipment_id": state["equipment_id"]
        },
        role=state.get("role", "viewer"),
    )

    if not result.get("ok"):
        return {
            "answer": make_answer(
                "error",
                "Impossible de consulter l'historique de cet équipement.",
                uncertainties=[result.get("error", "Erreur MCP inconnue.")],
            )
        }

    items = result.get("items", [])

    if not items:
        message = (
            f"Aucun incident de démonstration trouvé "
            f"pour {state['equipment_id']}."
        )
    else:
        lines = [
            f"Historique de démonstration : {state['equipment_id']}",
            "",
        ]

        for item in items:
            lines.append(
                f"- {item.get('incident_id', 'Sans identifiant')} "
                f"({item.get('date', 'Date inconnue')}) : "
                f"{item.get('description', 'Aucune description')} "
                f"[Statut : {item.get('status', 'inconnu')}]"
            )

        message = "\n".join(lines)

    return {
        "answer": make_answer(
            "completed",
            message,
            uncertainties=[
                "Ces données proviennent de la base fictive de démonstration."
            ],
        )
    }


def open_tickets_node(state):

    result = call_mcp_tool(
        "get_open_tickets",
        {},
        role=state.get("role", "viewer"),
    )

    if not result.get("ok"):
        return {
            "answer": make_answer(
                "error",
                "Impossible de consulter les tickets.",
                uncertainties=[result.get("error", "Erreur MCP inconnue.")],
            )
        }

    items = result.get("items", [])

    if not items:
        message = "Aucun ticket ouvert ou en attente de validation."
    else:
        lines = [
            "Tickets ouverts ou en attente de validation :",
            "",
        ]

        for item in items:
            lines.append(
                f"- {item.get('ticket_id', 'Sans identifiant')} "
                f"| {item.get('equipment_id', 'Équipement inconnu')} "
                f"| {item.get('title', 'Sans titre')} "
                f"| {item.get('status', 'Statut inconnu')}"
            )

        message = "\n".join(lines)

    return {
        "answer": make_answer(
            "completed",
            message,
            uncertainties=[
                "Les tickets proviennent de la base de démonstration."
            ],
        )
    }


def route_initial(state):

    if state.get("answer"):
        return "end"

    intent = state.get("intent")

    if intent == "equipment_history":
        return "history"

    if intent == "open_tickets":
        return "open_tickets"

    return "retrieve"


def route_retrieval(state):

    retrieval = state.get("retrieval", {})
    text_hits = retrieval.get("text_hits", [])

    has_reliable_evidence = any(
        isinstance(hit, dict)
        and str(hit.get("text", "")).strip()
        and is_reliable_evidence(hit)
        for hit in text_hits
    )

    if has_reliable_evidence:
        return "answer"

    if state.get("attempt", 0) < 1:
        return "rewrite"

    return "clarify"


def answer_node(state):

    retrieval = state.get("retrieval", {})

    candidates = [
        item
        for item in retrieval.get("text_hits", [])
        if item.get("text", "").strip()
    ]

    # Le RRF sélectionne les passages issus des meilleures pages.
    candidates = select_candidates_by_rrf(
        candidates,
        retrieval.get("ranked_pages", []),
        retrieval.get("page_scores", {}),
    )

    try:
        reranked_candidates = rerank(
            state["question"],
            candidates,
            top_k=len(candidates),
        )

        candidates = fuse_rankings(
            candidates,
            reranked_candidates,
        )[:5]

    except Exception:
        logger.warning(
            "Reranking failed; using the first five RRF candidates."
        )
        candidates = candidates[:5]

    images = retrieval.get("image_hits", [])

    result = answer_from_evidence(
        state["question"],
        candidates,
        images,
    )

    return {
        "answer": result
    }



def clarify_node(state):

    return {
        "answer": make_answer(
            "insufficient_evidence",
            (
                "Les résultats ne permettent pas "
                "de répondre de manière fiable."
            ),
            uncertainties=[
                "Les résultats sont insuffisants."
            ],
            clarification_question=(
                "Précisez l'équipement, le code "
                "d'alarme ou la procédure recherchée."
            ),
        )
    }


def build_graph():

    workflow = StateGraph(MaintiDocState)

    workflow.add_node("analyze", analyze_question)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("answer", answer_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("history", history_node)
    workflow.add_node("open_tickets", open_tickets_node)

    workflow.add_edge(START, "analyze")

    workflow.add_conditional_edges(
        "analyze",
        route_initial,
        {
            "retrieve": "retrieve",
            "history": "history",
            "open_tickets": "open_tickets",
            "end": END,
        },
    )

    workflow.add_conditional_edges(
        "retrieve",
        route_retrieval,
        {
            "answer": "answer",
            "rewrite": "rewrite",
            "clarify": "clarify",
        },
    )

    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("answer", END)
    workflow.add_edge("clarify", END)
    workflow.add_edge("history", END)
    workflow.add_edge("open_tickets", END)

    return workflow.compile()


maintidoc_graph = build_graph()


def ask(question, role="viewer"):
    start = time.perf_counter()

    try:
        result = maintidoc_graph.invoke({
            "question": question,
            "role": role,
        })

        answer = result.get("answer", {})
        duration = time.perf_counter() - start

        record_question(duration, success=True)
        logger.info("Question processed in %.3f seconds", duration)

        return answer

    except Exception:
        duration = time.perf_counter() - start
        record_question(duration, success=False)
        logger.exception("Question processing failed after %.3f seconds", duration)
        raise