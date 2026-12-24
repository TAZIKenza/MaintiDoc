from maintidoc.agent import route_retrieval


def test_retrieval_routes_to_answer_with_documentary_text():
    state = {
        "attempt": 0,
        "retrieval": {
            "text_hits": [
                {
                    "text": "Le disque Disk-B03 est opérationnel.",
                    "modality": "text",
                }
            ],
            "image_hits": [],
        },
    }

    assert route_retrieval(state) == "answer"


def test_retrieval_rewrites_when_only_unverified_ocr_is_found():
    state = {
        "attempt": 0,
        "retrieval": {
            "text_hits": [
                {
                    "text": "Disk-B03 : anomalie détectée.",
                    "modality": "ocr_text",
                    "human_verified": False,
                }
            ],
            "image_hits": [],
        },
    }

    assert route_retrieval(state) == "rewrite"


def test_retrieval_accepts_human_verified_secondary_evidence():
    state = {
        "attempt": 0,
        "retrieval": {
            "text_hits": [
                {
                    "text": "Disk-B03 : anomalie détectée.",
                    "modality": "ocr_text",
                    "human_verified": True,
                }
            ],
            "image_hits": [],
        },
    }

    assert route_retrieval(state) == "answer"

def test_retrieval_clarifies_after_unsuccessful_rewrite():
    state = {
        "attempt": 1,
        "retrieval": {
            "text_hits": [
                {
                    "text": "Texte OCR non vérifié.",
                    "modality": "ocr_text",
                    "human_verified": False,
                }
            ],
            "image_hits": [],
        },
    }

    assert route_retrieval(state) == "clarify"


def test_retrieval_does_not_answer_from_images_only():
    state = {
        "attempt": 0,
        "retrieval": {
            "text_hits": [],
            "image_hits": [
                {"description": "Image d'un disque SAN."}
            ],
        },
    }

    assert route_retrieval(state) == "rewrite"


def test_retrieval_ignores_empty_text_evidence():
    state = {
        "attempt": 0,
        "retrieval": {
            "text_hits": [
                {
                    "text": "   ",
                    "modality": "text",
                }
            ],
            "image_hits": [],
        },
    }

    assert route_retrieval(state) == "rewrite"



from maintidoc import agent


def test_ask_empty_question_returns_clarification():
    result = agent.ask("   ")

    assert result["status"] == "needs_clarification"


def test_ask_out_of_scope_question_does_not_retrieve(monkeypatch):
    def unexpected_retrieval(*args, **kwargs):
        raise AssertionError("La recherche ne doit pas être appelée.")

    monkeypatch.setattr(agent, "hybrid_retrieve", unexpected_retrieval)

    result = agent.ask("Quelle est la météo aujourd'hui ?")

    assert result["status"] == "out_of_scope"


def test_ask_history_without_equipment_id_requests_clarification(monkeypatch):
    def unexpected_mcp_call(*args, **kwargs):
        raise AssertionError("MCP ne doit pas être appelé sans identifiant.")

    monkeypatch.setattr(agent, "call_mcp_tool", unexpected_mcp_call)

    result = agent.ask("Donne-moi l'historique de cet équipement", role="technician")

    assert result["status"] == "needs_clarification"
    assert result["clarification_type"] == "equipment_id"


def test_ask_history_routes_to_mcp_and_returns_history(monkeypatch):
    calls = []

    def fake_mcp_call(tool_name, arguments, **kwargs):
        calls.append((tool_name, arguments))
        return {
            "ok": True,
            "items": [
                {
                    "incident_id": "INC-002",
                    "date": "2026-10-02",
                    "description": "Observation fictive",
                    "status": "closed",
                }
            ],
        }

    monkeypatch.setattr(agent, "call_mcp_tool", fake_mcp_call)

    result = agent.ask("Donne-moi l'historique de Disk-B03", role="technician")

    assert len(calls) == 1
    assert calls[0][0] == "get_equipment_history"
    assert calls[0][1] == {"equipment_id": "Disk-B03"}
    assert "INC-002" in result["answer"]


def test_ask_propagates_ollama_error_through_graph(monkeypatch):
    evidence = [
        {
            "text": "Le multipathing SAN utilise plusieurs chemins.",
            "modality": "text",
            "document_id": "SAN-MAN-001",
            "page": 3,
            "element_id": "page_03_text",
        }
    ]

    monkeypatch.setattr(
        agent,
        "hybrid_retrieve",
        lambda query, **kwargs: {
            "text_hits": evidence,
            "image_hits": [],
            "ranked_pages": [],
            "page_scores": {},
        },
    )

    monkeypatch.setattr(
        agent,
        "select_candidates_by_rrf",
        lambda candidates, *args: candidates,
    )

    monkeypatch.setattr(
        agent,
        "rerank",
        lambda question, candidates, top_k: candidates,
    )

    monkeypatch.setattr(
        agent,
        "answer_from_evidence",
        lambda question, candidates, images: {
            "status": "error",
            "answer": "Service de génération indisponible.",
            "citations": [],
            "uncertainties": ["Erreur technique"],
            "clarification_question": None,
        },
    )

    result = agent.ask("Comment fonctionne le multipathing SAN ?")

    assert result["status"] == "error"
    assert "indisponible" in result["answer"]
    assert "Erreur technique" in result["uncertainties"]


def test_ask_rewrites_then_clarifies_without_reliable_evidence(monkeypatch):
    calls = []

    def fake_retrieval(query, **kwargs):
        calls.append(query)
        return {
            "text_hits": [
                {
                    "text": "Disk-B03 : anomalie détectée.",
                    "modality": "ocr_text",
                    "human_verified": False,
                }
            ],
            "image_hits": [],
            "ranked_pages": [],
            "page_scores": {},
        }

    monkeypatch.setattr(agent, "hybrid_retrieve", fake_retrieval)

    result = agent.ask("Quelle est l'alarme SAN ?")

    assert len(calls) == 2
    assert calls[0] != calls[1]
    assert result["status"] == "insufficient_evidence"


def test_ask_open_tickets_routes_to_mcp(monkeypatch):
    calls = []

    def fake_mcp_call(tool_name, arguments, **kwargs):
        calls.append((tool_name, arguments))
        return {
            "ok": True,
            "items": [
                {
                    "ticket_id": "TICKET-001",
                    "equipment_id": "Disk-B03",
                    "title": "Vérification du disque",
                    "status": "open",
                },
                {
                    "ticket_id": "TICKET-002",
                    "equipment_id": "Fabric-A",
                    "title": "Contrôle du multipathing",
                    "status": "pending",
                },
            ],
        }

    monkeypatch.setattr(agent, "call_mcp_tool", fake_mcp_call)

    result = agent.ask("Liste les tickets ouverts", role="technician")

    assert len(calls) == 1
    assert calls[0] == ("get_open_tickets", {})
    assert result["status"] == "completed"
    assert "TICKET-001" in result["answer"]
    assert "TICKET-002" in result["answer"]


def test_ask_open_tickets_handles_empty_result(monkeypatch):
    monkeypatch.setattr(
        agent,
        "call_mcp_tool",
        lambda tool_name, arguments, **kwargs: {
            "ok": True,
            "items": [],
        },
    )

    result = agent.ask("Liste les tickets ouverts", role="technician")

    assert result["status"] == "completed"
    assert "Aucun ticket ouvert" in result["answer"]


def test_ask_open_tickets_propagates_mcp_error(monkeypatch):
    monkeypatch.setattr(
        agent,
        "call_mcp_tool",
        lambda tool_name, arguments, **kwargs: {
            "ok": False,
            "error": "Serveur MCP indisponible.",
        },
    )

    result = agent.ask("Liste les tickets ouverts", role="technician")

    assert result["status"] == "error"
    assert "Impossible de consulter les tickets" in result["answer"]
    assert "Serveur MCP indisponible." in result["uncertainties"]


def test_ticket_request_does_not_call_mcp_without_confirmation(monkeypatch):
    def unexpected_mcp_call(*args, **kwargs):
        raise AssertionError(
            "Aucun appel MCP ne doit être effectué sans confirmation."
        )

    monkeypatch.setattr(agent, "call_mcp_tool", unexpected_mcp_call)

    result = agent.ask(
        "Crée un ticket pour le disque Disk-B03 à cause d'une anomalie."
    , role="technician")

    assert result["status"] == "needs_clarification"
    assert "confirmation" in result["answer"].lower()

def test_answer_node_uses_fused_ranking(monkeypatch):
    candidates = [
        {"element_id": "A", "text": "Passage A"},
        {"element_id": "B", "text": "Passage B"},
        {"element_id": "C", "text": "Passage C"},
        {"element_id": "D", "text": "Passage D"},
    ]

    captured = {}

    monkeypatch.setattr(
        agent,
        "select_candidates_by_rrf",
        lambda items, *args: items,
    )

    monkeypatch.setattr(
        agent,
        "rerank",
        lambda question, items, top_k: [
            candidates[2],
            candidates[0],
            candidates[1],
            candidates[3],
        ],
    )

    def fake_answer(question, items, images):
        captured["ids"] = [
            item["element_id"] for item in items
        ]
        captured["images"] = images

        return {"status": "completed", "answer": "Réponse test"}

    monkeypatch.setattr(
        agent,
        "answer_from_evidence",
        fake_answer,
    )

    images = [{"modality": "image"}]

    result = agent.answer_node({
        "question": "Question SAN",
        "retrieval": {
            "text_hits": candidates,
            "image_hits": images,
            "ranked_pages": [],
            "page_scores": {},
        },
    })

    assert captured["ids"] == ["A", "C", "B", "D"]
    assert captured["images"] == images
    assert result["answer"]["status"] == "completed"

def test_answer_node_falls_back_to_rrf_when_reranking_fails(monkeypatch):
    candidates = [
        {"element_id": f"P{i}", "text": f"Passage {i}"}
        for i in range(1, 7)
    ]

    captured = {}

    monkeypatch.setattr(
        agent,
        "select_candidates_by_rrf",
        lambda items, *args: items,
    )

    def failing_rerank(question, items, top_k):
        raise RuntimeError("CrossEncoder indisponible")

    monkeypatch.setattr(agent, "rerank", failing_rerank)

    def fake_answer(question, items, images):
        captured["ids"] = [
            item["element_id"] for item in items
        ]
        return {"status": "completed", "answer": "Réponse test"}

    monkeypatch.setattr(agent, "answer_from_evidence", fake_answer)

    result = agent.answer_node({
        "question": "Question SAN",
        "retrieval": {
            "text_hits": candidates,
            "image_hits": [],
            "ranked_pages": [],
            "page_scores": {},
        },
    })

    assert captured["ids"] == ["P1", "P2", "P3", "P4", "P5"]
    assert result["answer"]["status"] == "completed"
