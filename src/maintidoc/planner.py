import re
import unicodedata


def normalize(text: str) -> str:
    """Normalise le texte pour faciliter la détection des intentions."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )
    return re.sub(r"\s+", " ", text).strip()


def plan_intent(question: str) -> dict:
    """
    Détecte l'intention sans exécuter d'action.

    Intents :
    - doc_question
    - equipment_history
    - open_tickets
    - ticket_request
    - out_of_scope
    - unclear
    """
    if not isinstance(question, str) or not question.strip():
        return {
            "intent": "unclear",
            "confidence": "high",
            "equipment_id": None,
        }

    text = normalize(question)

    # Demandes sans rapport avec le périmètre SAN / MaintiDoc.
    out_of_scope_patterns = [
        r"\b(meteo|recette|football|politique|chanson)\b",
        r"\b(ecris|redige|traduis)\b.*\b(poeme|roman|chanson)\b",
    ]

    if any(re.search(pattern, text) for pattern in out_of_scope_patterns):
        return {
            "intent": "out_of_scope",
            "confidence": "high",
            "equipment_id": None,
        }
    # Une question SUR le manuel n'est pas une demande d'action.
    manual_patterns = [
        r"^comment\b",
        r"\bquelles? (verifications|informations|preuves)\b",
        r"\b(manuel|exemple de ticket)\b",
        r"\binc-\d+\b",
    ]

    if any(re.search(pattern, text) for pattern in manual_patterns):
        return {
            "intent": "doc_question",
            "confidence": "medium",
            "equipment_id": extract_equipment_id(question),
        }
    
    # Demande de création : elle prépare un brouillon, jamais une approbation.
    ticket_patterns = [
        r"\b(creer|cree|ouvrir|ouvrir un|ouvrir une)\b.*\b(ticket|incident|demande)\b",
        r"\b(ticket|incident)\b.*\b(creer|ouvrir|declarer)\b",
        r"\b(declarer|signaler)\b.*\b(panne|incident|probleme)\b",
    ]

    if any(re.search(pattern, text) for pattern in ticket_patterns):
        return {
            "intent": "ticket_request",
            "confidence": "high",
            "equipment_id": extract_equipment_id(question),
        }

    # Consultation des tickets ouverts ou en attente.
    ticket_list_patterns = [
        r"\b(tickets?|demandes?)\b.*\b(ouverts?|en attente|a valider|en cours)\b",
        r"\b(voir|afficher|lister|consulter)\b.*\b(tickets?|demandes?)\b",
        r"\b(quels|combien)\b.*\b(tickets?|demandes?)\b",
    ]

    if any(re.search(pattern, text) for pattern in ticket_list_patterns):
        return {
            "intent": "open_tickets",
            "confidence": "high",
            "equipment_id": None,
        }

    # Historique d'un équipement.
    history_patterns = [
        r"\b(historique|incidents?|pannes|interventions)\b",
        r"\b(antecedents|evenements passes)\b",
    ]

    wants_history = re.search(r"\b(historique|antecedents|evenements passes)\b", text)
    if any(re.search(pattern, text) for pattern in history_patterns) and (
        wants_history or extract_equipment_id(question)
    ):
        return {
            "intent": "equipment_history",
            "confidence": "high",
            "equipment_id": extract_equipment_id(question),
        }

    # Questions documentaires techniques : comportement actuel conservé.
    technical_terms = [
        "san", "stockage", "baie", "fabric", "switch",
        "lun", "raid", "multipathing", "iscsi", "fc",
        "fibre channel", "volume", "disque", "controleur",
        "alarme", "erreur", "configuration", "maintenance",
        "procedure", "diagnostic", "documentation", "disk",
        "mpio", "hba", "wwpn", "zoning", "alerte", "voyant",
        "led", "maintidoc", "fabrics", "incident", "panne",
    ]

    if any(re.search(rf"\b{term}s?\b", text) for term in technical_terms):
        return {
            "intent": "doc_question",
            "confidence": "medium",
            "equipment_id": extract_equipment_id(question),
        }

    # Les questions non reconnues ne déclenchent aucune action MCP.
    return {
        "intent": "unclear",
        "confidence": "low",
        "equipment_id": None,
    }


def extract_equipment_id(question: str) -> str | None:
    """
    Extrait les identifiants d'équipements SAN.

    Exemples :
    - Fabric-A
    - Disk-B03
    - Disk B03
    - Volume-DB
    - disque B03
    - disque numéro B03
    """

    normalized_question = normalize(question)

    # Formulations françaises et anglaises pour un disque.
    disk_match = re.search(
        r"\b(?:disque|disk)\s+(?:numero\s+)?([A-Za-z]?\d{2,})\b",
        normalized_question,
        flags=re.IGNORECASE,
    )

    if disk_match:
        return f"Disk-{disk_match.group(1).upper()}"

    # Identifiants explicites avec préfixe.
    match = re.search(
        r"\b(?:Fabric|Disk|Volume|SAN|Storage|Switch)[-_ ]?[A-Za-z0-9]+\b",
        question,
        flags=re.IGNORECASE,
    )

    if match:
        value = match.group(0).strip()
        value = re.sub(r"\s+", "-", value)
        return value

    return None
