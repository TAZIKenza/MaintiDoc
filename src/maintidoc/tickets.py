# import hashlib

# from mcp_server.server import connect, create_ticket

# ROLES_AUTORISES = {"admin", "technician"}


# def preparer_brouillon(role, equipement, titre, description, preuves):
#     """Enregistre un brouillon de ticket (statut PENDING_APPROVAL)."""
#     if role not in ROLES_AUTORISES:
#         return {"ok": False, "error": "Votre rôle ne permet pas de créer un ticket."}

#     # Une preuve par ligne.
#     liste_preuves = [ligne.strip() for ligne in preuves.splitlines() if ligne.strip()]

#     # Même contenu = même clé, donc pas de doublon.
#     contenu = f"{equipement.strip()}|{titre.strip()}|{description.strip()}"
#     cle = hashlib.sha256(contenu.encode("utf-8")).hexdigest()

#     return create_ticket(equipement, titre, description, liste_preuves, cle)


# def lister_en_attente():
#     with connect() as db:
#         lignes = db.execute(
#             "SELECT * FROM tickets WHERE status = 'PENDING_APPROVAL' "
#             "ORDER BY created_at"
#         ).fetchall()

#     return [dict(ligne) for ligne in lignes]


# def decider_ticket(role, ticket_id, approuver):
#     """Validation humaine : réservée à l'administrateur connecté."""
#     if role != "admin":
#         return {"ok": False, "error": "Seul un administrateur peut valider."}

#     statut = "OPEN" if approuver else "REJECTED"

#     with connect() as db:
#         curseur = db.execute(
#             "UPDATE tickets SET status = ? "
#             "WHERE ticket_id = ? AND status = 'PENDING_APPROVAL'",
#             (statut, ticket_id),
#         )

#     if curseur.rowcount == 0:
#         return {"ok": False, "error": "Ticket introuvable ou déjà traité."}

#     return {"ok": True, "status": statut}

import hashlib

from mcp_server.server import connect, create_ticket

ROLES_AUTORISES = {"admin", "technician"}


def preparer_brouillon(role, equipement, titre, description, preuves):
    """Enregistre un brouillon de ticket (statut PENDING_APPROVAL)."""
    if role not in ROLES_AUTORISES:
        return {"ok": False, "error": "Votre rôle ne permet pas de créer un ticket."}

    # Une preuve par ligne.
    liste_preuves = [ligne.strip() for ligne in preuves.splitlines() if ligne.strip()]

    # Même contenu = même clé, donc pas de doublon.
    contenu = f"{equipement.strip()}|{titre.strip()}|{description.strip()}"
    cle = hashlib.sha256(contenu.encode("utf-8")).hexdigest()

    return create_ticket(equipement, titre, description, liste_preuves, cle)


def lister_en_attente():
    with connect() as db:
        lignes = db.execute(
            "SELECT * FROM tickets WHERE status = 'PENDING_APPROVAL' "
            "ORDER BY created_at"
        ).fetchall()

    return [dict(ligne) for ligne in lignes]


def decider_ticket(role, ticket_id, approuver):
    """Validation humaine : réservée à l'administrateur connecté."""
    if role != "admin":
        return {"ok": False, "error": "Seul un administrateur peut valider."}

    statut = "OPEN" if approuver else "REJECTED"

    with connect() as db:
        curseur = db.execute(
            "UPDATE tickets SET status = ? "
            "WHERE ticket_id = ? AND status = 'PENDING_APPROVAL'",
            (statut, ticket_id),
        )

    if curseur.rowcount == 0:
        return {"ok": False, "error": "Ticket introuvable ou déjà traité."}

    return {"ok": True, "status": statut}