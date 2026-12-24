import streamlit as st

from maintidoc.config import DOC_ID, ROOT_DIR
from maintidoc.documents import (
    get_document_roles,
    list_documents,
    set_document_roles,
)
from maintidoc.logging_config import get_logger
from maintidoc.ocr import lire_notes, valider_note
from maintidoc.tickets import decider_ticket, lister_en_attente

logger = get_logger("panneaux")


def panneau_tickets(role):
    with st.expander("Valider les tickets"):
        tickets = lister_en_attente()

        if not tickets:
            st.info("Aucun ticket en attente.")

        for ticket in tickets:
            numero = ticket["ticket_id"]
            st.markdown(f"**{numero} | {ticket['equipment_id']}**")
            st.text(ticket["title"])
            st.text(ticket["description"])
            st.text("Preuves : " + ticket["evidence"])

            gauche, droite = st.columns(2)
            oui = gauche.button("Approuver", key=f"oui_{numero}")
            non = droite.button("Refuser", key=f"non_{numero}")

            if oui or non:
                resultat = decider_ticket(role, numero, approuver=oui)

                if resultat["ok"]:
                    logger.info(
                        "Ticket %s -> %s par %s", numero, resultat["status"],
                        st.session_state.get("auth_username"),
                    )
                    st.rerun()

                st.error(resultat["error"])


def panneau_ocr():
    with st.expander("Vérifier les textes lus par OCR"):
        a_verifier = [n for n in lire_notes() if not n["human_verified"]]

        if not a_verifier:
            st.info("Aucune note à vérifier.")
            return

        # Une seule note à la fois.
        note = a_verifier[0]
        numero = note["element_id"]

        st.caption(f"Page {note['page']} | {len(a_verifier)} note(s) restante(s)")
        st.image(str(ROOT_DIR / note["image_path"]))
        texte = st.text_area("Corrigez le texte", note["text"], key=f"txt_{numero}")

        if st.button("Valider ce texte", key=f"ok_{numero}"):
            try:
                valider_note(numero, texte)
            except Exception:
                logger.exception("OCR validation failed.")
                st.error("Validation impossible. Vérifiez Qdrant et les journaux.")
            else:
                st.rerun()


def panneau_droits():
    with st.expander("Droits de lecture des documents"):
        noms = {DOC_ID: "Manuel SAN principal"}
        noms.update(
            (doc["document_id"], doc["filename"])
            for doc in list_documents(active_only=True)
        )

        document_id = st.selectbox(
            "Document", list(noms), format_func=noms.get
        )
        roles = st.multiselect(
            "Qui peut lire ? (l'administrateur lit toujours)",
            ["technician", "viewer"],
            default=sorted(get_document_roles(document_id) - {"admin"}),
            key=f"roles_{document_id}",
        )

        if st.button("Enregistrer les droits"):
            set_document_roles(document_id, roles)
            st.success("Droits enregistrés.")


def afficher_panneaux(role):
    if role == "admin":
        panneau_tickets(role)
        panneau_ocr()
        panneau_droits()