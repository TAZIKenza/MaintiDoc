import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from maintidoc.agent import ask
from maintidoc.auth import (
    authenticate_user_with_role,
    create_user_by_admin,
    has_user,
)
from maintidoc.logging_config import get_logger
from maintidoc.monitoring import get_metrics, check_services
from uuid import uuid4
from maintidoc.documents import list_documents, register_document
from maintidoc.ingestion import ingest
from maintidoc.tickets import preparer_brouillon
from panneaux import afficher_panneaux


logger = get_logger("streamlit")


st.set_page_config(
    page_title="MaintiDoc",
    page_icon="🛠️",
    layout="wide",
)


# ============================================================
# AUTHENTIFICATION
# ============================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:

    st.title("🛠️ MaintiDoc")
    st.subheader("Connexion")
    st.caption(
        "Veuillez vous authentifier pour accéder "
        "à l'assistant documentaire SAN."
    )

    try:
        account_exists = has_user()
    except Exception:
        logger.error("Authentication database access failed.")
        st.error(
            "Impossible d'accéder au système d'authentification."
        )
        st.stop()

    if not account_exists:
        st.error(
            "Aucun compte n'est configuré. "
            "Veuillez initialiser le compte depuis le terminal."
        )
        st.stop()

    with st.form("login_form", clear_on_submit=True):

        username = st.text_input(
            "Identifiant",
            max_chars=50,
        )

        password = st.text_input(
            "Mot de passe",
            type="password",
        )

        submitted = st.form_submit_button(
            "Se connecter",
            use_container_width=True,
        )

    if submitted:

        try:
            user = authenticate_user_with_role(
                username,
                password,
            )

        except Exception:
            logger.error("Authentication attempt failed.")
            st.error(
                "Une erreur technique est survenue. "
                "Veuillez réessayer."
            )
            st.stop()

        if user:
            st.session_state.authenticated = True
            st.session_state.auth_username = user["username"]
            st.session_state.auth_role = user["role"]
            st.session_state.history = []
            st.session_state.pending_question = None

            st.rerun()

        else:
            st.error(
                "Identifiant ou mot de passe incorrect."
            )

    st.stop()


# ============================================================
# APPLICATION MAINTIDOC
# ============================================================

st.title("🛠️ MaintiDoc")
st.subheader("Assistant documentaire intelligent SAN")
st.caption(
    "Prototype de recherche multimodale "
    "et assistance documentaire."
)

st.sidebar.title("MaintiDoc")

st.sidebar.success(
    "Connecté : "
    + st.session_state.get("auth_username", "Utilisateur")
)

role_labels = {
    "admin": "Administrateur",
    "technician": "Technicien",
    "viewer": "Lecteur",
}

current_role = st.session_state.get("auth_role", "viewer")

st.sidebar.caption(
    "Rôle : " + role_labels.get(current_role, "Non reconnu")
)

if current_role == "admin":

    with st.sidebar.expander("Gestion des comptes"):

        st.caption("Créer un nouveau compte utilisateur.")

        with st.form("create_user_form", clear_on_submit=True):

            new_username = st.text_input(
                "Identifiant",
                max_chars=50,
                key="new_account_username",
            )

            new_password = st.text_input(
                "Mot de passe",
                type="password",
                key="new_account_password",
            )

            new_role = st.selectbox(
                "Rôle",
                options=["admin", "technician", "viewer"],
                format_func=lambda role: {
                    "admin": "Administrateur",
                    "technician": "Technicien",
                    "viewer": "Lecteur",
                }[role],
                key="new_account_role",
            )

            create_submitted = st.form_submit_button(
                "Créer le compte",
                use_container_width=True,
            )

        if create_submitted:

            try:
                create_user_by_admin(
                    actor_username=st.session_state.auth_username,
                    username=new_username,
                    password=new_password,
                    role=new_role,
                )

                st.success(
                    f"Le compte « {new_username.strip()} » a été créé."
                )

            except ValueError as error:
                st.error(str(error))

            except PermissionError:
                st.error(
                    "Vous n'êtes pas autorisé à créer des comptes."
                )

            except Exception:
                logger.error("Account creation failed.")
                st.error(
                    "Une erreur technique est survenue "
                    "lors de la création du compte."
                )


st.sidebar.info(
    "Qdrant et Ollama doivent fonctionner "
    "pour que la recherche soit disponible."
)


if current_role == "admin":

    with st.sidebar.expander("Monitoring"):

        if st.button("Actualiser le monitoring", use_container_width=True):

            metrics = get_metrics()
            services = check_services()

            st.caption("Statistiques des questions (processus Streamlit)")

            col1, col2 = st.columns(2)
            col1.metric("Questions", metrics["total_questions"])
            col2.metric("Erreurs", metrics["failed_questions"])

            col1, col2 = st.columns(2)
            col1.metric(
                "Latence moyenne",
                f'{metrics["average_latency_seconds"]:.2f} s',
            )
            col2.metric(
                "Taux de réussite",
                f'{metrics["success_rate"]:.1f} %',
            )

            st.caption("État des services")

            for service_name, service in services.items():
                status_label = (
                    "Opérationnel"
                    if service["status"] == "healthy"
                    else "Indisponible"
                )

                st.write(
                    f'{service_name.upper()} : {status_label} '
                    f'({service["latency_seconds"]:.2f} s)'
                )

        else:
            st.caption(
                "Cliquez sur Actualiser pour consulter "
                "les métriques et la santé des services."
            )

if st.sidebar.button(
    "Se déconnecter",
    use_container_width=True,
):

    for key in (
        "authenticated",
        "auth_username",
        "auth_role",
        "history",
        "pending_question",
    ):
        st.session_state.pop(key, None)

    st.rerun()


if "history" not in st.session_state:
    st.session_state.history = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None



# ============================================================
# GESTION DES DOCUMENTS
# ============================================================

if current_role == "admin":

    st.header("Gestion des documents")

    with st.expander("Importer un nouveau document PDF", expanded=False):

        with st.form("document_upload_form", clear_on_submit=True):

            uploaded_file = st.file_uploader(
                "Sélectionner un fichier PDF",
                type=["pdf"],
            )

            revision = st.text_input(
                "Révision du document",
                value="1.0",
                max_chars=30,
            )

            upload_submitted = st.form_submit_button(
                "Importer et indexer",
                use_container_width=True,
            )

        if upload_submitted:

            if uploaded_file is None:
                st.error("Veuillez sélectionner un fichier PDF.")

            elif not revision.strip():
                st.error("La révision est obligatoire.")

            elif not uploaded_file.getvalue().startswith(b"%PDF-"):
                st.error("Le fichier sélectionné n'est pas un PDF valide.")

            else:
                document_id = f"DOC-{uuid4().hex[:12].upper()}"
                original_name = Path(uploaded_file.name).name
                safe_name = "".join(
                    char if char.isalnum() or char in "._-" else "_"
                    for char in original_name
                )

                uploads_dir = ROOT / "data" / "uploads"
                extracted_dir = ROOT / "data" / "extracted" / document_id
                pdf_path = uploads_dir / f"{document_id}_{safe_name}"

                try:
                    uploads_dir.mkdir(parents=True, exist_ok=True)
                    extracted_dir.mkdir(parents=True, exist_ok=True)

                    with pdf_path.open("xb") as pdf_file:
                        pdf_file.write(uploaded_file.getvalue())

                    with st.spinner(
                        "Extraction et indexation du document dans Qdrant..."
                    ):
                        result = ingest(
                            pdf_path=pdf_path,
                            document_id=document_id,
                            revision=revision.strip(),
                            extracted_dir=extracted_dir,
                        )

                    register_document(
                        document_id=document_id,
                        filename=original_name,
                        revision=revision.strip(),
                        pdf_path=pdf_path.relative_to(ROOT).as_posix(),
                        extracted_dir=extracted_dir.relative_to(ROOT).as_posix(),
                        uploaded_by=st.session_state.auth_username,
                    )

                    st.success(
                        f"Document {document_id} importé et indexé avec succès."
                    )
                    st.json(result)
                    st.rerun()

                except Exception:
                    logger.exception("Document upload or ingestion failed.")
                    st.error(
                        "L'import ou l'indexation a échoué. "
                        "Le document n'a pas été ajouté au registre actif. "
                        "Consultez les journaux pour le diagnostic."
                    )

    st.subheader("Documents enregistrés")

    try:
        registered_documents = list_documents(active_only=True)

        if registered_documents:
            st.dataframe(
                [
                    {
                        "Identifiant": doc["document_id"],
                        "Nom": doc["filename"],
                        "Révision": doc["revision"],
                        "Importé par": doc["uploaded_by"],
                        "Date": doc["created_at"],
                    }
                    for doc in registered_documents
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Aucun document supplémentaire enregistré.")

    except Exception:
        logger.exception("Unable to list registered documents.")
        st.error("Impossible de consulter le registre des documents.")

if current_role in {"admin", "technician"}:

    with st.expander("Préparer un brouillon de ticket"):

        with st.form("ticket_form"):
            equipement = st.text_input("Équipement (ex. Disk-B03)", max_chars=100)
            titre = st.text_input("Titre", max_chars=180)
            description = st.text_area("Description du problème", max_chars=4000)
            preuves = st.text_area("Preuves (une par ligne)")
            confirmation = st.checkbox("Je confirme l'enregistrement de ce brouillon")
            envoyer = st.form_submit_button("Enregistrer le brouillon")

        if envoyer:

            if not confirmation:
                st.warning("Cochez la case de confirmation.")

            else:
                resultat = preparer_brouillon(
                    current_role, equipement, titre, description, preuves
                )

                if not resultat["ok"]:
                    st.error(resultat["error"])
                elif resultat.get("existing"):
                    st.info(f"Ce ticket existe déjà : {resultat['ticket_id']}")
                else:
                    st.success(
                        f"Brouillon {resultat['ticket_id']} enregistré, "
                        "en attente de validation."
                    )
afficher_panneaux(current_role)
question = st.chat_input(
    "Posez votre question sur la documentation SAN..."
)


if question:

    original_question = st.session_state.pending_question

    if original_question:
        effective_question = (
            f"{original_question}\n"
            f"Identifiant équipement fourni : {question}"
        )
    else:
        effective_question = question

    with st.spinner("Recherche et génération en cours..."):

        try:
            result = ask(
                effective_question,
                role=st.session_state.get("auth_role", "viewer"),
            )

            st.session_state.history.append({
                "question": question,
                "result": result,
            })

            if (
                result.get("status") == "needs_clarification"
                and result.get("clarification_type") == "equipment_id"
            ):
                st.session_state.pending_question = effective_question

            else:
                st.session_state.pending_question = None

        except Exception:
            logger.error("Question processing failed.")
            st.error(
                "Une erreur technique est survenue. "
                "Veuillez réessayer."
            )


# ============================================================
# HISTORIQUE DE CONVERSATION
# ============================================================

for item in st.session_state.history:

    with st.chat_message("user"):
        st.write(item["question"])

    with st.chat_message("assistant"):

        result = item["result"]

        st.write(
            result.get("answer", "Aucune réponse.")
        )

        st.caption(
            "Statut : "
            + str(result.get("status", "inconnu"))
        )

        citations = result.get("citations", [])

        if citations:
            st.markdown("**Sources :**")

            for citation in citations:
                st.write("- " + citation)

        uncertainties = result.get("uncertainties", [])

        if uncertainties:
            st.warning("\n".join(uncertainties))

        clarification = result.get("clarification_question")

        if clarification:
            st.info(clarification)
