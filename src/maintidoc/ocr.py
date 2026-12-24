"""Lit le texte des images, puis attend une vérification humaine."""
import json

from qdrant_client.models import PointStruct

from .config import EXTRACTED_DIR, ROOT_DIR, TEXT_COLLECTION
from .embeddings import embed_text
from .ingestion import load_json, stable_id
from .qdrant_store import get_client, insert_points

FICHIER_NOTES = "ocr_notes.json"


def lire_notes():
    return load_json(FICHIER_NOTES, EXTRACTED_DIR)


def sauver_notes(notes):
    (EXTRACTED_DIR / FICHIER_NOTES).write_text(
        json.dumps(notes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def lancer_ocr():
    from rapidocr_onnxruntime import RapidOCR

    moteur = RapidOCR()
    notes = {note["element_id"]: note for note in lire_notes()}

    for image in load_json("images.json", EXTRACTED_DIR):
        element_id = image["element_id"] + "_ocr"

        # Ne jamais écraser une note déjà vérifiée.
        if notes.get(element_id, {}).get("human_verified"):
            continue

        resultat, _ = moteur(str(ROOT_DIR / image["image_path"]))
        texte = "\n".join(ligne[1] for ligne in resultat or []).strip()

        if texte:
            notes[element_id] = {
                **image,
                "element_id": element_id,
                "modality": "ocr_text",
                "text": texte,
                "human_verified": False,
            }

    sauver_notes(list(notes.values()))
    return len(notes)


def valider_note(element_id, texte_corrige):
    """Marque la note comme vérifiée et l'ajoute à Qdrant."""
    texte_corrige = texte_corrige.strip()

    if not texte_corrige:
        raise ValueError("Le texte est vide.")

    notes = lire_notes()
    note = next(n for n in notes if n["element_id"] == element_id)
    note.update(text=texte_corrige, human_verified=True)

    point = PointStruct(
        id=stable_id(note["document_id"], element_id),
        vector=embed_text([texte_corrige])[0],
        payload=note,
    )

    client = get_client()

    try:
        insert_points(client, TEXT_COLLECTION, [point])
    finally:
        client.close()

    sauver_notes(notes)


if __name__ == "__main__":
    print("Notes OCR :", lancer_ocr())