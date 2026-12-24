from pathlib import Path

MOTS = {
    "veuillez r?essayer": "veuillez réessayer", "Veuillez r?essayer": "Veuillez réessayer",
    "R?le": "Rôle", "Cr?er": "Créer", "? {new_username.strip()} ? a ?t? cr??": "« {new_username.strip()} » a été créé",
    "n'?tes pas autoris? ? cr?er": "n'êtes pas autorisé à créer", "cr?ation": "création",
    "r?ussite": "réussite", "?tat des": "État des", "Op?rationnel": "Opérationnel",
    "m?triques": "métriques", "sant? des": "santé des", "S?lectionner": "Sélectionner",
    "R?vision": "Révision", "r?vision": "révision", "s?lectionner": "sélectionner",
    "s?lectionn?": "sélectionné",
    "import? et index? avec succ?s": "importé et indexé avec succès",
    "a ?chou?": "a échoué", "n'a pas ?t? ajout? au": "n'a pas été ajouté au",
    "enregistr?s": "enregistrés", "Import? par": "Importé par",
    "suppl?mentaire enregistr?": "supplémentaire enregistré",
    "ant?c?dent": "antécédent", "d?j?": "déjà", "R?ponse d?terministe": "Réponse déterministe",
    "retrouv?": "retrouvé", "d?di?": "dédié", "correspond pas ? la": "correspond pas à la",
}

for nom in ["app/streamlit_app.py", "src/maintidoc/generation.py", "src/maintidoc/ingestion.py"]:
    fichier = Path(nom)
    texte = fichier.read_text(encoding="utf-8-sig")
    for casse, correct in MOTS.items():
        texte = texte.replace(casse, correct)
    fichier.write_text(texte, encoding="utf-8")
    print("Corrigé :", nom)