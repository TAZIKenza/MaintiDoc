# MaintiDoc

## Assistant documentaire multimodal de maintenance SAN

MaintiDoc est un prototype d'assistant documentaire intelligent destiné à la recherche et à l'assistance dans la documentation technique de maintenance SAN.

Le système combine extraction documentaire, recherche vectorielle, recherche multimodale, reranking, génération locale et orchestration agentique.

## 1. Architecture

MaintiDoc utilise :

- PyMuPDF : extraction PDF.
- BGE-M3 : embeddings textuels.
- CLIP : embeddings visuels et recherche image-texte.
- Qdrant : base vectorielle.
- CrossEncoder : reranking.
- Ollama : exécution locale du modèle.
- qwen3-vl:2b-instruct : génération et compréhension visuelle.
- LangGraph : orchestration du workflow.
- MCP : exposition des outils.
- Streamlit : interface.

## 2. Prérequis

- Windows 10 ou 11.
- Visual Studio Code.
- Python 3.11.
- uv.
- Docker Desktop.
- Ollama.

## 3. Installer uv

Documentation officielle :

https://docs.astral.sh/uv/

## 4. Installation du projet

Dans PowerShell :

```powershell
cd MaintiDoc
uv sync
```

## 5. Configuration

```powershell
Copy-Item .env.example .env
```

## 6. Démarrer Qdrant

```powershell
docker compose up -d
```

Vérification :

```powershell
docker ps
```

Qdrant :

http://localhost:6333

## 7. Installer Ollama

https://ollama.com/download

Télécharger le modèle :

```powershell
ollama pull qwen3-vl:2b-instruct
```

Vérifier :

```powershell
ollama list
```

## 8. Ajouter le manuel PDF

Déposer le manuel dans :

```text
data/raw/Manuel_Maintenance_SAN.pdf
```

Le fichier doit porter ce nom, ou la variable MAINTIDOC_PDF doit être ajustée.

## 9. Ingestion

```powershell
uv run python -m maintidoc.ingestion
```

Cette commande extrait le texte, les tableaux et les images, calcule les embeddings et indexe les données dans Qdrant.

## 10. Lancer Streamlit

```powershell
uv run streamlit run app/streamlit_app.py
```

## 11. Lancer MCP

```powershell
uv run python -m mcp_server.server
```

Le serveur MCP utilise STDIO. Il doit être lancé depuis un client MCP compatible.

## 12. Tests

```powershell
uv run pytest tests -v
```

## 13. Vérification syntaxique

```powershell
uv run python -m compileall src mcp_server app tests
```

## 14. Limites

MaintiDoc est un prototype.

- L'OCR avancé n'est pas intégré.
- Les citations nécessitent une évaluation.
- La recherche doit être évaluée sur des questions de référence.
- Le workflow LangGraph n'est pas encore connecté aux outils MCP.
- Le serveur MCP utilise des données fictives.
- Aucun SAN réel n'est piloté.
- Les opérations sensibles doivent être vérifiées par un humain.

## 15. Démonstration

1. Démarrer Docker et Qdrant.
2. Démarrer Ollama.
3. Ajouter le manuel PDF.
4. Lancer l'ingestion.
5. Démarrer Streamlit.
6. Poser une question technique.
7. Vérifier les sources.
8. Présenter le workflow de recherche et de génération.
9. Démontrer le serveur MCP séparément.
