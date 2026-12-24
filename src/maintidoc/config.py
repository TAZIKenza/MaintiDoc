import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Racine du projet.
ROOT_DIR = Path(__file__).resolve().parents[2]

# Dossiers.
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTRACTED_DIR = DATA_DIR / "extracted"

# PDF : tu pourras le déposer plus tard dans data/raw.
PDF_PATH = Path(
    os.getenv(
        "MAINTIDOC_PDF",
        str(RAW_DIR / "Manuel_Maintenance_SAN.pdf")
    )
)

# Qdrant.
QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

TEXT_COLLECTION = os.getenv(
    "TEXT_COLLECTION",
    "maintidoc_text"
)

IMAGE_COLLECTION = os.getenv(
    "IMAGE_COLLECTION",
    "maintidoc_images"
)

# Modèles.
TEXT_EMBED_MODEL = os.getenv(
    "TEXT_EMBED_MODEL",
    "BAAI/bge-m3"
)

CLIP_MODEL = os.getenv(
    "CLIP_MODEL",
    "sentence-transformers/clip-ViT-B-32"
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3"
)

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3-vl:2b-instruct"
)

# Identité documentaire.
DOC_ID = os.getenv(
    "DOC_ID",
    "SAN-MAN-001"
)

DOC_REVISION = os.getenv(
    "DOC_REVISION",
    "1.1"
)

# Traitement.
BATCH_SIZE = int(
    os.getenv("BATCH_SIZE", "16")
)

TOP_K_TEXT = int(
    os.getenv("TOP_K_TEXT", "6")
)

TOP_K_IMAGES = int(
    os.getenv("TOP_K_IMAGES", "5")
)

TOP_K_PAGES = int(
    os.getenv("TOP_K_PAGES", "5")
)

# Création des dossiers nécessaires.
for folder in (
    RAW_DIR,
    PROCESSED_DIR,
    EXTRACTED_DIR
):
    folder.mkdir(
        parents=True,
        exist_ok=True
    )
