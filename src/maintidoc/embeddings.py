from functools import lru_cache

from .config import TEXT_EMBED_MODEL, CLIP_MODEL


@lru_cache(maxsize=1)
def get_text_model():
    """
    Load BGE-M3 once.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        TEXT_EMBED_MODEL
    )


@lru_cache(maxsize=1)
def get_clip_model():
    """
    Load CLIP once.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        CLIP_MODEL
    )


def embed_text(texts):
    """
    Encode text with BGE-M3.
    """

    if not texts:
        return []

    model = get_text_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False
    )

    return vectors.tolist()


def embed_images(images):
    """
    Encode images with CLIP.
    """

    if not images:
        return []

    model = get_clip_model()

    vectors = model.encode(
        images,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False
    )

    return vectors.tolist()


def embed_visual_query(query):
    """
    Encode a text query in CLIP space.
    """

    model = get_clip_model()

    vector = model.encode(
        [query],
        normalize_embeddings=True
    )

    return vector[0].tolist()
