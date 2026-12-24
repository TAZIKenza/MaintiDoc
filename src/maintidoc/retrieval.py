
from collections import defaultdict
from qdrant_client import models

from .logging_config import get_logger

logger = get_logger("retrieval")

from .embeddings import (
    embed_text,
    embed_visual_query,
)

from .qdrant_store import (
    get_client,
    search_vectors,
)

from .config import (
    TEXT_COLLECTION,
    IMAGE_COLLECTION,
    TOP_K_TEXT,
    TOP_K_IMAGES,
    TOP_K_PAGES,
    DOC_ID,
    DOC_REVISION,
)
def build_document_filter(additional_filter=None, documents=None):
    """
    Construit un filtre documentaire obligatoire.

    Par défaut, limite la recherche au document configuré.
    Si documents est fourni, autorise uniquement les couples
    (document_id, revision) explicitement indiqués.
    """

    if documents is None:
        document_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=DOC_ID),
                ),
                models.FieldCondition(
                    key="revision",
                    match=models.MatchValue(value=DOC_REVISION),
                ),
            ]
        )
    else:
        if not documents:
            raise ValueError(
                "La liste des documents autorisés ne peut pas être vide."
            )

        document_conditions = []

        for document_id, revision in documents:
            if not document_id or not revision:
                raise ValueError(
                    "Chaque document doit avoir un identifiant et une révision."
                )

            document_conditions.append(
                models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                        models.FieldCondition(
                            key="revision",
                            match=models.MatchValue(value=revision),
                        ),
                    ]
                )
            )

        document_filter = models.Filter(
            should=document_conditions
        )

    if additional_filter is None:
        return document_filter

    return models.Filter(
        must=[
            document_filter,
            additional_filter,
        ]
    )
def hybrid_retrieve(
    question,
    visual_query=None,
    top_text=TOP_K_TEXT,
    top_images=TOP_K_IMAGES,
    top_pages=TOP_K_PAGES,
    rrf_k=60,
    text_filter=None,
    documents=None,
    text_weight=3.0,
    image_weight=1.0,
):
    """
    Recherche hybride texte/image avec fusion RRF par document et page.
    """

    if rrf_k <= 0:
        raise ValueError("rrf_k doit Ãªtre strictement positif.")

    if text_weight < 0 or image_weight < 0:
        raise ValueError("Les poids RRF ne peuvent pas Ãªtre nÃ©gatifs.")

    if text_weight == 0 and image_weight == 0:
        raise ValueError("Au moins un poids RRF doit Ãªtre strictement positif.")

    if top_text < 0 or top_images < 0 or top_pages < 0:
        raise ValueError("Les limites de recherche ne peuvent pas Ãªtre nÃ©gatives.")

    query_filter = build_document_filter(
    additional_filter=text_filter,
    documents=documents,
    )

    client = get_client()

    text_hits = []
    image_hits = []

    try:
        # Recherche textuelle
        try:
            text_vector = embed_text([question])[0]

            results = search_vectors(
                client,
                TEXT_COLLECTION,
                text_vector,
                top_text,
                query_filter=query_filter,
            )

            for rank, result in enumerate(results, start=1):
                text_hits.append({
                    **(result.payload or {}),
                    "score": float(result.score),
                    "rank": rank,
                    "kind": "text",
                })

        except Exception as error:
            logger.warning("Text retrieval failed.")

        # Recherche visuelle
        try:
            query = visual_query if visual_query else question
            image_vector = embed_visual_query(query)

            results = search_vectors(
                client,
                IMAGE_COLLECTION,
                image_vector,
                top_images,
                query_filter=query_filter,
            )

            for rank, result in enumerate(results, start=1):
                image_hits.append({
                    **(result.payload or {}),
                    "score": float(result.score),
                    "rank": rank,
                    "kind": "image",
                })

        except Exception as error:
            logger.warning("Visual retrieval failed.")

    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    # Fusion RRF ponderee par document et page
    page_scores = defaultdict(float)
    page_hits = defaultdict(list)

    branches = (
        (text_hits, text_weight),
        (image_hits, image_weight),
    )

    for branch, weight in branches:
        branch_page_ranks = {}

        for hit in branch:
            page = hit.get("page")
            if page is None:
                continue

            document_id = hit.get("document_id", "unknown")
            page_key = (document_id, page)

            rank = hit.get("rank", float("inf"))

            branch_page_ranks[page_key] = min(
                rank,
                branch_page_ranks.get(page_key, rank),
            )

        for page_key, rank in branch_page_ranks.items():
            page_scores[page_key] += weight / (rrf_k + rank)

    ranked_pages = sorted(
        page_scores,
        key=lambda page_key: (
            -page_scores[page_key],
            str(page_key[0]),
            str(page_key[1]),
        ),
    )[:top_pages]

    return {
        "question": question,
        "text_hits": text_hits,
        "image_hits": image_hits,
        "ranked_pages": ranked_pages,
        "page_scores": dict(page_scores),
        "page_hits": dict(page_hits),
    }


def select_candidates_by_rrf(candidates, ranked_pages, page_scores=None):
    """
    SÃ©lectionne les candidats textuels appartenant aux meilleures pages RRF.

    Si aucune page classÃ©e ne correspond aux candidats, conserve tous
    les candidats pour Ã©viter de perdre des preuves utiles.
    """
    if not candidates:
        return []

    if not ranked_pages:
        return list(candidates)

    page_scores = page_scores or {}

    page_order = {
        page_key: rank
        for rank, page_key in enumerate(ranked_pages)
    }

    matching_candidates = []

    for original_index, item in enumerate(candidates):
        page_key = (
            item.get("document_id", "unknown"),
            item.get("page"),
        )

        if page_key not in page_order:
            continue

        matching_candidates.append((
            page_order[page_key],
            -page_scores.get(page_key, 0.0),
            item.get("rank", float("inf")),
            original_index,
            item,
        ))

    if not matching_candidates:
        return list(candidates)

    matching_candidates.sort(key=lambda entry: entry[:4])

    return [
        entry[4]
        for entry in matching_candidates
    ]
