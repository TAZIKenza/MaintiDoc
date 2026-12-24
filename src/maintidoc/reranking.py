
from functools import lru_cache
import math

from .config import RERANKER_MODEL


EVIDENCE_PRIORITY = {
    "text": 0,
    "table": 0,
    "table_row": 0,
    "ocr_text": 1,
    "visual_description": 2,
}


def get_evidence_priority(item):
    modality = str(
        item.get("modality", "unknown")
    ).strip().lower()

    return EVIDENCE_PRIORITY.get(modality, 3)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        RERANKER_MODEL,
        device="cpu",
        max_length=512,
    )


def rerank(question, candidates, top_k=5):

    if top_k <= 0:
        raise ValueError("top_k doit être strictement positif.")

    if not candidates:
        return []

    valid_candidates = [
        item
        for item in candidates
        if isinstance(item.get("text"), str)
        and item["text"].strip()
    ]

    if not valid_candidates:
        return []

    model = get_reranker()

    pairs = [
        (
            question,
            item["text"][:700],
        )
        for item in valid_candidates
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False,
    )

    if len(scores) != len(valid_candidates):
        raise ValueError(
            "Le nombre de scores du reranker "
            "ne correspond pas au nombre de candidats."
        )

    results = []

    for item, score in zip(valid_candidates, scores):

        score = float(score)

        if not math.isfinite(score):
            raise ValueError(
                "Le reranker a retourné un score non fini."
            )

        results.append({
            **item,
            "rerank_score": score,
            "evidence_priority": get_evidence_priority(item),
        })

    results.sort(
        key=lambda item: (
            item["evidence_priority"],
            -item["rerank_score"],
        )
    )

    return results[:top_k]


def fuse_rankings(rrf_candidates, crossencoder_candidates, rrf_k=60):
    """Combine les rangs RRF et CrossEncoder sans utiliser leurs scores bruts."""

    rrf_ranks = {
        item.get("element_id"): rank
        for rank, item in enumerate(rrf_candidates, start=1)
    }

    crossencoder_ranks = {
        item.get("element_id"): rank
        for rank, item in enumerate(crossencoder_candidates, start=1)
    }

    fused = []

    for candidate in rrf_candidates:
        element_id = candidate.get("element_id")

        if element_id not in crossencoder_ranks:
            continue

        rrf_rank = rrf_ranks[element_id]
        crossencoder_rank = crossencoder_ranks[element_id]

        fusion_score = (
            1.0 / (rrf_k + rrf_rank)
            + 1.0 / (rrf_k + crossencoder_rank)
        )

        result = dict(candidate)
        result["rrf_original_rank"] = rrf_rank
        result["crossencoder_rank"] = crossencoder_rank
        result["fusion_score"] = fusion_score

        fused.append(result)

    fused.sort(
        key=lambda item: item["fusion_score"],
        reverse=True,
    )

    return fused
