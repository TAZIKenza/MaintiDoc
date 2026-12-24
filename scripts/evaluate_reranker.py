import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from maintidoc.config import RERANKER_MODEL

from evaluate_retrieval import (
    BENCHMARK,
    evaluation_filter,
)
from maintidoc.retrieval import (
    hybrid_retrieve,
    select_candidates_by_rrf,
)
from maintidoc.reranking import rerank, fuse_rankings


TOP_TEXT = 10
TOP_IMAGES = 5
TOP_PAGES = 10
RRF_K = 60
TOP_CANDIDATES = 5

METRICS = [
    "precision@1",
    "precision@3",
    "precision@5",
    "recall@1",
    "recall@3",
    "recall@5",
    "mrr@5",
    "ndcg@5",
]


def passage_metrics(candidates, relevant_pages):
    relevant = set(relevant_pages)

    # Une page ne compte qu'une seule fois :
    # on conserve le premier passage rencontr? pour chaque page.
    retrieved = []
    seen_pages = set()

    for item in candidates:
        if item.get("page") is None:
            continue

        page = (
            item.get("document_id", "unknown"),
            int(item["page"]),
        )

        if page not in seen_pages:
            seen_pages.add(page)
            retrieved.append(page)

    retrieved = retrieved[:TOP_CANDIDATES]
    metrics = {}

    for k in (1, 3, 5):
        top_k = retrieved[:k]
        found = sum(page in relevant for page in top_k)

        metrics[f"precision@{k}"] = found / k
        metrics[f"recall@{k}"] = (
            found / len(relevant) if relevant else 0.0
        )

    reciprocal_rank = 0.0

    for rank, page in enumerate(retrieved, start=1):
        if page in relevant:
            reciprocal_rank = 1.0 / rank
            break

    metrics["mrr@5"] = reciprocal_rank

    import math

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, page in enumerate(retrieved, start=1)
        if page in relevant
    )

    ideal_count = min(len(relevant), TOP_CANDIDATES)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    metrics["ndcg@5"] = dcg / idcg if idcg else 0.0

    return metrics


def summarize(results):
    return {
        metric: mean(
            item["metrics"][metric]
            for item in results
        )
        for metric in METRICS
    }

def passage_details(candidates, ranked_pages, page_scores=None):
    page_scores = page_scores or {}

    page_order = {
        page_key: rank
        for rank, page_key in enumerate(ranked_pages, start=1)
    }

    details = []

    for rrf_rank, candidate in enumerate(candidates, start=1):
        page_key = (
            candidate.get("document_id", "unknown"),
            candidate.get("page"),
        )

        details.append({
            "element_id": candidate.get("element_id"),
            "document_id": candidate.get("document_id"),
            "page": candidate.get("page"),
            "modality": candidate.get("modality"),
            "text_rank": candidate.get("rank"),
            "rrf_page_rank": page_order.get(page_key),
            "rrf_page_score": page_scores.get(page_key),
            "rrf_passage_rank": rrf_rank,
            "retrieval_score": candidate.get("score"),
        })

    return details


def main():
    baseline_results = []
    reranked_results = []
    fusion_results = []

    print("\n========== COMPARAISON RRF / CROSS-ENCODER ==========")
    print(f"Questions : {len(BENCHMARK)}")
    print(f"Candidats textuels : {TOP_TEXT}")
    print(f"Top final : {TOP_CANDIDATES}")
    print(f"Modèle : BAAI/bge-reranker-v2-m3")
    print("Aucune modification des données Qdrant.\n")

    for item in BENCHMARK:
        print(f"Évaluation {item['id']} : {item['question']}")

        retrieval = hybrid_retrieve(
            question=item["question"],
            top_text=TOP_TEXT,
            top_images=TOP_IMAGES,
            top_pages=TOP_PAGES,
            rrf_k=RRF_K,
            text_filter=evaluation_filter,
        )

        candidates = [
            candidate
            for candidate in retrieval.get("text_hits", [])
            if candidate.get("text", "").strip()
        ]

        candidates = select_candidates_by_rrf(
            candidates,
            retrieval.get("ranked_pages", []),
            retrieval.get("page_scores", {}),
        )

        baseline = candidates[:TOP_CANDIDATES]

        rrf_details_by_id = {
            detail["element_id"]: detail
            for detail in passage_details(
                candidates,
                retrieval.get("ranked_pages", []),
                retrieval.get("page_scores", {}),
            )
        }

        relevant_pages = {
            ("SAN-MAN-001", page)
            for page in item["relevant_pages"]
        }

        baseline_metrics = passage_metrics(
            baseline,
            relevant_pages,
        )

        try:
            reranked_all = rerank(
                item["question"],
                candidates,
                top_k=len(candidates),
            )

            reranked = reranked_all[:TOP_CANDIDATES]

            reranked_metrics = passage_metrics(
                reranked,
                relevant_pages,
            )

            fused_all = fuse_rankings(
                candidates,
                reranked_all,
                rrf_k=RRF_K,
            )

            fused = fused_all[:TOP_CANDIDATES]

            fusion_metrics = passage_metrics(
                fused,
                relevant_pages,
            )

            status = "success"

        except Exception as error:
            print(f"  ERREUR CrossEncoder / fusion : {error}")
            reranked_all = []
            reranked = []
            reranked_metrics = None
            fused_all = []
            fused = []
            fusion_metrics = None
            status = "error"


        baseline_results.append({
            "id": item["id"],
            "question": item["question"],
            "metrics": baseline_metrics,
            "passages": passage_details(
                baseline,
                retrieval.get("ranked_pages", []),
                retrieval.get("page_scores", {}),
            ),
        })


        reranked_results.append({
            "id": item["id"],
            "question": item["question"],
            "status": status,
            "metrics": reranked_metrics,
            "passages": [
                {
                    **rrf_details_by_id.get(
                        candidate.get("element_id"),
                        {},
                    ),
                    "rerank_score": candidate.get("rerank_score"),
                    "evidence_priority": candidate.get(
                        "evidence_priority"
                    ),
                    "reranked_rank": rank,
                }
                for rank, candidate in enumerate(reranked, start=1)
            ],
        })

        fusion_results.append({
            "id": item["id"],
            "question": item["question"],
            "status": status,
            "metrics": fusion_metrics,
            "passages": [
                {
                    **rrf_details_by_id.get(
                        candidate.get("element_id"),
                        {},
                    ),
                    "rrf_original_rank": candidate.get(
                        "rrf_original_rank"
                    ),
                    "crossencoder_rank": candidate.get(
                        "crossencoder_rank"
                    ),
                    "fusion_score": candidate.get("fusion_score"),
                    "fused_rank": rank,
                }
                for rank, candidate in enumerate(fused, start=1)
            ],
        })

        print(
            f"  RRF MRR@5 : {baseline_metrics['mrr@5']:.3f}"
            f" | nDCG@5 : {baseline_metrics['ndcg@5']:.3f}"
        )

        if reranked_metrics is not None:
            print(
                f"  CrossEncoder MRR@5 : "
                f"{reranked_metrics['mrr@5']:.3f}"
                f" | nDCG@5 : {reranked_metrics['ndcg@5']:.3f}\n"
            )

    successful = [
        item
        for item in reranked_results
        if item["status"] == "success"
    ]

    successful_fusion = [
        item
        for item in fusion_results
        if item["status"] == "success"
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "document_id": "SAN-MAN-001",
        "revision": "1.1",
        "method": "passage_reranking_comparison",
        "parameters": {
            "top_text": TOP_TEXT,
            "top_images": TOP_IMAGES,
            "top_pages": TOP_PAGES,
            "rrf_k": RRF_K,
            "top_candidates": TOP_CANDIDATES,
            "reranker_model": RERANKER_MODEL,
        },
        "relevance_definition": (
            "Proxy: a passage is considered relevant when its page "
            "belongs to the benchmark relevant_pages."
        ),
        "number_of_questions": len(BENCHMARK),
        "successful_reranking_questions": len(successful),
        "baseline_rrf": {
            "summary_macro_average": summarize(baseline_results),
            "results": baseline_results,
        },
        "crossencoder": {
            "summary_macro_average": (
                summarize(successful) if successful else None
            ),
            "results": reranked_results,
        },
        "rrf_crossencoder_fusion": {
            "fusion_k": RRF_K,
            "summary_macro_average": (
                summarize(successful_fusion)
                if successful_fusion else None
            ),
            "results": fusion_results,
        },
    }

    output_path = Path("reports/reranker_finetuned_comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== RESULTATS MOYENS ==========")
    print("RRF seul :")

    for metric, value in summarize(baseline_results).items():
        print(f"  {metric:15s}: {value:.4f}")

    if successful:
        print("\nCrossEncoder seul :")
        for metric, value in summarize(successful).items():
            print(f"  {metric:15s}: {value:.4f}")

    if successful_fusion:
        print("\nFusion RRF + CrossEncoder :")
        for metric, value in summarize(successful_fusion).items():
            print(f"  {metric:15s}: {value:.4f}")

    print(
        f"\nQuestions CrossEncoder reussies : "
        f"{len(successful)}/{len(BENCHMARK)}"
    )
    print(
        f"Questions fusionnees reussies : "
        f"{len(successful_fusion)}/{len(BENCHMARK)}"
    )
    print(f"Rapport enregistre : {output_path}")


if __name__ == "__main__":
    main()
