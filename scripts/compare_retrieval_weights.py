import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from evaluate_retrieval import (
    BENCHMARK,
    evaluation_filter,
    calculate_metrics,
)
from maintidoc.retrieval import hybrid_retrieve


WEIGHTS = {
    "baseline_1_1": (1.0, 1.0),
    "text_1_5_image_1": (1.5, 1.0),
    "text_2_image_1": (2.0, 1.0),
    "text_3_image_1": (3.0, 1.0),
}

RRF_K = 60


def get_page_ranks(hits):
    ranks = {}

    for hit in hits:
        document_id = hit.get("document_id", "unknown")
        page = hit.get("page")
        rank = hit.get("rank")

        if page is None or rank is None:
            continue

        key = (document_id, int(page))
        ranks[key] = min(ranks.get(key, rank), rank)

    return ranks


def weighted_fusion(text_hits, image_hits, text_weight, image_weight):
    text_ranks = get_page_ranks(text_hits)
    image_ranks = get_page_ranks(image_hits)

    all_pages = set(text_ranks) | set(image_ranks)
    scores = {}

    for page_key in all_pages:
        text_rank = text_ranks.get(page_key)
        image_rank = image_ranks.get(page_key)

        text_score = (
            text_weight / (RRF_K + text_rank)
            if text_rank is not None else 0.0
        )

        image_score = (
            image_weight / (RRF_K + image_rank)
            if image_rank is not None else 0.0
        )

        scores[page_key] = text_score + image_score

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            item[0][0],
            item[0][1],
        ),
    )

    return [page_key for page_key, score in ranked]


def main():
    results = {
        name: []
        for name in WEIGHTS
    }

    print("\n========== COMPARAISON DES PONDERATIONS RRF ==========")
    print(f"Questions : {len(BENCHMARK)}")
    print("Parametres : top_text=10, top_images=5, top_pages=5, RRF_K=60")
    print("Aucune modification des donnees Qdrant.\n")

    for item in BENCHMARK:
        print(f"Evaluation {item['id']} : {item['question']}")

        retrieval_result = hybrid_retrieve(
            question=item["question"],
            top_text=10,
            top_images=5,
            top_pages=5,
            rrf_k=RRF_K,
            text_filter=evaluation_filter,
        )

        relevant_pages = [
            ("SAN-MAN-001", page)
            for page in item["relevant_pages"]
        ]

        for name, (text_weight, image_weight) in WEIGHTS.items():
            ranked_pages = weighted_fusion(
                retrieval_result["text_hits"],
                retrieval_result["image_hits"],
                text_weight,
                image_weight,
            )

            metrics = calculate_metrics(
                ranked_pages,
                relevant_pages,
            )

            results[name].append({
                "id": item["id"],
                "retrieved_pages": ranked_pages[:5],
                "metrics": metrics,
            })

            if item["id"] == "Q12":
                print(
                    f"  {name}: "
                    f"pages={ranked_pages[:5]} | "
                    f"MRR@5={metrics['mrr@5']:.3f}"
                )

        print()

    metric_names = [
        "precision@1",
        "precision@3",
        "precision@5",
        "recall@1",
        "recall@3",
        "recall@5",
        "mrr@5",
    ]

    summaries = {}

    print("\n========== RESULTATS COMPARATIFS ==========")

    for name, question_results in results.items():
        summary = {
            metric: mean(
                result["metrics"][metric]
                for result in question_results
            )
            for metric in metric_names
        }

        summaries[name] = summary

        print(f"\n--- {name} ---")
        for metric, value in summary.items():
            print(f"{metric:15s}: {value:.4f}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "document_id": "SAN-MAN-001",
        "revision": "1.1",
        "number_of_questions": len(BENCHMARK),
        "parameters": {
            "top_text": 10,
            "top_images": 5,
            "top_pages": 5,
            "rrf_k": RRF_K,
        },
        "weights": {
            name: {
                "text": weights[0],
                "image": weights[1],
            }
            for name, weights in WEIGHTS.items()
        },
        "summary_macro_average": summaries,
        "results": results,
    }

    output_path = Path("reports/retrieval_weight_comparison.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nRapport enregistre : {output_path}")


if __name__ == "__main__":
    main()
