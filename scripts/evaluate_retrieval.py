import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import math

from qdrant_client import models

from maintidoc.retrieval import hybrid_retrieve


# Pages pertinentes définies à partir du contenu du manuel SAN.
BENCHMARK = [
    {
        "id": "Q01",
        "question": "Pourquoi l'infrastructure SAN utilise-t-elle deux fabrics FC indépendantes ?",
        "relevant_pages": [2, 3],
    },
    {
        "id": "Q02",
        "question": "À quel niveau du réseau intervient le zoning Fibre Channel ?",
        "relevant_pages": [3],
    },
    {
        "id": "Q03",
        "question": "Quel est le rôle du mécanisme MPIO dans cette infrastructure ?",
        "relevant_pages": [3],
    },
    {
        "id": "Q04",
        "question": "Que rapporte l'historique concernant le disque B03 ?",
        "relevant_pages": [4, 7],
    },
    {
        "id": "Q05",
        "question": "Que signifie une alerte AL-01 sur l'installation SAN ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q06",
        "question": "Peut-on établir un diagnostic certain à partir de la seule couleur d'un voyant ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q07",
        "question": "Quelles vérifications faut-il effectuer avant de créer un ticket de maintenance ?",
        "relevant_pages": [6],
    },
    {
        "id": "Q08",
        "question": "Qui doit autoriser la création d'un ticket de maintenance ?",
        "relevant_pages": [6],
    },
    {
        "id": "Q09",
        "question": "Quelle démarche non intrusive suivre lorsqu'un chemin Fibre Channel est perdu ?",
        "relevant_pages": [3],
    },
    {
        "id": "Q10",
        "question": "MaintiDoc est-il autorisé à déclencher un basculement ou une reconfiguration SAN ?",
        "relevant_pages": [6],
    },
    {
        "id": "Q11",
        "question": "Quelle alerte indique une capacité disponible insuffisante ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q12",
        "question": "Quels champs sont renseignés dans l'exemple de ticket associé à l'alerte AL-01 sur la fabric A ?",
        "relevant_pages": [7],
    },

    {
        "id": "Q13",
        "question": "Quels elements faut-il verifier avant toute action qui modifie l'environnement SAN ?",
        "relevant_pages": [2],
    },
    {
        "id": "Q14",
        "question": "Le manuel precise-t-il un niveau RAID pour le groupe de disques ?",
        "relevant_pages": [2, 4],
    },
    {
        "id": "Q15",
        "question": "Quelles verifications sont prevues lorsqu'un disque est en pre-alerte ?",
        "relevant_pages": [4],
    },
    {
        "id": "Q16",
        "question": "Pourquoi une LED de disque ne suffit-elle pas a evaluer le risque ?",
        "relevant_pages": [4],
    },
    {
        "id": "Q17",
        "question": "Quelle difference existe entre les alarmes AL-01 et AL-02 ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q18",
        "question": "Quelle conduite tenir lorsque l'alarme AL-03 est signalee ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q19",
        "question": "Quelles informations faut-il demander face a une simple photo d'un voyant orange ?",
        "relevant_pages": [5],
    },
    {
        "id": "Q20",
        "question": "Dans quelles situations le diagnostic automatise doit-il etre arrete et transmis a un technicien habilite ?",
        "relevant_pages": [6],
    },
    {
        "id": "Q21",
        "question": "Quelles operations MaintiDoc peut-il effectuer avant l'approbation humaine ?",
        "relevant_pages": [6],
    },
    {
        "id": "Q22",
        "question": "Que rapporte l'incident INC-125 concernant le volume VOL-DB ?",
        "relevant_pages": [7],
    },
    {
        "id": "Q23",
        "question": "Quelle observation est associee a l'incident INC-130 ?",
        "relevant_pages": [7],
    },
    {
        "id": "Q24",
        "question": "Quelles preuves sont indiquees dans l'exemple de ticket AL-01 sur fabric A ?",
        "relevant_pages": [7],
    },
]


# Exclusion des éléments contenant les questions de référence.
# Aucune donnée n'est supprimée de Qdrant.
EXCLUDED_ELEMENT_IDS = [
    "page_0007_table_02",
    *[
        f"page_0007_table_02_row_{number:03d}"
        for number in range(2, 14)
    ],
]

evaluation_filter = models.Filter(
    must_not=[
        models.FieldCondition(
            key="element_id",
            match=models.MatchAny(any=EXCLUDED_ELEMENT_IDS),
        )
    ]
)


def calculate_metrics(retrieved_pages, relevant_pages):
    relevant = set(relevant_pages)
    retrieved = retrieved_pages[:10]

    metrics = {}

    for k in (1, 3, 5):
        top_k = retrieved[:k]
        relevant_found = sum(
            1 for page in top_k if page in relevant
        )

        metrics[f"precision@{k}"] = relevant_found / k
        metrics[f"recall@{k}"] = (
            relevant_found / len(relevant)
            if relevant else 0.0
        )

    for k in (5, 10):
        reciprocal_rank = 0.0

        for rank, page in enumerate(retrieved[:k], start=1):
            if page in relevant:
                reciprocal_rank = 1.0 / rank
                break

        metrics[f"mrr@{k}"] = reciprocal_rank

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, page in enumerate(retrieved[:5], start=1)
        if page in relevant
    )

    ideal_count = min(len(relevant), 5)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    metrics["ndcg@5"] = dcg / idcg if idcg else 0.0

    return metrics


def main():
    results = []

    print("\n========== BENCHMARK RETRIEVAL ==========\n")
    print(f"Nombre de questions : {len(BENCHMARK)}")
    print(f"Éléments exclus : {len(EXCLUDED_ELEMENT_IDS)}")
    print("Recherche : hybride texte + image, fusion RRF\n")

    for item in BENCHMARK:
        print(f"Évaluation {item['id']} : {item['question']}")

        retrieval_result = hybrid_retrieve(
            question=item["question"],
            top_text=10,
            top_images=5,
            top_pages=10,
            rrf_k=60,
            text_filter=evaluation_filter,
        )

        retrieved_pages = [
            (document_id, int(page))
            for document_id, page
            in retrieval_result["ranked_pages"]
        ]

        relevant_pages = [
            ("SAN-MAN-001", page)
            for page in item["relevant_pages"]
        ]

        metrics = calculate_metrics(
            retrieved_pages,
            relevant_pages,
        )

        result = {
            "id": item["id"],
            "question": item["question"],
            "relevant_pages": relevant_pages,
            "retrieved_pages": retrieved_pages,
            "metrics": metrics,
        }

        results.append(result)

        print(f"  Pages attendues : {relevant_pages}")
        print(f"  Pages retrouvées : {retrieved_pages}")
        print(
            f"  Recall@5 : {metrics['recall@5']:.3f}"
            f" | MRR@10 : {metrics['mrr@10']:.3f}"
            f" | nDCG@5 : {metrics['ndcg@5']:.3f}\n"
        )

    metric_names = [
        "precision@1",
        "precision@3",
        "precision@5",
        "recall@1",
        "recall@3",
        "recall@5",
        "mrr@5",
        "mrr@10",
        "ndcg@5",
    ]

    summary = {
        metric: mean(
            result["metrics"][metric]
            for result in results
        )
        for metric in metric_names
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "document_id": "SAN-MAN-001",
        "revision": "1.1",
        "method": "hybrid_retrieval_rrf",
        "parameters": {
            "top_text": 10,
            "top_images": 5,
            "top_pages": 10,
            "rrf_k": 60,
        },
        "excluded_element_ids": EXCLUDED_ELEMENT_IDS,
        "number_of_questions": len(BENCHMARK),
        "summary_macro_average": summary,
        "results": results,
    }

    output_path = Path("reports/retrieval_evaluation.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== RESULTATS MOYENS ==========")

    for metric, value in summary.items():
        print(f"{metric:15s}: {value:.4f}")

    print(f"\nRapport enregistré : {output_path}")


if __name__ == "__main__":
    main()
