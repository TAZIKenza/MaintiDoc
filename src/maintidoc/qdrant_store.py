
from qdrant_client import QdrantClient, models

from .config import (
    QDRANT_URL,
    TEXT_COLLECTION,
    IMAGE_COLLECTION
)


def get_client():
    """
    Create the Qdrant client.
    """
    return QdrantClient(
        url=QDRANT_URL,
        timeout=60
    )


def ensure_collection(
    client,
    collection_name,
    vector_size
):
    """
    Create collection if it does not exist.
    """
    if client.collection_exists(collection_name):
        information = client.get_collection(collection_name)
        vectors = information.config.params.vectors

        if isinstance(vectors, dict):
            vectors = next(iter(vectors.values()))

        if vectors.size != vector_size:
            raise ValueError(
                f"Dimension incompatible pour "
                f"{collection_name} : "
                f"{vectors.size} != {vector_size}"
            )

        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )


def insert_points(
    client,
    collection_name,
    points
):
    """
    Insert or update points.
    """
    if not points:
        return

    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True
    )


def sync_document_points(
    client,
    collection_name,
    document_id,
    points,
    batch_size=64
):
    """
    Synchronize one document without affecting other documents.

    New points are upserted before obsolete points are deleted.
    Empty input is rejected to prevent accidental document deletion.
    """

    if not points:
        raise ValueError(
            "Synchronisation annulée : aucun nouveau point fourni."
        )

    if batch_size <= 0:
        raise ValueError("batch_size doit être positif.")

    new_ids = set()

    for point in points:
        payload = point.payload or {}

        if payload.get("document_id") != document_id:
            raise ValueError(
                "Un point ne correspond pas au document demandé."
            )

        new_ids.add(point.id)

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id)
            )
        ]
    )

    existing_ids = set()
    offset = None

    # 1. Retrieve existing IDs belonging to this document.
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=document_filter,
            limit=batch_size,
            offset=offset,
            with_payload=False,
            with_vectors=False
        )

        existing_ids.update(
            record.id for record in records
        )

        if next_offset is None:
            break

        offset = next_offset

    # 2. Insert/update all new points.
    for start in range(0, len(points), batch_size):
        insert_points(
            client,
            collection_name,
            points[start:start + batch_size]
        )

    # 3. Delete obsolete IDs only after successful upserts.
    obsolete_ids = existing_ids - new_ids
    obsolete_list = list(obsolete_ids)

    for start in range(0, len(obsolete_list), batch_size):
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(
                points=obsolete_list[start:start + batch_size]
        ),
        wait=True
    )

    return {
        "upserted": len(new_ids),
        "deleted": len(obsolete_ids)
    }


def delete_document_points(
    client,
    collection_name,
    document_id,
    batch_size=64
):
    """
    Delete all points belonging to one document only.
    Other documents remain untouched.
    """

    if not document_id:
        raise ValueError("document_id est obligatoire.")

    if batch_size <= 0:
        raise ValueError("batch_size doit être positif.")

    if not client.collection_exists(collection_name):
        return {"deleted": 0}

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id)
            )
        ]
    )

    existing_ids = []
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=document_filter,
            limit=batch_size,
            offset=offset,
            with_payload=False,
            with_vectors=False
        )

        existing_ids.extend(
            record.id for record in records
        )

        if next_offset is None:
            break

        offset = next_offset

    for start in range(0, len(existing_ids), batch_size):
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(
                points=existing_ids[start:start + batch_size]
            ),
            wait=True
        )

    return {"deleted": len(existing_ids)}


def search_vectors(
    client,
    collection_name,
    vector,
    limit=10,
    query_filter=None,
):
    """
    Search nearest vectors with an optional Qdrant filter.
    """
    result = client.query_points(
        collection_name=collection_name,
        query=vector,
        limit=limit,
        query_filter=query_filter,
        with_payload=True
    )

    return result.points


def collection_info(
    client,
    collection_name
):
    """
    Return collection information.
    """
    if not client.collection_exists(collection_name):
        return None

    return client.get_collection(collection_name)
