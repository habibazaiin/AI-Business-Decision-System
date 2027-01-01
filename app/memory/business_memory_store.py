
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.memory.memory_schemas import (
    BusinessMemory,
    MemorySearchResult,
)


class BusinessMemoryStore:

    def __init__(
        self,
        storage_path: str = "storage/business_memory",
        collection_name: str = "business_memories",
        vector_size: int = 384,
    ):

        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name
        self.vector_size = vector_size

        self.client = QdrantClient(
            path=str(self.storage_path)
        )

        self._initialize_collection()

    def _initialize_collection(self):

        collections = self.client.get_collections().collections

        collection_exists = any(
            collection.name == self.collection_name
            for collection in collections
        )

        if not collection_exists:

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def save_memory(
        self,
        memory: BusinessMemory,
        embedding: list[float],
    ):

        if len(embedding) != self.vector_size:
            raise ValueError(
                f"Expected embedding size {self.vector_size}, "
                f"received {len(embedding)}."
            )

        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            memory.memory_id,
        ))

        payload = memory.model_dump(mode="json")

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            ],
        )

    def search_memories(
        self,
        embedding: list[float],
        limit: int = 5,
        department: str | None = None,
        memory_type: str | None = None,
    ) -> list[MemorySearchResult]:

        if len(embedding) != self.vector_size:
            raise ValueError(
                f"Expected embedding size {self.vector_size}, "
                f"received {len(embedding)}."
            )

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        conditions = []

        if department:
            conditions.append(
                models.FieldCondition(
                    key="department",
                    match=models.MatchValue(value=department),
                )
            )

        if memory_type:
            conditions.append(
                models.FieldCondition(
                    key="memory_type",
                    match=models.MatchValue(value=memory_type),
                )
            )

        query_filter = (
            models.Filter(must=conditions)
            if conditions
            else None
        )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points

        return [
            MemorySearchResult(
                memory=BusinessMemory.model_validate(point.payload),
                relevance_score=point.score,
            )
            for point in results
            if isinstance(point.payload, dict)
            and point.payload.get("memory_type") != "prediction"
        ]

    def get_memories_by_request_id(
        self,
        request_id: str,
    ) -> list[BusinessMemory]:
        """
        Retrieve all memory records belonging to one workflow.
        """

        if not request_id or not request_id.strip():
            raise ValueError("request_id cannot be empty.")

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="request_id",
                    match=models.MatchValue(value=request_id),
                )
            ]
        )

        records, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=query_filter,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )

        return [
            BusinessMemory.model_validate(record.payload)
            for record in records
            if isinstance(record.payload, dict)
            and record.payload.get("memory_type") != "prediction"
        ]

    def close(self):
        self.client.close()
