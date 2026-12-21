
from app.memory.memory_schemas import (
    MemoryContext,
    MemorySearchResult,
)
from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_embedder import MemoryEmbedder


class MemoryRetriever:

    def __init__(
        self,
        store: BusinessMemoryStore,
        embedder: MemoryEmbedder,
    ):
        self.store = store
        self.embedder = embedder

        if store.vector_size != embedder.embedding_dimension:
            raise ValueError(
                "Embedding dimension does not match Qdrant vector size."
            )

    def retrieve_memories(
        self,
        query: str,
        limit: int = 5,
        department: str | None = None,
        memory_type: str | None = None,
        score_threshold: float | None = None,
    ) -> MemoryContext:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.embedder.encode_text(query)

        memories = self.store.search_memories(
            embedding=embedding,
            limit=limit,
            department=department,
            memory_type=memory_type,
        )

        if score_threshold is not None:
            memories = [
                result
                for result in memories
                if result.relevance_score >= score_threshold
            ]

        return MemoryContext(
            query=query,
            memories=memories,
            total_memories=len(memories),
        )

    def retrieve_workflow(
        self,
        request_id: str,
    ) -> list:

        return self.store.get_memories_by_request_id(
            request_id=request_id
        )
