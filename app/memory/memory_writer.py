
import uuid

from app.memory.memory_schemas import BusinessMemory
from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_embedder import MemoryEmbedder


class MemoryWriter:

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

    def write_memory(
        self,
        memory: BusinessMemory,
    ) -> str:

        if not memory.memory_id:
            memory.memory_id = str(uuid.uuid4())

        embedding = self.embedder.encode_text(
            memory.content
        )

        self.store.save_memory(
            memory=memory,
            embedding=embedding,
        )

        return memory.memory_id
