import pytest
from pydantic import ValidationError

from app.memory.memory_retriever import MemoryRetriever
from app.memory.memory_schemas import (
    BusinessMemory,
    MemoryResolutionDecision,
    MemorySearchResult,
)
from app.memory.memory_writer import MemoryWriter


class FakeEmbedder:
    def __init__(self, dim: int = 4):
        self.embedding_dimension = dim
        self.encoded_texts = []

    def encode_text(self, text: str) -> list[float]:
        self.encoded_texts.append(text)
        return [1.0] + [0.0] * (self.embedding_dimension - 1)


class FakeStore:
    def __init__(self, vector_size: int = 4, results=None, workflow=None):
        self.vector_size = vector_size
        self.saved = []
        self.results = results or []
        self.workflow = workflow or []

    def save_memory(self, memory, embedding):
        self.saved.append((memory, embedding))

    def search_memories(self, **kwargs):
        return list(self.results)

    def get_memories_by_request_id(self, request_id):
        return list(self.workflow)


def _sample_memory(memory_id: str = "", request_id: str = "req-1"):
    return BusinessMemory(
        memory_id=memory_id,
        request_id=request_id,
        memory_type="final_summary",
        content="Revenue grew 15% in Q4.",
        user_query="Analyze Q4 revenue.",
    )


def test_memory_writer_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="Embedding dimension"):
        MemoryWriter(store=FakeStore(vector_size=4), embedder=FakeEmbedder(dim=8))


def test_memory_writer_generates_id_and_saves():
    store = FakeStore(vector_size=4)
    embedder = FakeEmbedder(dim=4)
    writer = MemoryWriter(store=store, embedder=embedder)

    memory = _sample_memory(memory_id="")
    saved_id = writer.write_memory(memory)

    assert saved_id
    assert embedder.encoded_texts == [memory.content]
    assert len(store.saved) == 1
    assert store.saved[0][0].memory_id == saved_id


def test_memory_retriever_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="Embedding dimension"):
        MemoryRetriever(store=FakeStore(vector_size=4), embedder=FakeEmbedder(dim=8))


def test_memory_retriever_rejects_empty_query():
    retriever = MemoryRetriever(store=FakeStore(), embedder=FakeEmbedder())
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve_memories("   ")


def test_memory_retriever_filters_by_score_threshold():
    high = MemorySearchResult(memory=_sample_memory("m1"), relevance_score=0.82)
    low = MemorySearchResult(memory=_sample_memory("m2"), relevance_score=0.25)

    retriever = MemoryRetriever(
        store=FakeStore(results=[high, low]),
        embedder=FakeEmbedder(),
    )

    context = retriever.retrieve_memories(
        query="Q4 revenue",
        score_threshold=0.5,
    )

    assert context.total_memories == 1
    assert context.memories[0].memory.memory_id == "m1"


def test_memory_retriever_retrieve_workflow_delegates():
    expected = [_sample_memory("m1", "req-99")]
    retriever = MemoryRetriever(
        store=FakeStore(workflow=expected),
        embedder=FakeEmbedder(),
    )

    assert retriever.retrieve_workflow("req-99") == expected


def test_memory_resolution_decision_validation():
    ok = MemoryResolutionDecision(
        status="resolved",
        selected_request_id="req-1",
        reason="Exact match.",
    )
    assert ok.selected_request_id == "req-1"

    with pytest.raises(ValidationError):
        MemoryResolutionDecision(status="resolved", selected_request_id=None)

    with pytest.raises(ValidationError):
        MemoryResolutionDecision(status="ambiguous", selected_request_id="req-1")

    with pytest.raises(ValidationError):
        MemoryResolutionDecision(status="not_found", selected_request_id="req-1")
