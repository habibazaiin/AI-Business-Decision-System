import pytest

from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_schemas import BusinessMemory


def _make_memory(
    memory_id: str,
    request_id: str,
    memory_type: str = "department_result",
    department: str = "Finance",
    content: str = "Q4 profit margin was 22%.",
) -> BusinessMemory:
    return BusinessMemory(
        memory_id=memory_id,
        request_id=request_id,
        memory_type=memory_type,
        content=content,
        user_query="Analyze Q4 performance.",
        objective="Improve profitability.",
        department=department,
        agent_name=f"{department}Agent",
    )


def test_save_search_and_filter_memories(tmp_path):
    store = BusinessMemoryStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_memories",
        vector_size=4,
    )
    try:
        fin = _make_memory("m1", "req-1", "department_result", "Finance")
        mkt = _make_memory("m2", "req-1", "final_summary", "Marketing")

        store.save_memory(fin, [1.0, 0.0, 0.0, 0.0])
        store.save_memory(mkt, [0.0, 1.0, 0.0, 0.0])

        results = store.search_memories([1.0, 0.0, 0.0, 0.0], limit=5)
        assert len(results) == 2
        assert results[0].memory.memory_id == "m1"

        fin_only = store.search_memories(
            [1.0, 0.0, 0.0, 0.0],
            limit=5,
            department="Finance",
        )
        assert [r.memory.memory_id for r in fin_only] == ["m1"]

        summary_only = store.search_memories(
            [0.0, 1.0, 0.0, 0.0],
            limit=5,
            memory_type="final_summary",
        )
        assert [r.memory.memory_id for r in summary_only] == ["m2"]
    finally:
        store.close()


def test_save_memory_upsert_is_idempotent(tmp_path):
    store = BusinessMemoryStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_memories",
        vector_size=4,
    )
    try:
        original = _make_memory("m1", "req-1", content="Initial summary.")
        updated = _make_memory("m1", "req-1", content="Updated summary.")

        store.save_memory(original, [1.0, 0.0, 0.0, 0.0])
        store.save_memory(updated, [1.0, 0.0, 0.0, 0.0])

        records = store.get_memories_by_request_id("req-1")
        assert len(records) == 1
        assert records[0].content == "Updated summary."
    finally:
        store.close()


def test_get_memories_by_request_id_isolates_workflows(tmp_path):
    store = BusinessMemoryStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_memories",
        vector_size=4,
    )
    try:
        store.save_memory(_make_memory("m1", "req-A"), [1.0, 0.0, 0.0, 0.0])
        store.save_memory(_make_memory("m2", "req-A", "final_summary"), [0.9, 0.1, 0.0, 0.0])
        store.save_memory(_make_memory("m3", "req-B"), [0.0, 1.0, 0.0, 0.0])

        req_a = store.get_memories_by_request_id("req-A")
        assert {m.memory_id for m in req_a} == {"m1", "m2"}

        req_b = store.get_memories_by_request_id("req-B")
        assert [m.memory_id for m in req_b] == ["m3"]
    finally:
        store.close()


def test_store_validation_errors(tmp_path):
    store = BusinessMemoryStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_memories",
        vector_size=4,
    )
    try:
        mem = _make_memory("m1", "req-1")

        with pytest.raises(ValueError, match="Expected embedding size 4"):
            store.save_memory(mem, [1.0, 0.0])

        with pytest.raises(ValueError, match="Expected embedding size 4"):
            store.search_memories([1.0, 0.0])

        with pytest.raises(ValueError, match="limit must be at least 1"):
            store.search_memories([1.0, 0.0, 0.0, 0.0], limit=0)

        with pytest.raises(ValueError, match="request_id cannot be empty"):
            store.get_memories_by_request_id("   ")
    finally:
        store.close()
