
from app.memory.business_memory_store import BusinessMemoryStore


store = BusinessMemoryStore()

try:
    memories = store.get_memories_by_request_id(
        request_id="test-workflow-001"
    )

    print("Retrieved memories:", len(memories))

    for memory in memories:
        print("\nMemory ID:", memory.memory_id)
        print("Type:", memory.memory_type)
        print("Agent:", memory.agent_name)
        print("Content:", memory.content[:200])

finally:
    store.close()
