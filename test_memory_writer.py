
from app.memory.memory_schemas import BusinessMemory
from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_embedder import MemoryEmbedder
from app.memory.memory_writer import MemoryWriter


store = BusinessMemoryStore()
embedder = MemoryEmbedder()

writer = MemoryWriter(
    store=store,
    embedder=embedder,
)

memory = BusinessMemory(
    memory_id="test-memory-001",
    request_id="request-001",
    memory_type="optimization",
    content=(
        "The inventory optimization recommended reducing "
        "excess stock to lower storage costs."
    ),
    user_query="How can we reduce inventory storage costs?",
    objective="Reduce inventory costs",
    department="Inventory",
    agent_name="InventoryAgent",
    metadata={
        "status": "completed",
        "scenario_id": "scenario-A",
    },
)

saved_id = writer.write_memory(memory)

print("Memory saved successfully!")
print("Memory ID:", saved_id)

store.close()
