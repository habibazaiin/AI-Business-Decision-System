
from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_embedder import MemoryEmbedder
from app.memory.memory_retriever import MemoryRetriever


store = BusinessMemoryStore()
embedder = MemoryEmbedder()

retriever = MemoryRetriever(
    store=store,
    embedder=embedder,
)

try:
    # Test 1: Semantic retrieval
    context = retriever.retrieve_memories(
        query="How can we reduce warehouse holding expenses?",
        limit=5,
    )

    print("Semantic memories:", context.total_memories)

    # Test 2: Retrieve complete workflow
    workflow_memories = retriever.retrieve_workflow(
        request_id="test-workflow-001"
    )

    print("Workflow memories:", len(workflow_memories))

    for memory in workflow_memories:
        print(memory.memory_type, "->", memory.memory_id)

finally:
    store.close()
