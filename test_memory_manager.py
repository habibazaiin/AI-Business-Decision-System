
from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_embedder import MemoryEmbedder
from app.memory.memory_writer import MemoryWriter
from app.memory.memory_manager import MemoryManager


store = BusinessMemoryStore()
embedder = MemoryEmbedder()

writer = MemoryWriter(
    store=store,
    embedder=embedder,
)

manager = MemoryManager(writer=writer)


fake_state = {
    "request_id": "test-workflow-001",

    "user_query": "Analyze inventory and reduce holding costs.",

    "request": {
        "user_query": "Analyze inventory and reduce holding costs.",
        "objective": "Reduce warehouse holding expenses.",
        "departments": ["inventory"],
    },

    "agent_results": {
        "inventory": {
            "request_id": "test-workflow-001",
            "agent_name": "inventory",
            "status": "completed",
            "summary": "Excess stock was identified.",
            "findings": [
                {
                    "title": "Excess inventory",
                    "description": "Some products have excess stock.",
                    "evidence": ["High inventory levels"],
                }
            ],
            "recommendations": [
                {
                    "action": "Reduce excess stock",
                    "reason": "Lower holding costs.",
                    "priority": "high",
                }
            ],
        }
    },

    "prediction_results": {},

    "optimization_results": {},

    "final_response_data": {
        "request_id": "test-workflow-001",
        "workflow_status": "completed",
        "overview": "Excess inventory was identified.",
    },
}


try:
    saved_ids = manager.save_workflow_memory(fake_state)

    print("Saved memories:", len(saved_ids))

    for memory_id in saved_ids:
        print("Memory ID:", memory_id)

finally:
    store.close()
