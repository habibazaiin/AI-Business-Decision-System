
from app.contracts.supervisor_schemas import (
    BusinessRequest,
    TaskPlan,
)

from app.orchestration.agent_capability_registry import AGENT_REGISTRY


def create_execution_plan(llm, request: BusinessRequest):

    structured_llm = llm.with_structured_output(TaskPlan)

    available_capabilities = {
        agent: info["capabilities"]
        for agent, info in AGENT_REGISTRY.items()
    }

    prompt = f"""
You are a Business Task Planning component
inside an AI-powered Business Decision System.

Business Request:
{request.model_dump_json(indent=2)}

Available Department Agents and Capabilities:
{available_capabilities}

Instructions:

1. Break the business objective into executable
   department-level tasks.

2. Assign the most suitable required_capability
   to each task.

3. Choose capabilities ONLY from the provided list.

4. Do not invent new capabilities.

5. Set assigned_agent to null.
   The Router will assign the appropriate agent.

6. Define dependencies between tasks using task IDs.

7. Set every task status to pending.

8. Create tasks ONLY for department agents
   available in the provided registry.

9. NEVER create tasks for Prediction or Optimization.
   They are separate downstream components and
   are handled by the Post Execution Processor.

10. Create only tasks necessary to fulfill
    the user's business objective.

11. Do not create unnecessary or duplicate tasks.

Return a structured TaskPlan.
"""

    result = structured_llm.invoke(prompt)

    return result.tasks
