from app.contracts.supervisor_schemas import BusinessRequest, Task, TaskPlan
from app.orchestration.registry import AGENT_REGISTRY


def create_execution_plan(llm, request: BusinessRequest) -> list[Task]:
    structured_llm = llm.with_structured_output(TaskPlan)

    available_capabilities = {
        agent: info["capabilities"]
        for agent, info in AGENT_REGISTRY.items()
    }

    prompt = f"""
    You are a Business Task Planning component.

    Business Request:
    {request.model_dump_json(indent=2)}

    Available Agents and Capabilities:
    {available_capabilities}

    Instructions:
    1. Break the business objective into executable tasks.
    2. Assign the most suitable required_capability to each task.
    3. Choose capabilities ONLY from the provided list.
    4. Do not invent new capabilities.
    5. Set assigned_agent to null.
    6. Define dependencies between tasks using task IDs.
    7. Set every task status to pending.
    8. Include prediction or optimization tasks only when required.

    Return the execution plan.
    """

    result = structured_llm.invoke(prompt)
    return result.tasks