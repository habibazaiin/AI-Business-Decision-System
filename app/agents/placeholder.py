
from app.contracts.agent_output import AgentOutput


def placeholder_agent(agent_input):

    dependency_ids = list(agent_input.context.keys())

    return AgentOutput(
        request_id=agent_input.request_id,
        task_id=agent_input.task_id,
        agent_name=agent_input.agent_name,
        status="completed",
        summary=f"Received task: {agent_input.task_description}",

        findings=[
            {
                "title": "Dependency Context Check",
                "description": (
                    "The agent received the results of its "
                    "dependent tasks."
                ),
                "evidence": [
                    f"Received dependency results: {dependency_ids}"
                ]
            }
        ],

        metrics={},
        assumptions=[],
        risks=[],
        recommendations=[],
        errors=[]
    )
