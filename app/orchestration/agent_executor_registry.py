from app.agents.placeholder import placeholder_agent


AGENT_EXECUTORS = {
    "SalesAgent": placeholder_agent,
    "MarketingAgent": placeholder_agent,
    "FinanceAgent": placeholder_agent,
    "InventoryAgent": placeholder_agent,
}


def get_agent_executor(agent_name: str):

    executor = AGENT_EXECUTORS.get(agent_name)

    if executor is None:
        raise ValueError(
            f"No executor registered for {agent_name}"
        )

    return executor