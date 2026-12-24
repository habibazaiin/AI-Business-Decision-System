from functools import lru_cache


@lru_cache(maxsize=1)
def _get_marketing_agent():
    from app.agents.marketing.agent import MarketingAgent

    return MarketingAgent()


@lru_cache(maxsize=1)
def _get_finance_agent():
    from app.agents.finance.agent import FinanceAgent

    return FinanceAgent()


def execute_marketing_agent(agent_input):
    return _get_marketing_agent().run(agent_input)


def execute_finance_agent(agent_input):
    return _get_finance_agent().run(agent_input)


AGENT_EXECUTORS = {
    "MarketingAgent": execute_marketing_agent,
    "FinanceAgent": execute_finance_agent,
}


def get_implemented_agents() -> set[str]:
    return set(AGENT_EXECUTORS.keys())


def get_agent_executor(agent_name: str):

    executor = AGENT_EXECUTORS.get(agent_name)

    if executor is None:
        raise ValueError(
            f"No executor registered for {agent_name}"
        )

    return executor
