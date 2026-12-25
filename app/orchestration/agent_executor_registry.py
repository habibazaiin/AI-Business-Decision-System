import os
from functools import lru_cache

from dotenv import load_dotenv


@lru_cache(maxsize=1)
def _get_marketing_agent():
    from app.agents.marketing.agent import MarketingAgent

    return MarketingAgent()


@lru_cache(maxsize=1)
def _get_finance_agent():
    from app.agents.finance.agent import FinanceAgent

    return FinanceAgent()


@lru_cache(maxsize=1)
def _get_inventory_agent():
    load_dotenv()
    os.environ.setdefault("GROQ_MODEL", "openai/gpt-oss-120b")

    from app.agents.inventory.agent import InventoryAgent

    return InventoryAgent()


def execute_marketing_agent(agent_input):
    return _get_marketing_agent().run(agent_input)


def execute_finance_agent(agent_input):
    return _get_finance_agent().run(agent_input)


def execute_inventory_agent(agent_input):
    result = _get_inventory_agent().run(agent_input)
    expected_name = getattr(agent_input, "agent_name", None) or "InventoryAgent"

    if hasattr(result, "model_copy") and getattr(result, "agent_name", None) != expected_name:
        return result.model_copy(update={"agent_name": expected_name})

    if isinstance(result, dict) and result.get("agent_name") != expected_name:
        return {**result, "agent_name": expected_name}

    return result


AGENT_EXECUTORS = {
    "MarketingAgent": execute_marketing_agent,
    "FinanceAgent": execute_finance_agent,
    "InventoryAgent": execute_inventory_agent,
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
