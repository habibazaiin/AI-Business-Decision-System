from abc import ABC, abstractmethod
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput


class BaseAgent(ABC):
    name: str = "base_agent"

    @abstractmethod
    def run(self, agent_input: AgentInput) -> AgentOutput:
        """Execute the agent task and return a structured AgentOutput."""
        raise NotImplementedError