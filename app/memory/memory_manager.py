
import json
from typing import Any

from app.memory.memory_schemas import BusinessMemory
from app.memory.memory_writer import MemoryWriter


class MemoryManager:

    def __init__(self, writer: MemoryWriter):
        self.writer = writer

    @staticmethod
    def _to_dict(value: Any) -> dict:
        """
        Convert Pydantic models or dictionaries into dictionaries.
        """
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")

        if isinstance(value, dict):
            return value

        return {}

    @staticmethod
    def _serialize(content: dict[str, Any]) -> str:
        """
        Convert structured business information into searchable text.
        """
        return json.dumps(
            content,
            ensure_ascii=False,
            default=str,
            indent=2,
        )

    def _create_memory(
        self,
        request_id: str,
        memory_type: str,
        content: dict[str, Any],
        user_query: str,
        objective: str = "",
        department: str | None = None,
        agent_name: str | None = None,
    ) -> BusinessMemory:

        return BusinessMemory(
            memory_id=f"{request_id}_{memory_type}_{department or agent_name or 'general'}",
            request_id=request_id,
            memory_type=memory_type,
            content=self._serialize(content),
            user_query=user_query,
            objective=objective,
            department=department,
            agent_name=agent_name,
            metadata={
                "source": "supervisor",
            },
        )

    def save_workflow_memory(
        self,
        state: dict[str, Any],
    ) -> list[str]:
        """
        Save important results from a completed or partially completed workflow.

        Returns the IDs of successfully saved memories.
        """

        request_id = state.get("request_id")

        if not request_id:
            raise ValueError("Workflow state must contain request_id.")

        request = self._to_dict(state.get("request"))
        final_response = self._to_dict(
            state.get("final_response_data")
        )

        user_query = (
            request.get("user_query")
            or state.get("user_query")
            or ""
        )

        objective = request.get("objective", "")

        memories: list[BusinessMemory] = []

        # 1. Original business request
        if request:
            memories.append(
                self._create_memory(
                    request_id=request_id,
                    memory_type="business_request",
                    content=request,
                    user_query=user_query,
                    objective=objective,
                )
            )

        # 2. Department agent results
        agent_results = state.get("agent_results", {})

        for agent_name, raw_result in agent_results.items():

            result = self._to_dict(raw_result)

            if not result:
                continue

            memories.append(
                self._create_memory(
                    request_id=request_id,
                    memory_type="department_result",
                    content=result,
                    user_query=user_query,
                    objective=objective,
                    agent_name=agent_name,
                    department=agent_name,
                )
            )

        # 3. Prediction results
        prediction = self._to_dict(
            state.get("prediction_results")
        )

        if prediction:
            memories.append(
                self._create_memory(
                    request_id=request_id,
                    memory_type="prediction",
                    content=prediction,
                    user_query=user_query,
                    objective=objective,
                )
            )

        # 4. Optimization results
        optimization = self._to_dict(
            state.get("optimization_results")
        )

        if optimization:
            memories.append(
                self._create_memory(
                    request_id=request_id,
                    memory_type="optimization",
                    content=optimization,
                    user_query=user_query,
                    objective=objective,
                )
            )

        # 5. Final workflow summary
        if final_response:
            memories.append(
                self._create_memory(
                    request_id=request_id,
                    memory_type="final_summary",
                    content=final_response,
                    user_query=user_query,
                    objective=objective,
                )
            )

        saved_memory_ids = []

        for memory in memories:
            saved_id = self.writer.write_memory(memory)
            saved_memory_ids.append(saved_id)

        return saved_memory_ids
