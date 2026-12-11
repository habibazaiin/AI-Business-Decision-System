#######################3byakhod el tasks after el routing w ygahz input lkol agent using agent input schema####################
from supervisor.schemas import AgentInput, BusinessRequest, Task


def build_agent_input(
    task: Task, #from task schema
    request: BusinessRequest, #from query schema 
    request_id: str,
    context: dict = None,   
    data_references: list = None  
):
    agent_input = AgentInput(
        request_id=request_id,
        task_id=task.task_id,
        task_description=task.description,

        user_request=request.user_query,
        objective=request.objective,

        context=context or {},
        data_references=data_references or [],
        constraints=request.constraints
    )

    return agent_input