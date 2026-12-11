from typing import Optional, Any
from pydantic import BaseModel, Field

####converting user request into structured request (schema) using pydantic
##########################user request schema#####################################
class BusinessRequest(BaseModel):

    user_query: str = Field(
        description="The original question submitted by the user"
    )

    objective: str = Field(
        description="The main business objective"
    )

    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Business constraints such as budget, resources, or deadlines"
    )

    time_period: Optional[str] = Field(
        default=None,
        description="The time period relevant to the request"
    )

    departments: list[str] = Field(
        default_factory=list,
        description="Business departments relevant to the request"
    )

    requires_prediction: bool = Field(
        default=False,
        description="Whether predictive analysis is required"
    )

    requires_optimization: bool = Field(
        default=False,
        description="Whether optimization is required"
    )



###############################task schema########################
class Task(BaseModel):

    task_id: str

    description: str

    required_capability: str

    assigned_agent: Optional[str] = None

    dependencies: list[str] = Field(
        default_factory=list
    )

    status: str = "pending"





##############tasks ely el llm hytl3ha mn fehmo ll user query##############
#hy2sm el user query into subtasks w yb3tha f list
class TaskPlan(BaseModel):

    tasks: list[Task] = Field(
        description="The list of tasks required to fulfill the business request"
    )





########################################AGENT input SCHEMA####################################
#############MWGODA 3ND REEM BRDU BS 7TAHA HENA K TGME3 SCHEMAS###################################
class AgentInput(BaseModel):
    request_id: str
    task_id: str
    task_description: str

    user_request: str
    objective: str

    context: dict[str, Any] = Field(default_factory=dict)

    data_references: list[str] = Field(default_factory=list)

    constraints: dict[str, Any] = Field(default_factory=dict)