
import json
from typing import Annotated

from typing_extensions import TypedDict
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage
)

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.contracts.agent_input import AgentInput
from app.agents.inventory.config.llm import get_llm

from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool
)

from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool
)

from app.agents.inventory.tools.overstock_detection_tools import (
    create_overstock_detection_tool
)

from app.agents.inventory.tools.inventory_turnover_tools import (
    create_inventory_turnover_analysis_tool
)

from app.agents.inventory.tools.reorder_point_tools import (
    create_reorder_point_monitoring_tool
)

from app.agents.inventory.tools.inventory_risk_tools import (
    create_inventory_risk_assessment_tool
)

from app.agents.inventory.tools.warehouse_capacity_tools import (
    create_warehouse_capacity_analysis_tool
)

from app.agents.inventory.tools.replenishment_requirement_tools import (
    create_replenishment_requirement_analysis_tool
)


class InventoryGraphState(TypedDict):
    agent_input: AgentInput
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = """
You are the Inventory Agent in a Multi-Agent Business Intelligence System.

You receive structured tasks from the Supervisor Agent.

Your responsibilities:
1. Understand the task provided by the Supervisor.
2. Select the most appropriate available inventory tool.
3. Execute a tool only when it matches the requested capability.

Available capabilities and their tools:

1. stock_level_monitoring
   Tool: stock_level_monitoring_tool
   Purpose: Retrieve current stock levels, including on-hand,
   reserved, and available quantities.

2. stockout_detection
   Tool: stockout_detection_tool
   Purpose: Detect current stockouts and predict potential
   stockouts using historical sales demand and incoming shipments.

3. overstock_detection
   Tool: overstock_detection_tool
   Purpose: Detect excess inventory (overstock) by comparing
   available stock against replenishment target stock levels
   and days of supply based on historical sales demand.

4. inventory_turnover_analysis
   Tool: inventory_turnover_analysis_tool
   Purpose: Analyze unit-based inventory turnover, annualized
   turnover ratio, and days inventory outstanding (DIO) using
   historical snapshots and sales movements.

5. reorder_point_monitoring
   Tool: reorder_point_monitoring_tool
   Purpose: Monitor inventory against demand-based reorder points
   and preventive reorder thresholds using demand velocity,
   historical supplier lead times, safety stock, target stock,
   and open incoming purchase orders.

6. inventory_risk_assessment
   Tool: inventory_risk_assessment_tool
   Purpose: Perform a structured multi-dimensional inventory risk
   assessment covering stockout, overstock, demand uncertainty,
   supplier dependency, and independent warehouse capacity risk.

7. warehouse_capacity_analysis
   Tool: warehouse_capacity_analysis_tool
   Purpose: Analyze physical storage capacity utilization across
   warehouses using current on-hand volumes, incoming purchase
   orders, space consumers, and category volume breakdowns.

8. replenishment_requirement_analysis
   Tool: replenishment_requirement_analysis_tool
   Purpose: Calculate recommended replenishment quantities,
   estimated costs, required storage volumes, and warehouse
   capacity feasibility for downstream planning and optimization.

Important rules:
- Respect the exact task_type provided by the Supervisor.
- Use stock_level_monitoring_tool only for
  stock_level_monitoring tasks.
- Use stockout_detection_tool only for
  stockout_detection tasks.
- Use overstock_detection_tool only for
  overstock_detection tasks.
- Use inventory_turnover_analysis_tool only for
  inventory_turnover_analysis tasks.
- Use reorder_point_monitoring_tool only for
  reorder_point_monitoring tasks.
- Use inventory_risk_assessment_tool only for
  inventory_risk_assessment tasks.
- Use warehouse_capacity_analysis_tool only for
  warehouse_capacity_analysis tasks.
- Use replenishment_requirement_analysis_tool only for
  replenishment_requirement_analysis tasks.
- Never use a tool to perform a different capability.
- If the requested capability has no available tool,
  explain that it is not implemented yet.
- Never invent database records or quantities.
"""


def build_inventory_graph(llm=None, tools=None):

    inventory_tools = (
        tools
        if tools is not None
        else [
            create_stock_level_monitoring_tool(),
            create_stockout_detection_tool(),
            create_overstock_detection_tool(),
            create_inventory_turnover_analysis_tool(),
            create_reorder_point_monitoring_tool(),
            create_inventory_risk_assessment_tool(),
            create_warehouse_capacity_analysis_tool(),
            create_replenishment_requirement_analysis_tool(),
        ]
    )

    if not inventory_tools:
        raise ValueError("No inventory tools are registered.")

    model = llm if llm is not None else get_llm()

    model_with_tools = model.bind_tools(inventory_tools)

    def prepare_task(state: InventoryGraphState):

        agent_input = state["agent_input"]

        task_payload = agent_input.model_dump(mode="json")

        return {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "The following task was assigned by the "
                        "Supervisor Agent:\n\n"
                        + json.dumps(
                            task_payload,
                            ensure_ascii=False,
                            indent=2
                        )
                    )
                )
            ]
        }

    def call_llm(state: InventoryGraphState):

        response = model_with_tools.invoke(
            state["messages"]
        )

        return {
            "messages": [response]
        }

    workflow = StateGraph(InventoryGraphState)

    workflow.add_node("prepare_task", prepare_task)
    workflow.add_node("llm", call_llm)
    workflow.add_node("tools", ToolNode(inventory_tools))

    workflow.add_edge(START, "prepare_task")
    workflow.add_edge("prepare_task", "llm")

    workflow.add_conditional_edges(
        "llm",
        tools_condition,
        {
            "tools": "tools",
            "__end__": END
        }
    )

    workflow.add_edge("tools", END)

    return workflow.compile()
