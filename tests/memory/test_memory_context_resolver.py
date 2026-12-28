
import pytest
from datetime import datetime, timezone

from app.memory.memory_schemas import (
    BusinessMemory,
    MemoryContext,
    MemorySearchResult,
    MemoryResolutionDecision,
)
from app.memory.memory_context_resolver import (
    MemoryContextResolver,
)


class FakeRetriever:

    def __init__(self, candidates=None, workflow_memories=None):
        self.candidates = candidates or []
        self.workflow_memories = workflow_memories or []

        self.retrieve_called = False
        self.workflow_called = False

    def retrieve_memories(self, **kwargs):
        self.retrieve_called = True

        return MemoryContext(
            query=kwargs["query"],
            memories=self.candidates,
            total_memories=len(self.candidates),
        )

    def retrieve_workflow(self, request_id):
        self.workflow_called = True

        return [
            memory
            for memory in self.workflow_memories
            if memory.request_id == request_id
        ]


class FakeLLM:

    def __init__(self, decision):
        self.decision = decision
        self.invoke_called = False

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        self.invoke_called = True
        return self.decision


def create_memory(
    request_id="workflow-001",
    memory_type="final_summary",
):
    return BusinessMemory(
        memory_id=f"{request_id}_{memory_type}",
        request_id=request_id,
        memory_type=memory_type,
        content="Inventory analysis recommended reducing excess stock.",
        user_query="Analyze inventory and reduce holding costs.",
        objective="Reduce inventory holding costs.",
        department="inventory",
        created_at=datetime.now(timezone.utc),
    )


def create_candidate(memory, relevance_score=0.85):
    return MemorySearchResult(
        memory=memory,
        relevance_score=relevance_score,
    )


# --------------------------------------------------
# Basic workflow resolution tests
# --------------------------------------------------

def test_no_past_reference():

    retriever = FakeRetriever()
    llm = FakeLLM(None)

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Analyze this month's sales."
    )

    assert result.reference_detected is False
    assert result.resolution_status == "not_needed"
    assert result.total_memories == 0

    assert retriever.retrieve_called is False
    assert llm.invoke_called is False


def test_no_candidates_returns_not_found():

    retriever = FakeRetriever(candidates=[])
    llm = FakeLLM(None)

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect today's forecast with yesterday's analysis."
    )

    assert result.reference_detected is True
    assert result.resolution_status == "not_found"

    assert retriever.retrieve_called is True
    assert llm.invoke_called is False


def test_resolved_workflow():

    memory = create_memory()

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)],
        workflow_memories=[
            memory,
            create_memory(
                request_id="workflow-001",
                memory_type="department_result",
            ),
        ],
    )

    llm = FakeLLM(
        MemoryResolutionDecision(
            status="resolved",
            selected_request_id="workflow-001",
            reason="The user referred to the previous inventory analysis.",
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect today's forecast with yesterday's inventory analysis."
    )

    assert result.reference_detected is True
    assert result.resolution_status == "resolved"
    assert result.selected_request_id == "workflow-001"

    assert result.total_memories == 2
    assert retriever.workflow_called is True
    assert llm.invoke_called is True

    # Matching candidate preserves its relevance score
    by_id = {r.memory.memory_id: r.relevance_score for r in result.memories}
    assert by_id[memory.memory_id] == 0.85


def test_ambiguous_workflow():

    memory = create_memory()

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)]
    )

    llm = FakeLLM(
        MemoryResolutionDecision(
            status="ambiguous",
            reason="Multiple workflows may match the reference.",
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect this with the previous analysis."
    )

    assert result.resolution_status == "ambiguous"
    assert result.selected_request_id is None
    assert result.total_memories == 0

    assert retriever.workflow_called is False


def test_llm_returns_not_found():

    memory = create_memory()

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)]
    )

    llm = FakeLLM(
        MemoryResolutionDecision(
            status="not_found",
            reason="No candidate matches the reference.",
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect this with yesterday's analysis."
    )

    assert result.resolution_status == "not_found"
    assert result.selected_request_id is None
    assert retriever.workflow_called is False


def test_llm_cannot_select_unknown_workflow():

    memory = create_memory()

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)]
    )

    llm = FakeLLM(
        MemoryResolutionDecision(
            status="resolved",
            selected_request_id="unknown-workflow",
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect this with yesterday's inventory analysis."
    )

    assert result.resolution_status == "not_found"
    assert result.selected_request_id is None
    assert retriever.workflow_called is False


def test_resolved_workflow_not_found_in_store():

    memory = create_memory()

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)],
        workflow_memories=[],
    )

    llm = FakeLLM(
        MemoryResolutionDecision(
            status="resolved",
            selected_request_id="workflow-001",
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    result = resolver.resolve(
        "Connect this with yesterday's inventory analysis."
    )

    assert result.resolution_status == "not_found"
    assert result.total_memories == 0
    assert retriever.workflow_called is True


# --------------------------------------------------
# Candidate grouping tests
# --------------------------------------------------

def test_candidates_are_grouped_by_request_id():

    memory_1 = create_memory(
        request_id="workflow-001",
        memory_type="business_request",
    )

    memory_2 = create_memory(
        request_id="workflow-001",
        memory_type="department_result",
    )

    memory_3 = create_memory(
        request_id="workflow-002",
        memory_type="final_summary",
    )

    candidates = [
        create_candidate(memory_1),
        create_candidate(memory_2),
        create_candidate(memory_3),
    ]

    grouped = MemoryContextResolver._group_candidates_by_request_id(
        candidates
    )

    assert len(grouped) == 2

    workflow_1 = next(
        item for item in grouped
        if item["request_id"] == "workflow-001"
    )

    assert len(workflow_1["memories"]) == 2
    assert workflow_1["relevance_score"] == 0.85


def test_grouping_keeps_highest_relevance_score():

    memory_1 = create_memory(
        request_id="workflow-001",
        memory_type="business_request",
    )

    memory_2 = create_memory(
        request_id="workflow-001",
        memory_type="department_result",
    )

    memory_3 = create_memory(
        request_id="workflow-002",
        memory_type="final_summary",
    )

    candidates = [
        create_candidate(memory_1, relevance_score=0.60),
        create_candidate(memory_2, relevance_score=0.90),
        create_candidate(memory_3, relevance_score=0.75),
    ]

    grouped = MemoryContextResolver._group_candidates_by_request_id(
        candidates
    )

    workflow_1 = next(
        item for item in grouped
        if item["request_id"] == "workflow-001"
    )

    workflow_2 = next(
        item for item in grouped
        if item["request_id"] == "workflow-002"
    )

    assert workflow_1["relevance_score"] == 0.90
    assert workflow_2["relevance_score"] == 0.75


# --------------------------------------------------
# Historical reference detection tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "Do you remember the inventory analysis we did yesterday?",
        "Use the previous sales report.",
        "Compare today's forecast with last week's forecast.",
        "As we discussed before, reduce inventory costs.",
        "Continue from the previous workflow.",
        "Build on our earlier optimization.",
        "Connect today's forecast to the previous inventory analysis.",
        "What we did before for inventory was useful.",
        "Can you refer back to the prior report?",
    ],
)
def test_has_past_reference_detects_previous_work(query):

    assert MemoryContextResolver._has_past_reference(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "Analyze the current inventory levels.",
        "Generate a sales forecast for next month.",
        "Optimize the inventory allocation.",
        "Connect sales forecasts to inventory planning.",
        "Create a new financial report.",
        "What is the current stock level?",
        "",
        "   ",
    ],
)
def test_has_past_reference_ignores_new_requests(query):

    assert MemoryContextResolver._has_past_reference(query) is False


@pytest.mark.parametrize(
    "query",
    [
        "We need a previous sales report template for a new project.",
        "Create a new report using last month's format.",
        "The previous system had a different architecture.",
        "Compare two new sales forecasting methods.",
        "Use the last available inventory dataset.",
    ],
)
def test_reference_detection_avoids_false_positives(query):

    assert MemoryContextResolver._has_past_reference(query) is False


@pytest.mark.parametrize(
    "query",
    [
        "Can we pick up where we left off with inventory?",
        "Let's continue what we were working on yesterday.",
        "I want to revisit our inventory cost analysis.",
        "Can you bring back the sales forecast from before?",
        "Let's build upon what we analyzed last time.",
    ],
)
def test_has_past_reference_detects_indirect_references(query):

    assert MemoryContextResolver._has_past_reference(query) is True


# --------------------------------------------------
# Resolution reason tests
# --------------------------------------------------

def test_resolved_decision_preserves_resolution_reason():

    reason = "The inventory workflow matches the user's reference."

    memory = create_memory(request_id="inventory-001")

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)],
        workflow_memories=[memory],
    )

    llm = FakeLLM(
        decision=MemoryResolutionDecision(
            status="resolved",
            selected_request_id="inventory-001",
            reason=reason,
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    context = resolver.resolve(
        "Continue the previous inventory analysis."
    )

    assert context.resolution_status == "resolved"
    assert context.resolution_reason == reason


def test_ambiguous_decision_preserves_resolution_reason():

    reason = "Two inventory workflows could match the request."

    memory_1 = create_memory(
        request_id="inventory-001",
        memory_type="final_summary",
    )

    memory_2 = create_memory(
        request_id="inventory-002",
        memory_type="final_summary",
    )

    retriever = FakeRetriever(
        candidates=[
            create_candidate(memory_1),
            create_candidate(memory_2),
        ]
    )

    llm = FakeLLM(
        decision=MemoryResolutionDecision(
            status="ambiguous",
            reason=reason,
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    context = resolver.resolve(
        "Continue the previous inventory analysis."
    )

    assert context.resolution_status == "ambiguous"
    assert context.resolution_reason == reason


def test_not_found_decision_preserves_resolution_reason():

    reason = "No historical workflow matches the request."

    memory = create_memory(
        request_id="inventory-001",
        memory_type="final_summary",
    )

    retriever = FakeRetriever(
        candidates=[create_candidate(memory)]
    )

    llm = FakeLLM(
        decision=MemoryResolutionDecision(
            status="not_found",
            reason=reason,
        )
    )

    resolver = MemoryContextResolver(
        llm=llm,
        retriever=retriever,
    )

    context = resolver.resolve(
        "Continue the previous inventory analysis."
    )

    assert context.resolution_status == "not_found"
    assert context.resolution_reason == reason


@pytest.mark.parametrize(
    "query",
    [
        "Analyze marketing campaign performance for last month.",
        "What were our sales last week?",
        "Show me yesterday's revenue.",
        "Analyze last month's profit margins.",
    ],
)
def test_has_past_reference_ignores_data_period_queries(query):
    assert MemoryContextResolver._has_past_reference(query) is False


@pytest.mark.parametrize(
    "query",
    [
        "كمّل على التحليل السابق للمخزون",
        "زي ما اتكلمنا قبل كده عن المبيعات",
        "ارجع لتقرير التسويق اللي فات",
    ],
)
def test_has_past_reference_detects_arabic_references(query):
    assert MemoryContextResolver._has_past_reference(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "حلل مبيعات الشهر اللي فات",
        "ما هي أرباح الأسبوع الماضي؟",
    ],
)
def test_has_past_reference_ignores_arabic_data_period_queries(query):
    assert MemoryContextResolver._has_past_reference(query) is False


def test_grouping_compacts_large_json_memory_content():
    import json

    huge_payload = {
        "summary": "Q4 net profit margin was 26.81%.",
        "status": "completed",
        "agent_name": "FinanceAgent",
        "metrics": {"big_table": ["x" * 200] * 250},
        "data": {"tool_calls": [{"result": "y" * 500}] * 20},
    }
    raw_content = json.dumps(huge_payload)
    assert len(raw_content) > 50000

    mem = BusinessMemory(
        memory_id="wf-big_dept",
        request_id="wf-big",
        memory_type="department_result",
        content=raw_content,
        user_query="Analyze Q4 finances.",
        objective="Check Q4 margin.",
        department="Finance",
        agent_name="FinanceAgent",
    )

    grouped = MemoryContextResolver._group_candidates_by_request_id(
        [create_candidate(mem)]
    )
    compacted_content = grouped[0]["memories"][0]["content"]
    assert len(compacted_content) <= 503
    assert "Q4 net profit margin was 26.81%." in compacted_content
    assert "big_table" not in compacted_content
    assert "tool_calls" not in compacted_content
