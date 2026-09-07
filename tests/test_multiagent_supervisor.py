import asyncio
import json

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from multiAgent import supervisor


HANDOFF = {
    "objective": "Implement algorithm A",
    "summary": "Use the verified formulation.",
    "algorithm": "Initialize, update, then stop on tolerance.",
    "equations": ["x_(k+1) = f(x_k)"],
    "inputs": ["signal"],
    "outputs": ["modes"],
    "parameters": ["tolerance"],
    "constraints": ["Keep inputs immutable"],
    "implementation_notes": ["Use vectorized operations"],
    "verification_plan": ["Compare against a fixed fixture"],
    "sources": ["Paper A, DOI: example"],
    "open_questions": [],
}


class DecisionSequence:
    def __init__(self, *decisions):
        self.decisions = list(decisions)

    async def ainvoke(self, messages):
        return self.decisions.pop(0)


def test_research_handoff_parses_fenced_json():
    text = "```json\n" + json.dumps(HANDOFF) + "\n```"

    parsed = supervisor.parse_research_handoff(text)

    assert parsed is not None
    assert parsed.objective == "Implement algorithm A"
    assert parsed.equations == ["x_(k+1) = f(x_k)"]


def test_graph_has_no_direct_specialist_edges():
    graph = supervisor.create_supervisor_graph()
    edges = {
        (edge.source, edge.target)
        for edge in graph.get_graph().edges
    }

    assert ("research", "supervisor") in edges
    assert ("developer", "supervisor") in edges
    assert ("research", "developer") not in edges
    assert ("developer", "research") not in edges


def test_persistent_cli_arguments_are_mutually_exclusive():
    resume = supervisor._parse_cli_args(["--resume", "thread-123"])
    latest = supervisor._parse_cli_args(["--resume-latest"])
    new = supervisor._parse_cli_args([])

    assert resume.resume == "thread-123"
    assert latest.resume_latest is True
    assert new.resume is None
    assert new.resume_latest is False


def test_previous_visible_turn_is_carried_without_task_local_state():
    previous = supervisor.new_task_state("Summarize paper.pdf", "conversation")
    previous.update(
        {
            "final_response": "The verified summary.",
            "research_runs": 2,
            "approved_tools": ["write_file"],
        }
    )

    history = supervisor._history_with_previous_turn(previous)
    current = supervisor.new_task_state(
        "将上述内容写入记忆库",
        "conversation",
        conversation_history=history,
    )

    assert current["conversation_history"][-1]["assistant"] == (
        "The verified summary."
    )
    assert current["research_runs"] == 0
    assert current["approved_tools"] == []
    assert "The verified summary." in supervisor._supervisor_state_prompt(current)


def test_run_supervisor_loads_previous_turn_from_checkpoint(monkeypatch):
    previous = supervisor.new_task_state("First question", "conversation")
    previous["final_response"] = "First answer"
    captured = {}

    class FakeGraph:
        async def aget_state(self, config):
            return type("Snapshot", (), {"values": previous})()

        async def ainvoke(self, graph_input, *, config):
            captured["input"] = graph_input
            return graph_input

    monkeypatch.setattr(supervisor, "get_supervisor_graph", lambda: FakeGraph())

    result = asyncio.run(
        supervisor.run_supervisor("Use the above", "conversation")
    )

    assert captured["input"]["conversation_history"][-1]["user"] == (
        "First question"
    )
    assert result["conversation_history"][-1]["assistant"] == "First answer"


def test_explicit_memory_write_routes_to_research_with_prior_content(
    monkeypatch,
):
    class UnexpectedRouter:
        async def ainvoke(self, messages):
            raise AssertionError("Memory route should bypass the LLM router")

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: UnexpectedRouter(),
    )
    state = supervisor.new_task_state(
        "将上述内容写入记忆库",
        "conversation",
        conversation_history=[
            {
                "turn_id": "previous-turn",
                "user": "Summarize the paper",
                "assistant": "A verified VME summary",
            }
        ],
    )

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "research"
    assert result["route_history"] == [
        "supervisor->research(memory_write)"
    ]
    assert "add_to_db exactly once" in result["agent_instruction"]
    assert "A verified VME summary" in result["agent_instruction"]


def test_completed_memory_write_finishes_without_router(monkeypatch):
    class UnexpectedRouter:
        async def ainvoke(self, messages):
            raise AssertionError("Completed memory write should finish directly")

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: UnexpectedRouter(),
    )
    state = supervisor.new_task_state("save to memory", "conversation")
    state["research_runs"] = 1
    state["research_result"] = "Memory saved successfully."

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "finish"
    assert result["final_response"] == "Memory saved successfully."
    assert result["route_history"] == [
        "supervisor->finish(memory_write_complete)"
    ]


def test_memory_query_is_not_misclassified_as_memory_write():
    state = supervisor.new_task_state(
        "请查询记忆库中有关 VME 的内容",
        "conversation",
    )

    assert supervisor.is_memory_write_request(state) is False


def test_local_pdf_summary_routes_to_research_without_llm(monkeypatch):
    class UnexpectedRouter:
        async def ainvoke(self, messages):
            raise AssertionError("PDF capability route should bypass the LLM")

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: UnexpectedRouter(),
    )
    state = supervisor.new_task_state(
        "请读取并总结工作区 article/paper.pdf 的内容",
        "conversation",
    )

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "research"
    assert result["route_history"] == [
        "supervisor->research(pdf_capability)"
    ]
    assert "search_pdf" in result["agent_instruction"]


def test_pdf_implementation_researches_only_before_first_handoff():
    state = supervisor.new_task_state(
        "按照 paper.pdf 的算法实现 MATLAB 函数",
        "conversation",
    )

    assert supervisor.should_route_pdf_content_to_research(state) is True

    state["research_runs"] = 1
    assert supervisor.should_route_pdf_content_to_research(state) is False
    state["research_result"] = "Algorithm findings"
    assert supervisor.should_finish_completed_pdf_content(state) is False


def test_completed_pdf_summary_finishes_without_developer_or_llm(monkeypatch):
    class UnexpectedRouter:
        async def ainvoke(self, messages):
            raise AssertionError("Completed PDF summary should finish directly")

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: UnexpectedRouter(),
    )
    state = supervisor.new_task_state(
        "总结工作区中的 report.pdf",
        "conversation",
    )
    state["research_runs"] = 1
    state["research_result"] = "PDF summary"

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "finish"
    assert result["final_response"] == "PDF summary"
    assert result["route_history"] == [
        "supervisor->finish(pdf_content_complete)"
    ]


def test_fixing_read_pdf_source_routes_as_code_task():
    state = supervisor.new_task_state(
        "请修复 read_pdf 函数的报错并运行测试",
        "conversation",
    )

    assert supervisor.should_route_pdf_content_to_research(state) is False


def test_repeated_research_requires_developer_blocking_question(monkeypatch):
    router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="research",
            instruction="Research the theory again.",
            reason="More research may help.",
        )
    )
    monkeypatch.setattr(supervisor, "get_supervisor_router", lambda: router)
    state = supervisor.new_task_state("Implement algorithm A", "conversation")
    state.update(
        {
            "research_runs": 1,
            "last_specialist": "developer",
            "research_result": "Initial research",
            "developer_result": "Implementation is blocked",
            "researched_questions": ["What is algorithm A?"],
        }
    )

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "finish"
    assert result["phase"] == "blocked"
    assert result["route_history"][-1] == (
        "supervisor->finish(research_question_required)"
    )


def test_new_developer_blocking_question_can_return_to_research(monkeypatch):
    question = "Which stopping tolerance is required by algorithm A?"
    router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="research",
            instruction="Resolve the missing stopping rule only.",
            reason="Developer cannot verify convergence without it.",
            missing_research_question=question,
        )
    )
    monkeypatch.setattr(supervisor, "get_supervisor_router", lambda: router)
    state = supervisor.new_task_state("Implement algorithm A", "conversation")
    state.update(
        {
            "research_runs": 1,
            "last_specialist": "developer",
            "researched_questions": ["What is algorithm A?"],
        }
    )

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "research"
    assert result["phase"] == "research"
    assert result["pending_research_question"] == question
    assert result["researched_questions"][-1] == question
    assert question in result["agent_instruction"]


def test_duplicate_research_question_is_not_routed_again(monkeypatch):
    question = "Which stopping tolerance is required by algorithm A?"
    router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="research",
            instruction="Research the stopping rule.",
            reason="Developer requested it.",
            missing_research_question=f"  {question.upper()}  ",
        )
    )
    monkeypatch.setattr(supervisor, "get_supervisor_router", lambda: router)
    state = supervisor.new_task_state("Implement algorithm A", "conversation")
    state.update(
        {
            "research_runs": 1,
            "last_specialist": "developer",
            "researched_questions": [question],
        }
    )

    result = asyncio.run(supervisor.supervisor_node(state))

    assert result["next_agent"] == "finish"
    assert result["route_history"][-1] == (
        "supervisor->finish(duplicate_research_question)"
    )


def test_specialist_run_limits_override_router(monkeypatch):
    research_router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="research",
            instruction="Research once more.",
            missing_research_question="A new unresolved detail",
        )
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: research_router,
    )
    research_state = supervisor.new_task_state("Task", "conversation")
    research_state.update(
        {
            "research_runs": supervisor.MAX_RESEARCH_RUNS,
            "last_specialist": "developer",
        }
    )

    research_result = asyncio.run(
        supervisor.supervisor_node(research_state)
    )
    assert research_result["next_agent"] == "finish"
    assert research_result["route_history"][-1] == (
        "supervisor->finish(research_run_limit)"
    )

    developer_router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="developer",
            instruction="Try implementation again.",
        )
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: developer_router,
    )
    developer_state = supervisor.new_task_state("Task", "conversation")
    developer_state["developer_runs"] = supervisor.MAX_DEVELOPER_RUNS

    developer_result = asyncio.run(
        supervisor.supervisor_node(developer_state)
    )
    assert developer_result["next_agent"] == "finish"
    assert developer_result["route_history"][-1] == (
        "supervisor->finish(developer_run_limit)"
    )


def test_developer_routes_follow_implementation_then_verification(monkeypatch):
    first_router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="developer",
            instruction="Implement the change.",
        )
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: first_router,
    )
    state = supervisor.new_task_state("Implement A", "conversation")
    first = asyncio.run(supervisor.supervisor_node(state))
    assert first["phase"] == "implementation"

    second_router = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="developer",
            instruction="Verify the completed change.",
        )
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: second_router,
    )
    state["developer_runs"] = 1
    state["last_specialist"] = "developer"
    second = asyncio.run(supervisor.supervisor_node(state))
    assert second["phase"] == "verification"


def test_two_consecutive_duplicate_results_stop_before_router(monkeypatch):
    class UnexpectedRouter:
        async def ainvoke(self, messages):
            raise AssertionError("No-progress guard should bypass the LLM")

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: UnexpectedRouter(),
    )
    state = supervisor.new_task_state("Task", "conversation")
    first = supervisor._progress_update(state, "research", "same result")
    state.update(first)
    duplicate_one = supervisor._progress_update(
        state,
        "developer",
        "same result",
    )
    state.update(duplicate_one)
    duplicate_two = supervisor._progress_update(
        state,
        "research",
        "same result",
    )
    state.update(duplicate_two)

    result = asyncio.run(supervisor.supervisor_node(state))

    assert state["no_progress_streak"] == 2
    assert result["next_agent"] == "finish"
    assert result["phase"] == "blocked"
    assert result["route_history"][-1] == "supervisor->finish(no_progress)"


def test_developer_receives_validated_handoff(monkeypatch):
    captured = {}

    async def fake_run(agent_input, thread_id, *, tags=None, turn_id=None):
        assert turn_id
        captured["prompt"] = agent_input["messages"][0].content
        return [AIMessage(content="implementation complete")], None

    monkeypatch.setattr(supervisor, "run_developer_agent", fake_run)
    state = supervisor.new_task_state("Implement A", "conversation")
    state.update(
        {
            "agent_instruction": "Implement the researched algorithm.",
            "research_handoff": HANDOFF,
        }
    )

    result = asyncio.run(supervisor.developer_node(state))

    assert "Validated ResearchHandoff" in captured["prompt"]
    assert '"equations"' in captured["prompt"]
    assert "x_(k+1) = f(x_k)" in captured["prompt"]
    assert result["developer_result"] == "implementation complete"
    assert result["research_handoff"] == HANDOFF


def test_narrative_research_is_formatted_before_developer(monkeypatch):
    class FakeFormatter:
        async def ainvoke(self, messages):
            return supervisor.ResearchHandoff.model_validate(HANDOFF)

    captured = {}

    async def fake_run(agent_input, thread_id, *, tags=None, turn_id=None):
        assert turn_id
        captured["prompt"] = agent_input["messages"][0].content
        return [AIMessage(content="implemented")], None

    monkeypatch.setattr(
        supervisor,
        "get_handoff_formatter",
        lambda: FakeFormatter(),
    )
    monkeypatch.setattr(supervisor, "run_developer_agent", fake_run)
    state = supervisor.new_task_state("Implement A", "conversation")
    state.update(
        {
            "agent_instruction": "Implement the research result.",
            "research_result": "A long narrative research report.",
        }
    )

    result = asyncio.run(supervisor.developer_node(state))

    assert '"algorithm"' in captured["prompt"]
    assert "A long narrative research report" not in captured["prompt"]
    assert result["research_handoff"] == HANDOFF


def test_research_returns_to_supervisor_before_finish(monkeypatch):
    decisions = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="research",
            instruction="Find the verified algorithm.",
            reason="Research is required.",
        ),
        supervisor.SupervisorDecision(
            next_agent="finish",
            reason="Research answered the request.",
            final_response="Verified research answer.",
        ),
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: decisions,
    )
    async def fake_research(agent_input, thread_id, tags=None):
        return [AIMessage(content="Research findings")]

    monkeypatch.setattr(
        supervisor,
        "run_research_agent",
        fake_research,
    )
    graph = supervisor.create_supervisor_graph(
        checkpointer=InMemorySaver()
    )

    result = asyncio.run(
        graph.ainvoke(
            supervisor.new_task_state("Research A", "conversation"),
            config=supervisor.make_config("conversation"),
        )
    )

    assert result["route_history"] == [
        "supervisor->research",
        "supervisor->finish",
    ]
    assert result["research_runs"] == 1
    assert result["developer_runs"] == 0
    assert result["final_response"] == "Verified research answer."


def test_developer_approval_resumes_only_through_supervisor(monkeypatch):
    decisions = DecisionSequence(
        supervisor.SupervisorDecision(
            next_agent="developer",
            instruction="Modify target.py.",
            reason="Implementation is required.",
        ),
        supervisor.SupervisorDecision(
            next_agent="finish",
            reason="Implementation completed.",
            final_response="Developer completed the change.",
        ),
    )
    monkeypatch.setattr(
        supervisor,
        "get_supervisor_router",
        lambda: decisions,
    )

    async def fake_developer(
        agent_input, thread_id, *, tags=None, turn_id=None
    ):
        assert turn_id
        if isinstance(agent_input, Command):
            return [AIMessage(content="Developer result")], None
        return (
            [AIMessage(content="Waiting for approval")],
            {
                "action_requests": [
                    {
                        "name": "write_file",
                        "arguments": {"path": "target.py"},
                    }
                ]
            },
        )

    monkeypatch.setattr(
        supervisor,
        "run_developer_agent",
        fake_developer,
    )
    graph = supervisor.create_supervisor_graph(
        checkpointer=InMemorySaver()
    )
    config = supervisor.make_config("conversation")

    paused = asyncio.run(
        graph.ainvoke(
            supervisor.new_task_state("Modify target.py", "conversation"),
            config=config,
        )
    )
    assert paused["next_agent"] == "await_approval"
    assert paused["route_history"] == [
        "supervisor->developer",
        "supervisor->await_approval",
    ]

    completed = asyncio.run(
        graph.ainvoke(
            {"approval_decisions": [{"type": "approve"}]},
            config=config,
        )
    )

    assert completed["route_history"] == [
        "supervisor->developer",
        "supervisor->await_approval",
        "supervisor->developer(resume)",
        "supervisor->finish",
    ]
    assert completed["developer_runs"] == 1
    assert completed["pending_approval"] is None
    assert completed["final_response"] == "Developer completed the change."


def test_supervisor_approval_cache_never_caches_delete():
    state = supervisor.new_task_state("Change scripts", "conversation")
    state["pending_approval"] = {
        "action_requests": [
            {"name": "write_file", "arguments": {"path": "a.py"}},
            {"name": "write_file", "arguments": {"path": "b.py"}},
            {"name": "delete_file", "arguments": {"path": "a.py"}},
            {"name": "delete_file", "arguments": {"path": "b.py"}},
        ]
    }
    requested = []

    def approve(action):
        requested.append(action["name"])
        return "approve"

    decisions, approved = supervisor.approval_decisions_for_state(
        state,
        approve,
    )

    assert len(decisions) == 4
    assert requested == ["write_file", "delete_file", "delete_file"]
    assert approved == ["write_file"]
