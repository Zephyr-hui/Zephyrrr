"""Supervisor router for Zephyrrr's Research and Developer Agents."""

from __future__ import annotations

import asyncio
import argparse
import hashlib
import json
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from pyfiglet import Figlet

from multiAgent.core.checkpoint_recovery import (
    CheckpointRecoveryExhausted,
    ainvoke_with_checkpoint_recovery,
)
from multiAgent.core.model import create_llm
from multiAgent.core.persistence import (
    latest_recoverable_session,
    list_sessions,
    open_persistent_checkpointer,
    save_session,
)
from multiAgent.developer_agent import (
    configure_developer_checkpointer,
    run_developer_agent,
)
from multiAgent.prompts.supervisor_prompt import SUPERVISOR_PROMPT
from multiAgent.research_agent import (
    configure_research_checkpointer,
    run_research_agent,
)
from utils.approval_policy import action_arguments, protected_action_name
from utils.conversation_memory import (
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)
from utils.markdown_render import render_markdown


RouteName = Literal["research", "developer", "finish", "await_approval"]
TaskPhase = Literal[
    "routing",
    "research",
    "implementation",
    "verification",
    "done",
    "blocked",
]
ApprovalDecision = Literal["approve", "reject"]
ApprovalDecisionProvider = Callable[[dict[str, Any]], ApprovalDecision]

SUPERVISOR_RECURSION_LIMIT = 50
MAX_SUPERVISOR_STEPS = 8
MAX_RESEARCH_RUNS = 2
MAX_DEVELOPER_RUNS = 2
MAX_NO_PROGRESS_STREAK = 2
STATE_TEXT_LIMIT = 24_000
MAX_CONVERSATION_HISTORY_TURNS = 6
CONVERSATION_HISTORY_TEXT_LIMIT = 96_000

PDF_CONTENT_MARKERS = (
    ".pdf",
    "pdf",
    " pdf",
    "pdf ",
    "pdf文件",
    "pdf文档",
    "论文",
    "paper",
)
PDF_CONTENT_INTENTS = (
    "读取",
    "阅读",
    "总结",
    "摘要",
    "搜索",
    "查找",
    "检索",
    "提取",
    "分析",
    "解释",
    "公式",
    "算法",
    "根据",
    "按照",
    "实现",
    "read",
    "summarize",
    "summary",
    "search",
    "extract",
    "analyze",
    "explain",
    "equation",
    "algorithm",
    "implement",
    "according to",
)
PDF_SOURCE_CODE_MARKERS = (
    "read_pdf",
    "search_pdf",
    "pdf parser",
    "pdf解析器",
    "pdf工具",
)
SOURCE_CODE_FIX_INTENTS = (
    "修复",
    "报错",
    "bug",
    "debug",
    "fix",
    "修改函数",
    "修改代码",
    "测试失败",
    "test failure",
)
PDF_DEVELOPER_INTENTS = (
    "实现",
    "编写",
    "写代码",
    "生成代码",
    "修改代码",
    "保存到文件",
    "写入文件",
    "matlab",
    "python",
    "implement",
    "write code",
    "generate code",
    "save to file",
    "function",
    "script",
)

MEMORY_TARGET_MARKERS = (
    "记忆库",
    "长期记忆",
    "chromadb",
    "memory database",
)
MEMORY_WRITE_INTENTS = (
    "保存",
    "写入",
    "加入",
    "存入",
    "记住",
    "save",
    "store",
    "write",
    "add",
)
MEMORY_WRITE_PHRASES = (
    "remember this",
    "remember the above",
    "save to memory",
    "store in memory",
    "write to memory",
    "add to memory",
    "add_to_db",
)


class ResearchHandoff(BaseModel):
    """Compact, implementation-ready contract from Research to Developer."""

    objective: str
    summary: str = ""
    algorithm: str
    equations: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    parameters: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    implementation_notes: list[str] = Field(default_factory=list)
    verification_plan: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class SupervisorDecision(BaseModel):
    """One structured routing decision."""

    next_agent: Literal["research", "developer", "finish"]
    instruction: str = ""
    reason: str = ""
    final_response: str = ""
    missing_research_question: str = ""


class MultiAgentState(TypedDict, total=False):
    """Checkpointed state for one routed user task."""

    user_request: str
    turn_id: str
    research_thread_id: str
    developer_thread_id: str
    research_result: str
    research_handoff: dict[str, Any] | None
    developer_result: str
    next_agent: RouteName
    agent_instruction: str
    route_reason: str
    final_response: str
    route_history: list[str]
    phase: TaskPhase
    supervisor_steps: int
    research_runs: int
    developer_runs: int
    last_specialist: Literal["research", "developer"] | None
    result_fingerprints: list[str]
    no_progress_streak: int
    researched_questions: list[str]
    pending_research_question: str
    pending_approval: dict[str, Any] | None
    approval_decisions: list[dict[str, str]] | None
    approved_tools: list[str]
    conversation_history: list[dict[str, str]]


_supervisor_checkpointer: Any | None = None
_supervisor_graph: Any | None = None
_supervisor_router: Any | None = None
_handoff_formatter: Any | None = None


def _bounded(text: object, limit: int = STATE_TEXT_LIMIT) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit] + "\n...[truncated for Supervisor routing]"


def _normalized_conversation_history(
    value: object,
) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    history: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        user = str(item.get("user", "")).strip()
        assistant = str(item.get("assistant", "")).strip()
        if not user or not assistant:
            continue
        history.append(
            {
                "turn_id": str(item.get("turn_id", "")),
                "user": user,
                "assistant": assistant,
            }
        )
    return history[-MAX_CONVERSATION_HISTORY_TURNS:]


def _history_with_previous_turn(
    previous_state: object,
) -> list[dict[str, str]]:
    """Carry visible results forward without retaining task-local controls."""

    if not isinstance(previous_state, dict):
        return []
    history = _normalized_conversation_history(
        previous_state.get("conversation_history")
    )
    user = str(previous_state.get("user_request", "")).strip()
    assistant = str(previous_state.get("final_response", "")).strip()
    turn_id = str(previous_state.get("turn_id", ""))
    if user and assistant and not any(
        turn_id and item.get("turn_id") == turn_id for item in history
    ):
        history.append(
            {"turn_id": turn_id, "user": user, "assistant": assistant}
        )
    return history[-MAX_CONVERSATION_HISTORY_TURNS:]


def _render_conversation_history(state: MultiAgentState) -> str:
    history = _normalized_conversation_history(
        state.get("conversation_history")
    )
    if not history:
        return "No earlier visible turns."
    rendered = "\n\n".join(
        f"Turn {index}\nUser: {_bounded(item['user'], 8_000)}\n"
        f"Assistant: {_bounded(item['assistant'], 48_000)}"
        for index, item in enumerate(history, start=1)
    )
    return _bounded(rendered, CONVERSATION_HISTORY_TEXT_LIMIT)


def _message_content(message: Any) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def get_supervisor_router() -> Any:
    """Return the lazy structured-output routing model."""

    global _supervisor_router
    if _supervisor_router is None:
        _supervisor_router = create_llm(
            temperature=0.0,
            thinking="disabled",
        ).with_structured_output(SupervisorDecision)
    return _supervisor_router


def get_handoff_formatter() -> Any:
    """Return the lazy structured-output ResearchHandoff formatter."""

    global _handoff_formatter
    if _handoff_formatter is None:
        _handoff_formatter = create_llm(
            temperature=0.0,
            thinking="disabled",
        ).with_structured_output(ResearchHandoff)
    return _handoff_formatter


def parse_research_handoff(text: str) -> ResearchHandoff | None:
    """Parse direct or fenced JSON without spending another model call."""

    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end < start:
        return None

    try:
        return ResearchHandoff.model_validate_json(
            candidate[start:end + 1]
        )
    except Exception:
        return None


async def ensure_research_handoff(
    state: MultiAgentState,
) -> ResearchHandoff | None:
    """Return a validated compact handoff when research exists."""

    existing = state.get("research_handoff")
    if existing:
        return ResearchHandoff.model_validate(existing)

    research_result = state.get("research_result", "")
    if not research_result:
        return None

    parsed = parse_research_handoff(research_result)
    if parsed is not None:
        return parsed

    prompt = (
        "Convert the research result below into a concise ResearchHandoff for "
        "a Developer Agent. Preserve only supported facts. Do not invent "
        "equations, parameters, sources, or verification claims. Use the "
        "original user request as the objective context.\n\n"
        f"User request:\n{_bounded(state.get('user_request'))}\n\n"
        f"Research result:\n{_bounded(research_result, 48_000)}"
    )
    result = await get_handoff_formatter().ainvoke(
        [
            SystemMessage(
                content=(
                    "You convert research into a strict implementation handoff."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    return (
        result
        if isinstance(result, ResearchHandoff)
        else ResearchHandoff.model_validate(result)
    )


def _fallback_final_response(state: MultiAgentState) -> str:
    return (
        state.get("developer_result")
        or state.get("research_result")
        or "The task ended without a specialist result."
    )


def _guardrail_final_response(
    state: MultiAgentState,
    reason: str,
) -> str:
    """Return the best partial result while making an early stop explicit."""

    result = _fallback_final_response(state)
    return f"{result}\n\nSupervisor stopped further routing: {reason}"


def _normalize_question(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


def _progress_update(
    state: MultiAgentState,
    specialist: Literal["research", "developer"],
    result: str,
) -> dict[str, Any]:
    """Record whether a completed specialist call produced a new result."""

    normalized = " ".join(result.casefold().split())
    fingerprints = list(state.get("result_fingerprints", []))
    fingerprint = (
        hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if normalized
        else ""
    )
    made_progress = bool(fingerprint) and fingerprint not in fingerprints
    if made_progress:
        fingerprints.append(fingerprint)

    return {
        "last_specialist": specialist,
        "result_fingerprints": fingerprints,
        "no_progress_streak": (
            0
            if made_progress
            else int(state.get("no_progress_streak", 0)) + 1
        ),
    }


def should_route_pdf_content_to_research(
    state: MultiAgentState,
) -> bool:
    """Route unprocessed PDF-content work to the Agent that owns PDF tools."""

    if int(state.get("research_runs", 0)) > 0:
        return False

    request = str(state.get("user_request", "")).casefold()
    if not any(marker in request for marker in PDF_CONTENT_MARKERS):
        return False

    is_pdf_source_fix = (
        any(marker in request for marker in PDF_SOURCE_CODE_MARKERS)
        and any(intent in request for intent in SOURCE_CODE_FIX_INTENTS)
    )
    if is_pdf_source_fix:
        return False

    return any(intent in request for intent in PDF_CONTENT_INTENTS)


def should_finish_completed_pdf_content(
    state: MultiAgentState,
) -> bool:
    """Finish a pure PDF-content task after Research has produced its result."""

    if int(state.get("research_runs", 0)) < 1:
        return False
    if not state.get("research_result"):
        return False

    request = str(state.get("user_request", "")).casefold()
    is_pdf_content = (
        any(marker in request for marker in PDF_CONTENT_MARKERS)
        and any(intent in request for intent in PDF_CONTENT_INTENTS)
    )
    requires_developer = any(
        intent in request
        for intent in PDF_DEVELOPER_INTENTS
    )
    return is_pdf_content and not requires_developer


def is_memory_write_request(state: MultiAgentState) -> bool:
    request = str(state.get("user_request", "")).casefold()
    if any(phrase in request for phrase in MEMORY_WRITE_PHRASES):
        return True
    return (
        any(target in request for target in MEMORY_TARGET_MARKERS)
        and any(intent in request for intent in MEMORY_WRITE_INTENTS)
    )


def _supervisor_state_prompt(state: MultiAgentState) -> str:
    handoff = state.get("research_handoff")
    handoff_text = (
        json.dumps(handoff, ensure_ascii=False, indent=2)
        if handoff
        else "Not created"
    )
    return f"""
Route the current task from the checkpointed state.

User request:
{_bounded(state.get("user_request"))}

Recent visible conversation history (oldest to newest):
{_render_conversation_history(state)}

Research runs: {state.get("research_runs", 0)}
Research run limit: {MAX_RESEARCH_RUNS}
Research result:
{_bounded(state.get("research_result")) or "Not run"}

Validated ResearchHandoff:
{_bounded(handoff_text)}

Developer runs: {state.get("developer_runs", 0)}
Developer run limit: {MAX_DEVELOPER_RUNS}
Developer result:
{_bounded(state.get("developer_result")) or "Not run"}

Current phase: {state.get("phase", "routing")}
Last specialist: {state.get("last_specialist") or "None"}
Consecutive calls without a new result: {state.get("no_progress_streak", 0)}
Already researched questions:
{json.dumps(state.get("researched_questions", []), ensure_ascii=False)}

Route history:
{json.dumps(state.get("route_history", []), ensure_ascii=False)}

Choose exactly one next_agent. If choosing a specialist, instruction must state
only its remaining work. If choosing finish, final_response must directly answer
the user using completed results. When and only when routing from Developer back
to Research, missing_research_question must contain the precise unresolved
question that blocks further implementation.
"""


async def supervisor_node(state: MultiAgentState) -> dict[str, Any]:
    """Make one routing decision after START or any specialist completion."""

    history = list(state.get("route_history", []))
    steps = int(state.get("supervisor_steps", 0)) + 1

    if state.get("pending_approval") and not state.get("approval_decisions"):
        history.append("supervisor->await_approval")
        return {
            "next_agent": "await_approval",
            "route_reason": "Developer is waiting for a protected operation.",
            "route_history": history,
            "supervisor_steps": steps,
        }

    if state.get("pending_approval") and state.get("approval_decisions"):
        history.append("supervisor->developer(resume)")
        return {
            "next_agent": "developer",
            "agent_instruction": "Resume the approved Developer operation.",
            "route_reason": "Approval decisions are ready.",
            "route_history": history,
            "supervisor_steps": steps,
        }

    if int(state.get("no_progress_streak", 0)) >= MAX_NO_PROGRESS_STREAK:
        reason = "two consecutive specialist calls produced no new result"
        history.append("supervisor->finish(no_progress)")
        return {
            "next_agent": "finish",
            "phase": "blocked",
            "final_response": _guardrail_final_response(state, reason),
            "route_reason": reason,
            "route_history": history,
            "supervisor_steps": steps,
        }

    if should_finish_completed_pdf_content(state):
        history.append("supervisor->finish(pdf_content_complete)")
        return {
            "next_agent": "finish",
            "phase": "done",
            "final_response": state["research_result"],
            "route_reason": (
                "Research completed the requested PDF content task; no "
                "Developer capability is required."
            ),
            "route_history": history,
            "supervisor_steps": steps,
        }

    if (
        is_memory_write_request(state)
        and int(state.get("research_runs", 0)) > 0
        and state.get("research_result")
    ):
        history.append("supervisor->finish(memory_write_complete)")
        return {
            "next_agent": "finish",
            "phase": "done",
            "final_response": state["research_result"],
            "route_reason": "Research completed the explicit memory write.",
            "route_history": history,
            "supervisor_steps": steps,
        }

    if (
        is_memory_write_request(state)
        and int(state.get("research_runs", 0)) == 0
    ):
        history.append("supervisor->research(memory_write)")
        return {
            "next_agent": "research",
            "phase": "research",
            "agent_instruction": (
                "The user explicitly requested a durable-memory write. "
                "Resolve references such as 'above' from the recent visible "
                "conversation below, then call add_to_db exactly once with "
                "the requested substantive content. Do not store only the "
                "instruction to remember it.\n\nRecent conversation:\n"
                + _render_conversation_history(state)
            ),
            "route_reason": "Research owns the durable-memory tools.",
            "route_history": history,
            "supervisor_steps": steps,
        }

    if should_route_pdf_content_to_research(state):
        history.append("supervisor->research(pdf_capability)")
        research_question = str(state.get("user_request", "")).strip()
        return {
            "next_agent": "research",
            "phase": "research",
            "agent_instruction": (
                "Use search_pdf and read_pdf to inspect the relevant local PDF "
                "content. Answer the requested reading, extraction, analysis, "
                "or summary task. If implementation is requested, prepare the "
                "ResearchHandoff fields for later Supervisor routing."
            ),
            "route_reason": (
                "Research owns local PDF search and reading capabilities."
            ),
            "route_history": history,
            "supervisor_steps": steps,
            "researched_questions": [research_question],
            "pending_research_question": research_question,
        }

    if steps > MAX_SUPERVISOR_STEPS:
        history.append("supervisor->finish(step_limit)")
        return {
            "next_agent": "finish",
            "phase": "blocked",
            "final_response": _fallback_final_response(state),
            "route_reason": "Supervisor routing step limit reached.",
            "route_history": history,
            "supervisor_steps": steps,
        }

    result = await get_supervisor_router().ainvoke(
        [
            SystemMessage(content=SUPERVISOR_PROMPT),
            HumanMessage(content=_supervisor_state_prompt(state)),
        ]
    )
    decision = (
        result
        if isinstance(result, SupervisorDecision)
        else SupervisorDecision.model_validate(result)
    )

    if decision.next_agent == "research":
        research_runs = int(state.get("research_runs", 0))
        if research_runs >= MAX_RESEARCH_RUNS:
            reason = "Research Agent run limit reached"
            history.append("supervisor->finish(research_run_limit)")
            return {
                "next_agent": "finish",
                "phase": "blocked",
                "final_response": _guardrail_final_response(state, reason),
                "route_reason": reason,
                "route_history": history,
                "supervisor_steps": steps,
            }

        question = decision.missing_research_question.strip()
        if research_runs == 0:
            question = question or decision.instruction.strip()
            question = question or str(state.get("user_request", "")).strip()
        elif state.get("last_specialist") != "developer" or not question:
            reason = (
                "Repeated Research routing requires a precise unresolved "
                "question from the latest Developer result"
            )
            history.append("supervisor->finish(research_question_required)")
            return {
                "next_agent": "finish",
                "phase": "blocked",
                "final_response": _guardrail_final_response(state, reason),
                "route_reason": reason,
                "route_history": history,
                "supervisor_steps": steps,
            }

        researched = list(state.get("researched_questions", []))
        normalized = _normalize_question(question)
        if normalized in {
            _normalize_question(item) for item in researched
        }:
            reason = "The requested research question was already investigated"
            history.append("supervisor->finish(duplicate_research_question)")
            return {
                "next_agent": "finish",
                "phase": "blocked",
                "final_response": _guardrail_final_response(state, reason),
                "route_reason": reason,
                "route_history": history,
                "supervisor_steps": steps,
            }

        researched.append(question)
        research_instruction = decision.instruction.strip()
        if research_runs > 0:
            research_instruction = (
                f"{research_instruction}\n\n"
                f"Unresolved implementation-blocking question:\n{question}"
            ).strip()
        history.append("supervisor->research")
        return {
            "next_agent": "research",
            "phase": "research",
            "agent_instruction": research_instruction,
            "route_reason": decision.reason,
            "route_history": history,
            "supervisor_steps": steps,
            "researched_questions": researched,
            "pending_research_question": question,
        }

    if decision.next_agent == "developer":
        developer_runs = int(state.get("developer_runs", 0))
        if developer_runs >= MAX_DEVELOPER_RUNS:
            reason = "Developer Agent run limit reached"
            history.append("supervisor->finish(developer_run_limit)")
            return {
                "next_agent": "finish",
                "phase": "blocked",
                "final_response": _guardrail_final_response(state, reason),
                "route_reason": reason,
                "route_history": history,
                "supervisor_steps": steps,
            }

        history.append("supervisor->developer")
        return {
            "next_agent": "developer",
            "phase": (
                "implementation" if developer_runs == 0 else "verification"
            ),
            "agent_instruction": decision.instruction,
            "route_reason": decision.reason,
            "route_history": history,
            "supervisor_steps": steps,
            "pending_research_question": "",
        }

    history.append("supervisor->finish")
    update: dict[str, Any] = {
        "next_agent": "finish",
        "phase": "done",
        "agent_instruction": decision.instruction,
        "route_reason": decision.reason,
        "route_history": history,
        "supervisor_steps": steps,
    }
    update["final_response"] = (
        decision.final_response.strip()
        or _fallback_final_response(state)
    )
    return update


async def research_node(state: MultiAgentState) -> dict[str, Any]:
    """Execute Research once, then hand control only to Supervisor."""

    instruction = state.get("agent_instruction") or state["user_request"]
    prompt = (
        "You are working under a Supervisor. Complete only this research "
        f"assignment:\n{instruction}\n\n"
        f"Original user request:\n{state['user_request']}\n\n"
        "Return focused findings. If implementation may follow, organize the "
        "result using the ResearchHandoff fields defined in your system prompt."
    )
    messages = await run_research_agent(
        {"messages": [HumanMessage(content=prompt)]},
        state["research_thread_id"],
        tags=["multi-agent", "supervisor", "research"],
    )
    result = _message_content(messages[-1]) if messages else ""
    parsed = parse_research_handoff(result)
    return {
        "research_result": result,
        "research_handoff": (
            parsed.model_dump() if parsed is not None else None
        ),
        "research_runs": int(state.get("research_runs", 0)) + 1,
        "next_agent": "finish",
        "agent_instruction": "",
        "pending_research_question": "",
        **_progress_update(state, "research", result),
    }


def _developer_prompt(
    state: MultiAgentState,
    handoff: ResearchHandoff | None,
) -> str:
    sections = [
        "You are working under a Supervisor. Complete only the assigned "
        "development work.",
        f"Supervisor instruction:\n{state.get('agent_instruction', '')}",
        f"Original user request:\n{state.get('user_request', '')}",
    ]
    if handoff is not None:
        sections.append(
            "Validated ResearchHandoff:\n"
            + handoff.model_dump_json(indent=2)
        )
    if state.get("developer_result"):
        sections.append(
            "Previous Developer result (do not repeat completed work):\n"
            + _bounded(state["developer_result"])
        )
    return "\n\n".join(sections)


async def developer_node(state: MultiAgentState) -> dict[str, Any]:
    """Execute or resume Developer once, then return only to Supervisor."""

    existing_handoff = state.get("research_handoff")
    handoff = (
        ResearchHandoff.model_validate(existing_handoff)
        if existing_handoff
        else None
    )
    if state.get("pending_approval") and state.get("approval_decisions"):
        agent_input: Any = Command(
            resume={"decisions": state["approval_decisions"]}
        )
    else:
        handoff = await ensure_research_handoff(state)
        agent_input = {
            "messages": [
                HumanMessage(
                    content=_developer_prompt(state, handoff)
                )
            ]
        }

    messages, interrupt = await run_developer_agent(
        agent_input,
        state["developer_thread_id"],
        tags=["multi-agent", "supervisor", "developer"],
        turn_id=state["turn_id"],
    )

    if interrupt:
        return {
            "pending_approval": interrupt,
            "approval_decisions": None,
            "next_agent": "await_approval",
        }

    result = _message_content(messages[-1]) if messages else ""
    return {
        "developer_result": result,
        "research_handoff": (
            handoff.model_dump() if handoff is not None else None
        ),
        "developer_runs": int(state.get("developer_runs", 0)) + 1,
        "pending_approval": None,
        "approval_decisions": None,
        "next_agent": "finish",
        "agent_instruction": "",
        **_progress_update(state, "developer", result),
    }


def route_from_supervisor(state: MultiAgentState) -> RouteName:
    """Return the route chosen only by the Supervisor node."""

    return state.get("next_agent", "finish")


def create_supervisor_graph(
    *,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the router graph with no Research↔Developer direct edge."""

    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("research", research_node)
    builder.add_node("developer", developer_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "research": "research",
            "developer": "developer",
            "finish": END,
            "await_approval": END,
        },
    )
    builder.add_edge("research", "supervisor")
    builder.add_edge("developer", "supervisor")

    return builder.compile(checkpointer=checkpointer)


def configure_supervisor_checkpointer(checkpointer: Any | None) -> None:
    """Configure one persistent saver for Supervisor and both child graphs."""

    global _supervisor_graph, _supervisor_checkpointer
    _supervisor_graph = None
    _supervisor_checkpointer = checkpointer
    configure_research_checkpointer(checkpointer)
    configure_developer_checkpointer(checkpointer)


def get_supervisor_graph() -> Any:
    """Return the process-wide checkpointed Supervisor graph."""

    global _supervisor_graph
    if _supervisor_graph is None:
        if _supervisor_checkpointer is None:
            raise RuntimeError(
                "Supervisor requires a persistent checkpointer."
            )
        _supervisor_graph = create_supervisor_graph(
            checkpointer=_supervisor_checkpointer,
        )
    return _supervisor_graph


def make_config(thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": SUPERVISOR_RECURSION_LIMIT,
        "tags": ["multi-agent", "supervisor"],
    }


def new_task_state(
    user_request: str,
    conversation_thread_id: str,
    *,
    conversation_history: list[dict[str, str]] | None = None,
) -> MultiAgentState:
    """Reset task-local state while keeping conversation-level child threads."""

    return {
        "user_request": user_request,
        "turn_id": str(uuid.uuid4()),
        "research_thread_id": f"{conversation_thread_id}:research",
        "developer_thread_id": f"{conversation_thread_id}:developer",
        "research_result": "",
        "research_handoff": None,
        "developer_result": "",
        "next_agent": "finish",
        "agent_instruction": "",
        "route_reason": "",
        "final_response": "",
        "route_history": [],
        "phase": "routing",
        "supervisor_steps": 0,
        "research_runs": 0,
        "developer_runs": 0,
        "last_specialist": None,
        "result_fingerprints": [],
        "no_progress_streak": 0,
        "researched_questions": [],
        "pending_research_question": "",
        "pending_approval": None,
        "approval_decisions": None,
        "approved_tools": [],
        "conversation_history": _normalized_conversation_history(
            conversation_history
        ),
    }


async def run_supervisor(
    user_request: str,
    conversation_thread_id: str,
) -> MultiAgentState:
    """Run a new user task until completion or Developer approval is needed."""

    graph = get_supervisor_graph()
    config = make_config(conversation_thread_id)
    snapshot = await graph.aget_state(config)
    conversation_history = _history_with_previous_turn(
        snapshot.values if snapshot.values else {}
    )
    result = await ainvoke_with_checkpoint_recovery(
        graph,
        new_task_state(
            user_request,
            conversation_thread_id,
            conversation_history=conversation_history,
        ),
        config=config,
    )
    return MultiAgentState(**result)


async def get_supervisor_state(
    conversation_thread_id: str,
) -> MultiAgentState:
    snapshot = await get_supervisor_graph().aget_state(
        make_config(conversation_thread_id)
    )
    return MultiAgentState(**snapshot.values)


def approval_decisions_for_state(
    state: MultiAgentState,
    decision_provider: ApprovalDecisionProvider,
) -> tuple[list[dict[str, str]], list[str]]:
    """Build decisions with per-turn caching; every delete remains uncached."""

    pending = state.get("pending_approval") or {}
    approved = set(state.get("approved_tools", []))
    decisions: list[dict[str, str]] = []

    for action in pending.get("action_requests", []):
        tool_name = protected_action_name(action)
        if tool_name in approved and tool_name != "delete_file":
            decision: ApprovalDecision = "approve"
        else:
            decision = decision_provider(action)

        if decision == "approve":
            decisions.append({"type": "approve"})
            if tool_name != "delete_file":
                approved.add(tool_name)
        else:
            decisions.append(
                {
                    "type": "reject",
                    "message": (
                        "User rejected this protected tool operation. "
                        "Do not retry it unless explicitly requested."
                    ),
                }
            )

    return decisions, sorted(approved)


async def resume_supervisor(
    conversation_thread_id: str,
    decisions: list[dict[str, str]],
    *,
    approved_tools: list[str] | None = None,
) -> MultiAgentState:
    """Resume a task through Supervisor after an approval decision."""

    current = await get_supervisor_state(conversation_thread_id)
    if not current.get("pending_approval"):
        raise RuntimeError("Supervisor has no pending Developer approval.")

    update: dict[str, Any] = {
        "approval_decisions": decisions,
    }
    if approved_tools is not None:
        update["approved_tools"] = approved_tools

    graph = get_supervisor_graph()
    result = await ainvoke_with_checkpoint_recovery(
        graph,
        update,
        config=make_config(conversation_thread_id),
    )
    return MultiAgentState(**result)


async def resolve_supervisor_approvals(
    state: MultiAgentState,
    conversation_thread_id: str,
    decision_provider: ApprovalDecisionProvider,
) -> MultiAgentState:
    """Resolve consecutive Developer interrupts, always via Supervisor."""

    while state.get("pending_approval"):
        decisions, approved_tools = approval_decisions_for_state(
            state,
            decision_provider,
        )
        state = await resume_supervisor(
            conversation_thread_id,
            decisions,
            approved_tools=approved_tools,
        )
    return state


def render_answer(content: Any) -> None:
    text = content if isinstance(content, str) else str(content)
    try:
        print()
        render_markdown(text, title="Zephyrrr Multi-Agent")
    except Exception:
        print("\nZephyrrr Multi-Agent | Answer:\n")
        print(text)


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or recover the persistent Zephyrrr multi-Agent CLI."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--new",
        action="store_true",
        help="Start a new persistent conversation (the default).",
    )
    selection.add_argument(
        "--resume",
        metavar="THREAD_ID",
        help="Open a known conversation and recover unfinished work.",
    )
    selection.add_argument(
        "--resume-latest",
        action="store_true",
        help="Recover the most recently updated unfinished conversation.",
    )
    selection.add_argument(
        "--list-sessions",
        action="store_true",
        help="List recently persisted conversation IDs and exit.",
    )
    return parser.parse_args(argv)


async def _print_persisted_sessions() -> None:
    sessions = await list_sessions(limit=30)
    if not sessions:
        print("No persistent multi-Agent conversations were found.")
        return
    print("Thread ID | Status | Phase | Updated")
    for session in sessions:
        print(
            f"{session['conversation_thread_id']} | "
            f"{session['status']} | "
            f"{session['current_phase'] or '-'} | "
            f"{session['updated_at']}"
        )


async def recover_persisted_task(
    conversation_thread_id: str,
    decision_provider: ApprovalDecisionProvider,
) -> MultiAgentState | None:
    """Resume an unfinished Supervisor task without replaying user input."""

    graph = get_supervisor_graph()
    config = make_config(conversation_thread_id)
    snapshot = await graph.aget_state(config)
    if not snapshot.values:
        return None

    state = MultiAgentState(**snapshot.values)
    if state.get("pending_approval"):
        await save_session(
            conversation_thread_id,
            status="awaiting_approval",
            current_phase=str(state.get("phase", "")),
            last_user_request=str(state.get("user_request", "")),
        )
        return await resolve_supervisor_approvals(
            state,
            conversation_thread_id,
            decision_provider,
        )

    if not snapshot.next:
        return None

    result = await ainvoke_with_checkpoint_recovery(
        graph,
        None,
        config=config,
    )
    state = MultiAgentState(**result)
    if state.get("pending_approval"):
        await save_session(
            conversation_thread_id,
            status="awaiting_approval",
            current_phase=str(state.get("phase", "")),
            last_user_request=str(state.get("user_request", "")),
        )
        state = await resolve_supervisor_approvals(
            state,
            conversation_thread_id,
            decision_provider,
        )
    return state


async def _run_cli(
    conversation_thread_id: str,
    *,
    recover_on_start: bool,
) -> None:
    """Run one CLI session after its persistent saver is configured."""

    print(Figlet(font="standard").renderText("Supervisor"))
    conversation_memory_state = new_conversation_memory_state()

    def flush_memory_tail() -> None:
        nonlocal conversation_memory_state
        conversation_memory_state, saved = flush_conversation_memory(
            conversation_memory_state,
            reason="session_end",
        )
        if saved:
            print("Multi-Agent conversation memory saved to ChromaDB.")

    def prompt_for_decision(action: dict[str, Any]) -> ApprovalDecision:
        tool_name = protected_action_name(action)
        target = action_arguments(action).get("path") or "Not specified"
        print(
            "\nDeveloper operation requires approval"
            f"\nTool: {tool_name}"
            f"\nTarget: {target}"
        )
        choice = input("Approve this operation? [y/N]: ").strip().lower()
        return "approve" if choice == "y" else "reject"

    print(f"Persistent conversation_thread_id: {conversation_thread_id}")

    if recover_on_start:
        print("Checking for unfinished checkpointed work...")
        try:
            recovered = await recover_persisted_task(
                conversation_thread_id,
                prompt_for_decision,
            )
        except CheckpointRecoveryExhausted as error:
            await save_session(
                conversation_thread_id,
                status="failed_recoverable",
                last_error=str(error),
            )
            print(
                "Recovery is still blocked by the LLM connection. "
                "The checkpoint remains on disk. Retry later with:\n"
                "python -m multiAgent.supervisor --resume "
                f"{conversation_thread_id}"
            )
            return

        if recovered is not None:
            recovered_request = str(recovered.get("user_request", ""))
            recovered_final = (
                recovered.get("final_response")
                or _fallback_final_response(recovered)
            )
            print("Recovered unfinished task from its latest checkpoint.")
            render_answer(recovered_final)
            conversation_memory_state, _ = record_conversation_exchange(
                conversation_memory_state,
                recovered_request,
                recovered_final,
            )
            await save_session(
                conversation_thread_id,
                status="idle",
                current_phase=str(recovered.get("phase", "done")),
                last_user_request=recovered_request,
            )
        else:
            print("No unfinished task was found; conversation history is ready.")

    print(
        "\nSupervisor is ready."
        "\nType 'exit' or 'quit' to end the conversation.\n"
    )

    while True:
        try:
            user_request = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            flush_memory_tail()
            await save_session(
                conversation_thread_id,
                status="closed",
            )
            print("Conversation ended.")
            break

        if not user_request:
            continue
        if user_request.lower() in {"exit", "quit"}:
            flush_memory_tail()
            await save_session(
                conversation_thread_id,
                status="closed",
            )
            print("Conversation ended.")
            break

        started_at = time.perf_counter()
        print("\nSupervisor | Routing task...\n")
        await save_session(
            conversation_thread_id,
            status="running",
            current_phase="routing",
            last_user_request=user_request,
        )
        try:
            state = await run_supervisor(
                user_request,
                conversation_thread_id,
            )
            if state.get("pending_approval"):
                await save_session(
                    conversation_thread_id,
                    status="awaiting_approval",
                    current_phase=str(state.get("phase", "")),
                    last_user_request=user_request,
                )
            state = await resolve_supervisor_approvals(
                state,
                conversation_thread_id,
                prompt_for_decision,
            )
        except GraphRecursionError:
            await save_session(
                conversation_thread_id,
                status="failed_recoverable",
                last_user_request=user_request,
                last_error="Supervisor recursion limit reached",
            )
            print("Supervisor recursion limit reached; checkpoint saved to disk.")
            break
        except CheckpointRecoveryExhausted as error:
            await save_session(
                conversation_thread_id,
                status="failed_recoverable",
                last_user_request=user_request,
                last_error=str(error),
            )
            print(
                "LLM recovery attempts were exhausted; checkpoint saved.\n"
                "Resume later with:\n"
                "python -m multiAgent.supervisor --resume "
                f"{conversation_thread_id}"
            )
            break
        except KeyboardInterrupt:
            await save_session(
                conversation_thread_id,
                status="failed_recoverable",
                last_user_request=user_request,
                last_error="Interrupted by user",
            )
            print("\nCurrent task interrupted; checkpoint saved to disk.")
            break
        except Exception as error:
            await save_session(
                conversation_thread_id,
                status="failed_nonrecoverable",
                last_user_request=user_request,
                last_error=f"{type(error).__name__}: {error}",
            )
            flush_memory_tail()
            raise

        elapsed = time.perf_counter() - started_at
        final = state.get("final_response") or _fallback_final_response(state)
        print(f"\nSupervisor | Completed ({elapsed:.1f}s).")
        render_answer(final)
        await save_session(
            conversation_thread_id,
            status="idle",
            current_phase=str(state.get("phase", "done")),
            last_user_request=user_request,
        )

        conversation_memory_state, saved = record_conversation_exchange(
            conversation_memory_state,
            user_request,
            final,
        )
        if saved:
            print("Multi-Agent memory checkpoint saved to ChromaDB.")


async def main(argv: Sequence[str] | None = None) -> None:
    """Open persistent storage, then create or recover a CLI conversation."""

    args = _parse_cli_args(argv)
    if args.list_sessions:
        await _print_persisted_sessions()
        return

    recover_on_start = bool(args.resume or args.resume_latest)
    if args.resume:
        conversation_thread_id = str(args.resume)
    elif args.resume_latest:
        session = await latest_recoverable_session()
        if session is None:
            print("No unfinished persistent conversation was found.")
            return
        conversation_thread_id = session["conversation_thread_id"]
    else:
        conversation_thread_id = str(uuid.uuid4())
        await save_session(
            conversation_thread_id,
            status="idle",
            current_phase="routing",
        )

    async with open_persistent_checkpointer() as checkpointer:
        configure_supervisor_checkpointer(checkpointer)
        try:
            await _run_cli(
                conversation_thread_id,
                recover_on_start=recover_on_start,
            )
        finally:
            configure_supervisor_checkpointer(None)


if __name__ == "__main__":
    asyncio.run(main())
