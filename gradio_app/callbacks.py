import json
import os
import uuid

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import gradio as gr

from typing import cast as type_cast

from langchain.agents.middleware.types import InputAgentState
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
)
from langchain_core.runnables import RunnableConfig

from langgraph.types import Command

from utils.approval_policy import (
    action_arguments,
    can_auto_approve_action,
    is_same_turn_generated_test_delete,
    protected_action_name,
)
from utils.script_cleanup import cleanup_generated_test_scripts
from utils.conversation_memory import (
    ensure_conversation_memory_state,
    flush_conversation_memory,
    new_conversation_memory_state,
    record_conversation_exchange,
)


RECURSION_LIMIT = 1000


# ============================================================
# Helpers
# ============================================================

def new_conversation_thread_state(
    conversation_thread_id: str | None = None,
) -> dict[str, str]:
    """Create the LangGraph thread state for one complete chat window."""

    return {
        "conversation_thread_id": (
            conversation_thread_id or str(uuid.uuid4())
        )
    }


def ensure_conversation_thread_state(
    state: dict | None,
) -> dict[str, str]:
    """Return a valid, defensive conversation-thread state."""

    if not state or not state.get("conversation_thread_id"):
        return new_conversation_thread_state()
    return {
        "conversation_thread_id": str(state["conversation_thread_id"])
    }

def _get_agent_graph():
    """Resolve the shared Agent lazily to avoid an import cycle."""

    from agent import agent

    return agent


def make_config(
    thread_id: str,
    tags: list[str] | None = None,
) -> RunnableConfig:
    """
    Create the LangGraph config for one Agent run.

    The same thread_id must be reused when resuming
    a Human-in-the-Loop interrupt.
    """

    return RunnableConfig(
        tags=tags or ["gradio", "local"],
        recursion_limit=RECURSION_LIMIT,

        configurable={
            "thread_id": thread_id,
        },
    )


def get_checkpoint_messages(
    config: RunnableConfig,
) -> list[AnyMessage]:
    """
    Read the latest Agent message state from the
    LangGraph checkpoint.
    """

    snapshot = _get_agent_graph().get_state(config)

    messages = snapshot.values.get(
        "messages",
        []
    )

    return type_cast(
        list[AnyMessage],
        messages,
    )


def format_approval(
    pending: dict,
) -> str:
    """
    Render the current pending Tool Call as Markdown.
    """

    if not pending:
        return ""

    actions = pending["actions"]
    index = pending["index"]

    action = actions[index]

    name = (
        action.get("name")
        or action.get("action")
        or "unknown_tool"
    )

    arguments = (
        action.get("arguments")
        or action.get("args")
        or {}
    )

    target = (
        arguments.get("path")
        or arguments.get("filename")
        or arguments.get("file")
        or "Not specified"
    )

    return f"""
### Tool operation requires approval

**Tool:** `{name}`  
**Target:** `{target}`
"""


def create_pending_approval(
    thread_id: str,
    interrupt: dict,
    approved_tools: list[str] | None = None,
    conversation_user_message: str = "",
    *,
    turn_id: str | None = None,
) -> dict:
    """Create approval state scoped to one user question/thread."""

    return {
        "thread_id": thread_id,
        "turn_id": turn_id or thread_id,
        "actions": interrupt.get(
            "action_requests",
            [],
        ),
        "decisions": [],
        "index": 0,
        "approved_tools": list(
            approved_tools or []
        ),
        "conversation_user_message": conversation_user_message,
    }


def approve_cached_actions(
    pending: dict,
    activity_events: list[dict],
) -> bool:
    """
    Auto-approve consecutive pending calls whose tool was already
    approved for this question.

    Returns True when every action in the current interrupt has a
    decision and the Agent can resume immediately.
    """

    actions = pending.get("actions", [])
    decisions = list(
        pending.get("decisions", [])
    )
    approved_tools = set(
        pending.get("approved_tools", [])
    )
    index = pending.get("index", 0)

    while index < len(actions):
        action = actions[index]

        auto_approved = can_auto_approve_action(
            action,
            pending,
            activity_events,
            approved_tools,
        )

        # delete_file is intentionally never covered by the per-question
        # tool cache. Only a newly created test script can bypass approval.
        if not auto_approved:
            break

        decisions.append(
            {
                "type": "approve",
            }
        )
        mark_activity_decision(
            pending,
            index,
            "approve",
            activity_events,
        )
        index += 1

    pending["decisions"] = decisions
    pending["index"] = index

    return index >= len(actions)


def display_user_message(
    message: str,
    ui_history: list,
    pending: dict | None,
):
    """Immediately display a submitted user message in the chat."""

    submitted_message = message.strip()

    if not submitted_message or pending:
        return (
            ui_history,
            gr.update(),
            "",
        )

    updated_history = list(ui_history)
    updated_history.append(
        {
            "role": "user",
            "content": submitted_message,
        }
    )

    return (
        updated_history,
        "",
        submitted_message,
    )


def send_message(
    message: str,
    ui_history: list,
    agent_history: list[AnyMessage],
    pending: dict | None,
    activity_events: list[dict],
    conversation_memory_state: dict | None,
    conversation_thread_state: dict | None,
):

    conversation_memory_state = ensure_conversation_memory_state(
        conversation_memory_state
    )
    conversation_thread_state = ensure_conversation_thread_state(
        conversation_thread_state
    )

    activity_events = [
        dict(event)
        for event in (activity_events or [])
    ]

    # A protected operation must be resolved before another Agent run.
    if pending:

        return (
            ui_history,
            agent_history,
            pending,
            activity_events,
            render_activity(activity_events),
            format_approval(pending),
            gr.update(visible=True),
            gr.update(visible=True),
            conversation_memory_state,
            conversation_thread_state,
            gr.update(),
        )

    if not message.strip():

        return (
            ui_history,
            agent_history,
            pending,
            activity_events,
            render_activity(activity_events),
            "",
            gr.update(visible=False),
            gr.update(visible=False),
            conversation_memory_state,
            conversation_thread_state,
            gr.update(),
        )

    # The checkpoint thread belongs to the complete chat window. Since it
    # already contains prior messages, append only this turn's new input.
    current_messages: list[AnyMessage] = [
        HumanMessage(content=message)
    ]
    thread_id = conversation_thread_state["conversation_thread_id"]
    turn_id = str(uuid.uuid4())

    agent_input: InputAgentState = {
        "messages": current_messages
    }

    try:

        latest_messages, interrupt, activity_events = (
            run_agent(
                agent_input,
                thread_id,
                activity_events,
                turn_id=turn_id,
            )
        )

    except Exception as e:

        ui_history.append(
            {
                "role": "assistant",
                "content": (
                    f"Agent error: {e}"
                ),
            }
        )

        return (
            ui_history,
            agent_history,
            None,
            activity_events,
            render_activity(activity_events),
            "",
            gr.update(visible=False),
            gr.update(visible=False),
            conversation_memory_state,
            conversation_thread_state,
            "",
        )

    # ========================================================
    # Agent paused for approval
    # ========================================================

    if interrupt:

        pending = create_pending_approval(
            thread_id,
            interrupt,
            conversation_user_message=message,
            turn_id=turn_id,
        )

        current_action = (
            pending["actions"][0]
            if pending.get("actions")
            else {}
        )

        if is_same_turn_generated_test_delete(
            current_action,
            pending,
            activity_events,
        ):
            decision_result = handle_decision(
                "approve",
                ui_history,
                latest_messages,
                pending,
                activity_events,
                conversation_memory_state,
                conversation_thread_state,
            )
            return (*decision_result, "")

        return (
            ui_history,
            latest_messages,
            pending,
            activity_events,
            render_activity(activity_events),
            format_approval(pending),
            gr.update(visible=True),
            gr.update(visible=True),
            conversation_memory_state,
            conversation_thread_state,
            "",
        )

    # ========================================================
    # Normal completion
    # ========================================================

    cleanup_generated_test_scripts(
        turn_id,
        activity_events,
    )

    if latest_messages:

        final = latest_messages[-1].content

        if not isinstance(final, str):
            final = str(final)

        ui_history.append(
            {
                "role": "assistant",
                "content": final,
            }
        )
        conversation_memory_state, _ = record_conversation_exchange(
            conversation_memory_state,
            message,
            final,
        )

    return (
        ui_history,
        latest_messages,
        None,
        activity_events,
        render_activity(activity_events),
        "",
        gr.update(visible=False),
        gr.update(visible=False),
        conversation_memory_state,
        conversation_thread_state,
        "",
    )

def record_approval_decision(
    pending: dict,
    decision_type: str,
    activity_events: list[dict],
) -> None:
    """Record one decision using the shared per-turn cache policy."""

    decisions = list(pending.get("decisions", []))
    current_index = pending["index"]
    current_action = pending["actions"][current_index]
    approved_tools = set(pending.get("approved_tools", []))

    if decision_type == "approve":
        # delete_file must be approved every time unless the policy identifies
        # a same-turn generated test script.
        if protected_action_name(current_action) != "delete_file":
            approved_tools.add(
                protected_action_name(current_action)
            )
        decisions.append({"type": "approve"})
    else:
        decisions.append(
            {
                "type": "reject",
                "message": (
                    "User rejected this protected tool operation. "
                    "Do not retry the same operation unless the user "
                    "explicitly requests it."
                ),
            }
        )

    pending["decisions"] = decisions
    pending["approved_tools"] = sorted(approved_tools)
    mark_activity_decision(
        pending,
        current_index,
        decision_type,
        activity_events,
    )
    pending["index"] = current_index + 1


def handle_decision(
    decision_type: str,
    ui_history: list,
    agent_history: list[AnyMessage],
    pending: dict | None,
    activity_events: list[dict],
    conversation_memory_state: dict | None,
    conversation_thread_state: dict | None,
):

    conversation_memory_state = ensure_conversation_memory_state(
        conversation_memory_state
    )
    conversation_thread_state = ensure_conversation_thread_state(
        conversation_thread_state
    )

    activity_events = [
        dict(event)
        for event in (activity_events or [])
    ]

    if not pending:

        return (
            ui_history,
            agent_history,
            None,
            activity_events,
            render_activity(activity_events),
            "",
            gr.update(visible=False),
            gr.update(visible=False),
            conversation_memory_state,
            conversation_thread_state,
        )

    pending = dict(pending)

    record_approval_decision(
        pending,
        decision_type,
        activity_events,
    )

    all_actions_decided = approve_cached_actions(
        pending,
        activity_events,
    )

    if not all_actions_decided:

        return (
            ui_history,
            agent_history,
            pending,
            activity_events,
            render_activity(activity_events),
            format_approval(pending),
            gr.update(visible=True),
            gr.update(visible=True),
            conversation_memory_state,
            conversation_thread_state,
        )

    # --------------------------------------------------------
    # All pending actions have decisions.
    # Resume the paused Agent.
    # --------------------------------------------------------

    thread_id = pending["thread_id"]
    turn_id = pending["turn_id"]

    try:

        while True:
            resume_command = Command(
                resume={
                    "decisions": pending["decisions"],
                }
            )

            mark_approved_as_running(
                activity_events,
                turn_id,
            )

            latest_messages, interrupt, activity_events = (
                run_agent(
                    resume_command,
                    thread_id,
                    activity_events,
                    turn_id=turn_id,
                )
            )

            if not interrupt:
                break

            new_pending = create_pending_approval(
                thread_id,
                interrupt,
                pending.get("approved_tools", []),
                pending.get("conversation_user_message", ""),
                turn_id=turn_id,
            )

            all_actions_decided = approve_cached_actions(
                new_pending,
                activity_events,
            )

            if not all_actions_decided:
                return (
                    ui_history,
                    latest_messages,
                    new_pending,
                    activity_events,
                    render_activity(activity_events),
                    format_approval(new_pending),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    conversation_memory_state,
                    conversation_thread_state,
                )

            # Every action in this new interrupt is covered by the
            # per-question approval cache, so resume without showing
            # another approval prompt.
            pending = new_pending

    except Exception as e:

        ui_history = list(
            ui_history
        )

        ui_history.append(
            {
                "role": "assistant",
                "content": (
                    f"Agent error while "
                    f"resuming: {e}"
                ),
            }
        )

        return (
            ui_history,
            agent_history,
            None,
            activity_events,
            render_activity(activity_events),
            "",
            gr.update(visible=False),
            gr.update(visible=False),
            conversation_memory_state,
            conversation_thread_state,
        )

    # ========================================================
    # Agent finished
    # ========================================================

    ui_history = list(
        ui_history
    )

    cleanup_generated_test_scripts(
        turn_id,
        activity_events,
    )

    if latest_messages:

        final = latest_messages[-1].content

        if not isinstance(final, str):
            final = str(final)

        ui_history.append(
            {
                "role": "assistant",
                "content": final,
            }
        )
        user_message = pending.get(
            "conversation_user_message",
            "",
        )
        if user_message:
            conversation_memory_state, _ = record_conversation_exchange(
                conversation_memory_state,
                user_message,
                final,
            )

    return (
        ui_history,
        latest_messages,
        None,
        activity_events,
        render_activity(activity_events),
        "",
        gr.update(visible=False),
        gr.update(visible=False),
        conversation_memory_state,
        conversation_thread_state,
    )

def approve_action(
    ui_history,
    agent_history,
    pending,
    activity_events,
    conversation_memory_state,
    conversation_thread_state,
):

    return handle_decision(
        "approve",
        ui_history,
        agent_history,
        pending,
        activity_events,
        conversation_memory_state,
        conversation_thread_state,
    )


def reject_action(
    ui_history,
    agent_history,
    pending,
    activity_events,
    conversation_memory_state,
    conversation_thread_state,
):

    return handle_decision(
        "reject",
        ui_history,
        agent_history,
        pending,
        activity_events,
        conversation_memory_state,
        conversation_thread_state,
    )

def clear_all(
    conversation_memory_state: dict | None,
    conversation_thread_state: dict | None,
):
    flushed_state, saved = flush_conversation_memory(
        conversation_memory_state,
        reason="session_end",
    )
    memory_notice = "_No tool activity yet._"
    if flushed_state.get("pending_messages") and not saved:
        memory_notice = (
            "_Conversation cleared, but its memory tail could not be saved: "
            f"{flushed_state.get('last_error', 'unknown error')}._"
        )

    next_memory_state = (
        flushed_state
        if flushed_state.get("pending_messages") and not saved
        else new_conversation_memory_state()
    )

    return (
        [],
        [],
        None,
        [],
        memory_notice,
        "",
        gr.update(visible=False),
        gr.update(visible=False),
        next_memory_state,
        new_conversation_thread_state(),
        "",
    )


def save_conversation_memory_on_session_close(
    conversation_memory_state: dict | None,
) -> None:
    """Flush the unsaved tail when Gradio disposes a browser session."""

    flushed_state, saved = flush_conversation_memory(
        conversation_memory_state,
        reason="session_end",
    )
    if flushed_state.get("pending_messages") and not saved:
        print(
            "Conversation memory tail could not be saved on session close: "
            f"{flushed_state.get('last_error', 'unknown error')}"
        )

def render_activity(
    events: list[dict]
) -> str:

    if not events:
        return "_No tool activity yet._"

    status_icons = {
        "requested": "○",
        "waiting": "◷",
        "approved": "●",
        "running": "▶",
        "completed": "✓",
        "failed": "✗",
        "rejected": "⊘",
    }

    lines = []

    # Keep the panel readable during long conversations.
    visible_events = events[-20:]

    if len(events) > len(visible_events):
        lines.append(
            f"_Showing the latest {len(visible_events)} of "
            f"{len(events)} tool activities._"
        )

    for event in visible_events:

        status = event.get(
            "status",
            "requested"
        )

        icon = status_icons.get(
            status,
            "•"
        )

        tool = event.get(
            "tool",
            "unknown"
        )

        detail = event.get(
            "detail",
            ""
        )

        result = event.get(
            "result",
            ""
        )

        lines.append(
            f"### {icon} `{tool}`"
        )

        if detail:
            lines.append(
                f"{detail}"
            )

        lines.append(
            f"**Status:** {status}"
        )

        if result:

            # 閬垮厤 MATLAB / Python 杈撳嚭鎶婃暣涓〉闈㈡拺鐖?
            if len(result) > 1000:
                result = (
                    result[:1000]
                    + "\n..."
                )

            lines.append(
                f"```text\n{result}\n```"
            )

        lines.append("---")

    return "\n\n".join(lines)

def register_tool_calls(
    message,
    events: list[dict],
    thread_id: str,
    turn_id: str,
):
    if isinstance(message, dict):
        tool_calls = message.get("tool_calls")
    else:
        tool_calls = getattr(
            message,
            "tool_calls",
            None
        )

    if not tool_calls:
        return

    existing_ids = {
        event["id"]
        for event in events
    }

    for call in tool_calls:

        call_id = call.get("id")

        if not call_id:
            continue

        # 闃叉 stream 涓噸澶嶅姞鍏ュ悓涓€涓?Tool Call
        if call_id in existing_ids:
            continue

        name = call.get(
            "name",
            "unknown"
        )

        args = call.get(
            "args",
            {}
        )

        # 缁欏父鐢?Tool 鎻愬彇涓€涓瘮杈冨ソ鐪嬬殑 detail
        detail = ""

        if isinstance(args, dict):

            path = args.get("path")

            if path:
                detail = str(path)

            elif args:
                detail = json.dumps(
                    args,
                    ensure_ascii=False,
                )

        if len(detail) > 300:
            detail = detail[:300] + "..."

        events.append(
            {
                "id": call_id,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "tool": name,
                "status": "requested",
                "detail": detail,
                "path": (
                    args.get("path", "")
                    if isinstance(args, dict)
                    else ""
                ),
                "args": args,
                "result": "",
            }
        )

def register_tool_result(
    message,
    events: list[dict],
):
    if isinstance(message, dict):
        tool_call_id = message.get(
            "tool_call_id"
        )
        content = message.get(
            "content",
            ""
        )
    else:
        tool_call_id = getattr(
            message,
            "tool_call_id",
            None
        )
        content = getattr(
            message,
            "content",
            ""
        )

    if not tool_call_id:
        return

    if not isinstance(content, str):
        content = str(content)

    normalized_content = content.lower()

    rejected = "user rejected this protected tool operation" in normalized_content
    failed = (
        normalized_content.startswith("error")
        or "traceback" in normalized_content
        or "exit code: 1" in normalized_content
        or "timed out" in normalized_content
    )

    for event in reversed(events):

        if event["id"] == tool_call_id:

            event["status"] = (
                "rejected" if rejected else "failed" if failed else "completed"
            )

            if event["tool"] == "write_file":
                event["generated_test_script"] = (
                    event["status"] == "completed"
                    and content.startswith(
                        "Successfully created file:"
                    )
                    and "Temporary test script: yes" in content
                )

            # read_file 鐨勫畬鏁翠唬鐮佷竴鑸病蹇呰鏄剧ず
            if event["tool"] in {
                "run_python",
                "run_matlab",
            }:
                event["result"] = content

            break


def process_activity_message(
    message,
    events: list[dict],
    thread_id: str,
    turn_id: str,
):
    """Update the activity log from one streamed message."""

    register_tool_calls(
        message,
        events,
        thread_id,
        turn_id,
    )
    register_tool_result(
        message,
        events,
    )


def mark_activity_decision(
    pending: dict,
    action_index: int,
    decision_type: str,
    events: list[dict],
):
    """Reflect one approval decision in the matching activity row."""

    actions = pending.get("actions", [])

    if action_index >= len(actions):
        return

    action = actions[action_index]
    name = (
        action.get("name")
        or action.get("action")
    )
    turn_id = pending.get("turn_id")

    for event in events:
        if (
            event.get("turn_id") == turn_id
            and event.get("tool") == name
            and event.get("status") == "waiting"
        ):
            event["status"] = (
                "approved"
                if decision_type == "approve"
                else "rejected"
            )
            break


def mark_approved_as_running(
    events: list[dict],
    turn_id: str | None = None,
):
    """Mark approved calls as running immediately before resume."""

    for event in events:
        if (
            event.get("status") == "approved"
            and (turn_id is None or event.get("turn_id") == turn_id)
        ):
            event["status"] = "running"

def run_agent(
    agent_input: InputAgentState | Command,
    thread_id: str,
    activity_events: list[dict],
    *,
    turn_id: str | None = None,
    tags: list[str] | None = None,
) -> tuple[list[AnyMessage], dict | None, list[dict]]:

    turn_id = turn_id or thread_id

    config = make_config(
        thread_id,
        tags,
    )

    interrupt_value = None

    for chunk in _get_agent_graph().stream(
        agent_input,
        config=config,
        stream_mode="updates",
        version="v2",
    ):

        if chunk["type"] != "updates":
            continue

        data = chunk["data"]

        # --------------------------------------------
        # 鎹曡幏鎵€鏈?LangChain Message
        # --------------------------------------------

        for node_update in data.values():

            if not isinstance(
                node_update,
                dict
            ):
                continue

            messages = node_update.get(
                "messages",
                []
            )

            if not isinstance(
                messages,
                list
            ):
                messages = [messages]

            for message in messages:

                process_activity_message(
                    message,
                    activity_events,
                    thread_id,
                    turn_id,
                )

        # --------------------------------------------
        # Human-in-the-loop
        # --------------------------------------------

        if "__interrupt__" in data:

            interrupts = data[
                "__interrupt__"
            ]

            if interrupts:

                interrupt_value = (
                    interrupts[0].value
                )

                mark_waiting_for_approval(
                    interrupt_value,
                    activity_events,
                    thread_id,
                    turn_id,
                )

    messages = get_checkpoint_messages(
        config
    )

    return (
        messages,
        interrupt_value,
        activity_events,
    )

def mark_waiting_for_approval(
    interrupt: dict,
    events: list[dict],
    thread_id: str,
    turn_id: str,
):

    actions = interrupt.get(
        "action_requests",
        []
    )

    for action in actions:

        name = (
            action.get("name")
            or action.get("action")
        )

        matched = False

        # 鎵惧埌鏈€杩戝悓鍚嶄笖灏氭湭瀹屾垚鐨?Tool
        for event in reversed(events):

            if (
                event.get("turn_id") == turn_id
                and event["tool"] == name
                and event["status"]
                == "requested"
            ):
                event["status"] = "waiting"
                matched = True
                break

        # Some stream/provider combinations expose only the interrupt.
        # Create a fallback row so protected calls never disappear from
        # the activity panel.
        if not matched:
            arguments = (
                action.get("arguments")
                or action.get("args")
                or {}
            )

            detail = json.dumps(
                arguments,
                ensure_ascii=False,
            )

            if len(detail) > 300:
                detail = detail[:300] + "..."

            events.append(
                {
                    "id": (
                        action.get("id")
                        or f"approval-{uuid.uuid4()}"
                    ),
                    "thread_id": thread_id,
                    "turn_id": turn_id,
                    "tool": name or "unknown",
                    "status": "waiting",
                    "detail": detail,
                    "path": arguments.get("path", ""),
                    "args": arguments,
                    "result": "",
                }
            )
