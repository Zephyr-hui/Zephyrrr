"""Pure approval-policy helpers shared by the Gradio application."""

from pathlib import PurePosixPath


TEST_SCRIPT_SUFFIXES = {
    ".py",
    ".m",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".js",
    ".ts",
    ".r",
    ".jl",
}


def protected_action_name(action: dict) -> str:
    """Return the stable tool name used for per-question approval."""

    return (
        action.get("name")
        or action.get("action")
        or "unknown_tool"
    )


def action_arguments(action: dict) -> dict:
    """Return normalized arguments from an approval action."""

    arguments = (
        action.get("arguments")
        or action.get("args")
        or {}
    )
    return arguments if isinstance(arguments, dict) else {}


def normalize_workspace_path(path: object) -> str:
    """Normalize relative paths for same-turn activity comparisons."""

    return str(path or "").strip().replace("\\", "/").casefold()


def is_same_turn_generated_test_delete(
    action: dict,
    pending: dict,
    activity_events: list[dict],
) -> bool:
    """Allow deletion only for a test script newly created this turn."""

    if protected_action_name(action) != "delete_file":
        return False

    target = normalize_workspace_path(
        action_arguments(action).get("path")
    )
    if (
        not target
        or PurePosixPath(target).suffix not in TEST_SCRIPT_SUFFIXES
    ):
        return False

    thread_id = pending.get("thread_id")

    return any(
        event.get("thread_id") == thread_id
        and event.get("tool") == "write_file"
        and event.get("status") == "completed"
        and event.get("generated_test_script") is True
        and normalize_workspace_path(event.get("path")) == target
        for event in activity_events
    )


def can_auto_approve_action(
    action: dict,
    pending: dict,
    activity_events: list[dict],
    approved_tools: set[str],
) -> bool:
    """Apply the per-turn cache while always excluding ordinary deletes."""

    if is_same_turn_generated_test_delete(
        action,
        pending,
        activity_events,
    ):
        return True

    name = protected_action_name(action)
    return name != "delete_file" and name in approved_tools
