"""Deterministic end-of-turn cleanup for model-generated test scripts."""

import uuid

from tools.file_tools import delete_file
from utils.approval_policy import normalize_workspace_path


def cleanup_generated_test_scripts(
    turn_id: str,
    activity_events: list[dict],
) -> None:
    """Remove temporary scripts left behind after an Agent turn."""

    deleted_paths = {
        normalize_workspace_path(event.get("path"))
        for event in activity_events
        if event.get("turn_id") == turn_id
        and event.get("tool") == "delete_file"
        and event.get("status") == "completed"
    }

    candidate_paths: dict[str, str] = {}
    for event in activity_events:
        if (
            event.get("turn_id") == turn_id
            and event.get("tool") == "write_file"
            and event.get("status") == "completed"
            and event.get("generated_test_script") is True
        ):
            original_path = str(event.get("path") or "")
            normalized_path = normalize_workspace_path(original_path)
            if normalized_path:
                candidate_paths[normalized_path] = original_path

    for normalized_path, original_path in candidate_paths.items():
        if normalized_path in deleted_paths:
            continue

        result = str(delete_file.invoke({"path": original_path}))

        # The model may have removed the file through another route. Missing
        # files already satisfy cleanup and do not need a noisy activity row.
        if "does not exist" in result:
            continue

        activity_events.append(
            {
                "id": f"cleanup-{uuid.uuid4()}",
                "thread_id": next(
                    (
                        event.get("thread_id")
                        for event in activity_events
                        if event.get("turn_id") == turn_id
                    ),
                    None,
                ),
                "turn_id": turn_id,
                "tool": "delete_file",
                "status": (
                    "failed"
                    if result.startswith("Error:")
                    else "completed"
                ),
                "detail": original_path,
                "path": original_path,
                "args": {"path": original_path},
                "result": result,
            }
        )
