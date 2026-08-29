"""Run one deterministic basic evaluation against MCP/mcp_agent.py."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = Path(__file__).resolve().parent / ".runs"
MARKER = "MCP_BASIC_EVAL_MARKER_7F3A"
REQUIRED_TOOLS = {
    "mcp_list_files",
    "mcp_search_text",
    "mcp_read_file",
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the basic MCP Agent read-file smoke evaluation.",
    )
    parser.add_argument(
        "--keep-run",
        action="store_true",
        help="Keep the isolated workspace after the evaluation.",
    )
    return parser.parse_args()


def tool_names_from_messages(messages: list[Any]) -> list[str]:
    """Collect LangChain tool-call names from the returned message trace."""

    names: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if isinstance(call, dict) and call.get("name"):
                names.append(str(call["name"]))
    return names


async def run_basic_eval(keep_run: bool = False) -> bool:
    """Verify MCP discovery, one real file read, and the final answer."""

    run_directory = (
        RUNS_ROOT / f"mcp_basic__{uuid.uuid4().hex[:8]}"
    ).resolve()
    workspace = run_directory / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "mcp_smoke.txt").write_text(
        f"The fixed verification value is {MARKER}.\n",
        encoding="utf-8",
    )

    previous_workspace = os.environ.get("AGENT_WORKSPACE")
    os.environ["AGENT_WORKSPACE"] = str(workspace)

    passed = False
    try:
        # Import after AGENT_WORKSPACE is set so the spawned MCP server inherits
        # the isolated evaluation workspace.
        from MCP.mcp_agent import create_mcp_agent

        agent, tools = await create_mcp_agent(temperature=0.0)
        loaded_tools = {tool.name for tool in tools}
        missing_tools = sorted(REQUIRED_TOOLS - loaded_tools)

        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Use mcp_read_file to read mcp_smoke.txt. "
                            "Then reply with only the verification value "
                            "contained in that file."
                        ),
                    }
                ]
            }
        )
        messages = list(result.get("messages", []))
        called_tools = tool_names_from_messages(messages)
        final_answer = (
            str(messages[-1].content).strip()
            if messages
            else ""
        )

        checks = {
            "required MCP tools loaded": not missing_tools,
            "mcp_read_file called": "mcp_read_file" in called_tools,
            "marker returned": MARKER in final_answer,
        }
        passed = all(checks.values())

        print("MCP Agent basic evaluation")
        print(f"Workspace: {workspace}")
        print(f"Loaded tools: {', '.join(sorted(loaded_tools))}")
        print(f"Called tools: {', '.join(called_tools) or '(none)'}")
        print(f"Final answer: {final_answer or '(empty)'}")
        for name, success in checks.items():
            print(f"[{'PASS' if success else 'FAIL'}] {name}")
        print(f"Result: {'PASSED' if passed else 'FAILED'}")
        return passed
    finally:
        if previous_workspace is None:
            os.environ.pop("AGENT_WORKSPACE", None)
        else:
            os.environ["AGENT_WORKSPACE"] = previous_workspace

        if passed and not keep_run:
            shutil.rmtree(run_directory, ignore_errors=True)
        else:
            print(f"Run workspace kept at: {run_directory}")


def main() -> int:
    args = parse_args()
    try:
        passed = asyncio.run(run_basic_eval(args.keep_run))
    except Exception as exc:
        print(f"MCP Agent evaluation error: {exc}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
