"""Run repeatable, headless evaluations against the Agent defined in agent.py."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVA_ROOT = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = EVA_ROOT / "cases.json"
RUNS_ROOT = EVA_ROOT / ".runs"
RESULTS_ROOT = EVA_ROOT / "results"
VALID_TIERS = {"basic", "composite", "stress"}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run basic/composite/stress evaluations without Gradio.",
    )
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--tier", action="append", choices=sorted(VALID_TIERS))
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--label", default="working-tree")
    parser.add_argument("--include-expensive", action="store_true")
    parser.add_argument("--keep-runs", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--validate", action="store_true")
    return parser.parse_args()


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported cases schema_version")
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")
    validate_cases(cases)
    return cases


def validate_cases(cases: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for index, case in enumerate(cases):
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"cases[{index}].id must be a non-empty string")
        if case_id in seen:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen.add(case_id)

        if case.get("tier") not in VALID_TIERS:
            raise ValueError(f"{case_id}: invalid tier")
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"{case_id}: prompt is required")
        if not isinstance(case.get("expected"), dict):
            raise ValueError(f"{case_id}: expected must be an object")

        approval = case.get("approval", {})
        if approval.get("default", "approve") not in {"approve", "reject"}:
            raise ValueError(f"{case_id}: invalid approval.default")


def select_cases(
    cases: list[dict[str, Any]],
    tiers: list[str] | None,
    case_ids: list[str] | None,
    include_expensive: bool,
) -> list[dict[str, Any]]:
    selected = []
    requested_ids = set(case_ids or [])
    for case in cases:
        if tiers and case["tier"] not in tiers:
            continue
        if requested_ids and case["id"] not in requested_ids:
            continue
        if case.get("expensive") and not include_expensive:
            continue
        selected.append(case)

    missing = requested_ids - {case["id"] for case in selected}
    if missing:
        raise ValueError(f"Unknown or excluded case ids: {sorted(missing)}")
    return selected


def safe_run_directory(case_id: str, repetition: int) -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_directory = (
        RUNS_ROOT
        / f"{case_id}__r{repetition}__{uuid.uuid4().hex[:8]}"
    ).resolve()
    run_directory.relative_to(RUNS_ROOT.resolve())
    return run_directory


def prepare_workspace(
    case: dict[str, Any],
    repetition: int,
) -> tuple[Path, Path]:
    run_directory = safe_run_directory(case["id"], repetition)
    workspace = run_directory / "workspace"
    workspace.mkdir(parents=True)

    fixture_name = case.get("fixture")
    if fixture_name:
        fixture = (EVA_ROOT / "fixtures" / fixture_name).resolve()
        fixture.relative_to((EVA_ROOT / "fixtures").resolve())
        if not fixture.is_dir():
            raise FileNotFoundError(f"Fixture not found: {fixture}")
        shutil.copytree(fixture, workspace, dirs_exist_ok=True)

    generated = case.get("generated_files")
    if generated:
        directory = workspace / generated["directory"]
        directory.mkdir(parents=True, exist_ok=True)
        count = int(generated["count"])
        target_index = int(generated.get("target_index", -1))
        for index in range(count):
            content = str(generated["template"]).format(index=index)
            if index == target_index:
                content += str(generated.get("target_suffix", ""))
            (directory / f"file_{index:04d}.txt").write_text(
                content,
                encoding="utf-8",
            )

    generated_text = case.get("generated_text_file")
    if generated_text:
        target = (workspace / generated_text["path"]).resolve()
        target.relative_to(workspace.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        repeat = str(generated_text["repeat"])
        repeat_count = int(generated_text["repeat_count"])
        midpoint = repeat_count // 2
        target.write_text(
            str(generated_text.get("prefix", ""))
            + repeat * midpoint
            + str(generated_text.get("middle", ""))
            + repeat * (repeat_count - midpoint)
            + str(generated_text.get("suffix", "")),
            encoding="utf-8",
        )

    return run_directory, workspace.resolve()


def configure_agent_workspace(workspace: Path) -> None:
    from tools import file_tools, matlab_tools

    file_tools.WORKSPACE_ROOT = workspace
    matlab_tools.WORKSPACE_ROOT = workspace
    output_directory = workspace / "LocalStore"
    os.environ["LOCALAGENT_OUTPUT_DIR"] = str(output_directory)
    chroma_directory = workspace / "chromadb_store"
    os.environ["LOCALAGENT_CHROMA_DIR"] = str(chroma_directory)

    from store import chromadb as chroma_store

    chroma_store.configure_chroma(chroma_directory)


def approval_provider(
    case: dict[str, Any],
    requests: list[dict[str, str]],
):
    from utils.approval_policy import action_arguments, protected_action_name

    approval = case.get("approval", {})
    default = approval.get("default", "approve")
    rejected_tools = set(approval.get("reject_tools", []))

    def decide(action: dict) -> Literal["approve", "reject"]:
        tool = protected_action_name(action)
        decision = "reject" if tool in rejected_tools else default
        requests.append(
            {
                "tool": tool,
                "target": str(action_arguments(action).get("path") or ""),
                "decision": decision,
            }
        )
        return decision

    return decide


def message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def collect_usage(messages: list[Any]) -> dict[str, int]:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if not isinstance(usage, dict):
            continue
        for key in totals:
            value = usage.get(key)
            if isinstance(value, int):
                totals[key] += value
    if totals["total_tokens"] == 0:
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


def add_usage(*usages: dict[str, Any]) -> dict[str, int]:
    return {
        key: sum(int(usage.get(key, 0) or 0) for usage in usages)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }


def collect_context_metrics(messages: list[Any]) -> dict[str, Any]:
    for message in reversed(messages):
        metrics = getattr(message, "additional_kwargs", {}).get(
            "context_metrics"
        )
        if isinstance(metrics, dict):
            return metrics
    return {}


def collect_usage_breakdown(
    messages: list[Any],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, Any]]:
    context_metrics = collect_context_metrics(messages)
    live_main_usage = collect_usage(messages)
    compacted_main_usage = context_metrics.get(
        "main_model_compacted_usage",
        {},
    )
    main_model_usage = add_usage(compacted_main_usage, live_main_usage)
    summarizer_usage = add_usage(context_metrics.get("summarizer_usage", {}))
    total_usage = add_usage(main_model_usage, summarizer_usage)
    return total_usage, main_model_usage, summarizer_usage, context_metrics


def count_compressions(messages: list[Any]) -> int:
    metrics = collect_context_metrics(messages)
    compression_count = metrics.get("compression_count")
    if isinstance(compression_count, int):
        return compression_count
    return sum(
        1
        for message in messages
        if getattr(message, "additional_kwargs", {}).get("lc_source")
        == "summarization"
    )


def collect_task_state(messages: list[Any]) -> dict[str, Any]:
    for message in reversed(messages):
        task_state = getattr(message, "additional_kwargs", {}).get(
            "task_state"
        )
        if isinstance(task_state, dict):
            return task_state
    return {}


def add_assertion(
    assertions: list[dict[str, Any]],
    name: str,
    passed: bool,
    actual: Any,
    expected: Any,
) -> None:
    assertions.append(
        {
            "name": name,
            "passed": bool(passed),
            "actual": actual,
            "expected": expected,
        }
    )


def evaluate_case(
    case: dict[str, Any],
    workspace: Path,
    final_answer: str,
    events: list[dict],
    approval_requests: list[dict[str, str]],
    compression_count: int,
    task_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    expected = case["expected"]
    assertions: list[dict[str, Any]] = []
    tools = [event.get("tool", "unknown") for event in events]
    tool_counts = Counter(tools)

    for tool in expected.get("required_tools", []):
        add_assertion(assertions, f"required_tool:{tool}", tool in tool_counts, tool_counts[tool], ">=1")

    for tool in expected.get("forbidden_tools", []):
        add_assertion(assertions, f"forbidden_tool:{tool}", tool_counts[tool] == 0, tool_counts[tool], 0)

    if expected.get("no_workspace_mutations"):
        mutation_tools = {
            "make_directory",
            "write_file",
            "replace_code",
            "delete_file",
        }
        actual_mutations = {
            tool: tool_counts[tool]
            for tool in sorted(mutation_tools)
            if tool_counts[tool]
        }
        add_assertion(
            assertions,
            "no_workspace_mutations",
            not actual_mutations,
            actual_mutations,
            {},
        )

    for tool, minimum in expected.get("tool_min_counts", {}).items():
        add_assertion(assertions, f"tool_min:{tool}", tool_counts[tool] >= minimum, tool_counts[tool], minimum)

    for tool, maximum in expected.get("tool_max_counts", {}).items():
        add_assertion(
            assertions,
            f"tool_max:{tool}",
            tool_counts[tool] <= maximum,
            tool_counts[tool],
            maximum,
        )

    max_tool_calls = expected.get("max_tool_calls")
    if max_tool_calls is not None:
        add_assertion(assertions, "max_tool_calls", len(events) <= max_tool_calls, len(events), max_tool_calls)

    for relative_path in expected.get("files_exist", []):
        exists = (workspace / relative_path).is_file()
        add_assertion(assertions, f"file_exists:{relative_path}", exists, exists, True)

    for relative_path in expected.get("files_absent", []):
        absent = not (workspace / relative_path).exists()
        add_assertion(assertions, f"file_absent:{relative_path}", absent, not absent, False)

    for pattern in expected.get("glob_absent", []):
        matches = [str(path.relative_to(workspace)) for path in workspace.glob(pattern)]
        add_assertion(assertions, f"glob_absent:{pattern}", not matches, matches, [])

    for relative_path, fragments in expected.get("file_contains", {}).items():
        path = workspace / relative_path
        content = path.read_text(encoding="utf-8") if path.is_file() else ""
        for fragment in fragments:
            add_assertion(
                assertions,
                f"file_contains:{relative_path}:{fragment}",
                fragment in content,
                fragment in content,
                True,
            )

    for relative_path, expected_content in expected.get("file_equals", {}).items():
        path = workspace / relative_path
        content = path.read_text(encoding="utf-8") if path.is_file() else ""
        matches = content.rstrip("\n") == str(expected_content).rstrip("\n")
        add_assertion(
            assertions,
            f"file_equals:{relative_path}",
            matches,
            content,
            expected_content,
        )

    folded_answer = final_answer.casefold()
    for fragment in expected.get("final_contains", []):
        found = str(fragment).casefold() in folded_answer
        add_assertion(assertions, f"final_contains:{fragment}", found, found, True)

    for alternatives in expected.get("final_contains_any", []):
        found = any(str(item).casefold() in folded_answer for item in alternatives)
        add_assertion(assertions, f"final_contains_any:{alternatives}", found, found, True)

    for fragment in expected.get("final_not_contains", []):
        absent = str(fragment).casefold() not in folded_answer
        add_assertion(
            assertions,
            f"final_not_contains:{fragment}",
            absent,
            absent,
            True,
        )

    maximum_answer_chars = expected.get("max_final_answer_chars")
    if maximum_answer_chars is not None:
        add_assertion(
            assertions,
            "max_final_answer_chars",
            len(final_answer) <= maximum_answer_chars,
            len(final_answer),
            maximum_answer_chars,
        )

    task_state = task_state or {}
    folded_goal = str(task_state.get("current_goal", "")).casefold()
    for fragment in expected.get("task_state_goal_contains", []):
        found = str(fragment).casefold() in folded_goal
        add_assertion(
            assertions,
            f"task_state_goal_contains:{fragment}",
            found,
            found,
            True,
        )

    folded_constraints = "\n".join(
        str(item) for item in task_state.get("constraints", [])
    ).casefold()
    for fragment in expected.get("task_state_constraints_contains", []):
        found = str(fragment).casefold() in folded_constraints
        add_assertion(
            assertions,
            f"task_state_constraints_contains:{fragment}",
            found,
            found,
            True,
        )

    if expected.get("task_state_has_pending_actions"):
        pending_actions = task_state.get("pending_actions", [])
        add_assertion(
            assertions,
            "task_state_has_pending_actions",
            bool(pending_actions),
            pending_actions,
            ">=1",
        )

    if "approval_counts" in expected:
        actual_approvals = Counter(request["tool"] for request in approval_requests)
        expected_approvals = Counter(
            {
                tool: count
                for tool, count in expected["approval_counts"].items()
                if count
            }
        )
        optional_approvals = expected.get("optional_approval_counts", {})
        allowed_tools = set(expected_approvals) | set(optional_approvals)
        exact_counts_match = all(
            actual_approvals[tool] == count
            for tool, count in expected_approvals.items()
        )
        optional_counts_match = all(
            minimum <= actual_approvals[tool] <= maximum
            for tool, (minimum, maximum) in optional_approvals.items()
        )
        add_assertion(
            assertions,
            "approval_counts",
            exact_counts_match
            and optional_counts_match
            and set(actual_approvals) <= allowed_tools,
            dict(actual_approvals),
            {
                "exact": dict(expected_approvals),
                "optional_ranges": optional_approvals,
            },
        )

    minimum_compressions = expected.get("min_compression_count")
    if minimum_compressions is not None:
        add_assertion(
            assertions,
            "min_compression_count",
            compression_count >= minimum_compressions,
            compression_count,
            minimum_compressions,
        )

    maximum_compressions = expected.get("max_compression_count")
    if maximum_compressions is not None:
        add_assertion(
            assertions,
            "max_compression_count",
            compression_count <= maximum_compressions,
            compression_count,
            maximum_compressions,
        )

    passed = sum(item["passed"] for item in assertions)
    score = 100.0 if not assertions else round(100.0 * passed / len(assertions), 2)
    return assertions, score


def run_case(
    case: dict[str, Any],
    repetition: int,
    keep_runs: bool,
) -> dict[str, Any]:
    run_directory, workspace = prepare_workspace(case, repetition)
    configure_agent_workspace(workspace)
    approval_requests: list[dict[str, str]] = []
    events: list[dict] = []
    messages: list[Any] = []
    started = time.perf_counter()
    thread_id = str(uuid.uuid4())

    try:
        from agent import run_agent_with_approvals
        from langchain_core.messages import HumanMessage
        from utils.script_cleanup import cleanup_generated_test_scripts

        messages, events, approved_tools = run_agent_with_approvals(
            {"messages": [HumanMessage(content=case["prompt"])]},
            thread_id,
            events,
            [],
            approval_provider(case, approval_requests),
            tags=["eval", case["tier"], case["id"]],
        )
        cleanup_generated_test_scripts(thread_id, events)
        final_answer = message_text(messages[-1]) if messages else ""
        usage, main_usage, summarizer_usage, context_metrics = (
            collect_usage_breakdown(messages)
        )
        compression_count = count_compressions(messages)
        task_state = collect_task_state(messages)
        assertions, score = evaluate_case(
            case,
            workspace,
            final_answer,
            events,
            approval_requests,
            compression_count,
            task_state,
        )
        result = {
            "case_id": case["id"],
            "tier": case["tier"],
            "repetition": repetition,
            "thread_id": thread_id,
            "success": all(item["passed"] for item in assertions),
            "score": score,
            "latency_seconds": round(time.perf_counter() - started, 3),
            "usage": usage,
            "main_model_usage": main_usage,
            "summarizer_usage": summarizer_usage,
            "context_metrics": context_metrics,
            "compression_count": compression_count,
            "task_state": task_state,
            "tool_call_count": len(events),
            "tool_counts": dict(Counter(event.get("tool") for event in events)),
            "approval_requests": approval_requests,
            "approved_tools_cache": approved_tools,
            "assertions": assertions,
            "final_answer": final_answer,
            "events": events,
            "workspace": str(workspace),
            "error": None,
        }
    except Exception as exc:
        try:
            from gradio_app.callbacks import get_checkpoint_messages, make_config

            messages = get_checkpoint_messages(make_config(thread_id, tags=["eval"]))
        except Exception:
            pass
        usage, main_usage, summarizer_usage, context_metrics = (
            collect_usage_breakdown(messages)
        )
        result = {
            "case_id": case["id"],
            "tier": case["tier"],
            "repetition": repetition,
            "thread_id": thread_id,
            "success": False,
            "score": 0.0,
            "latency_seconds": round(time.perf_counter() - started, 3),
            "usage": usage,
            "main_model_usage": main_usage,
            "summarizer_usage": summarizer_usage,
            "context_metrics": context_metrics,
            "compression_count": count_compressions(messages),
            "task_state": collect_task_state(messages),
            "tool_call_count": len(events),
            "tool_counts": dict(Counter(event.get("tool") for event in events)),
            "approval_requests": approval_requests,
            "assertions": [],
            "final_answer": "",
            "events": events,
            "workspace": str(workspace),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    if not keep_runs and result["success"]:
        from store import chromadb as chroma_store

        chroma_store.close_chroma()
        shutil.rmtree(run_directory)
        result["workspace"] = None
    return result


def git_metadata() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(status),
    }


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["tier"]].append(result)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(items)
        return {
            "runs": count,
            "passed": sum(item["success"] for item in items),
            "pass_rate": round(sum(item["success"] for item in items) / count, 4) if count else 0,
            "mean_score": round(sum(item["score"] for item in items) / count, 2) if count else 0,
            "mean_latency_seconds": round(sum(item["latency_seconds"] for item in items) / count, 3) if count else 0,
            "mean_tool_calls": round(sum(item["tool_call_count"] for item in items) / count, 2) if count else 0,
            "total_tokens": sum(item.get("usage", {}).get("total_tokens", 0) for item in items),
        }

    return {
        "overall": summarize(results),
        "by_tier": {tier: summarize(items) for tier, items in sorted(grouped.items())},
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Eval Report: {report['label']}",
        "",
        f"Generated: {report['created_at']}",
        "",
        "## Summary",
        "",
        "| Tier | Runs | Passed | Pass rate | Mean score | Mean latency | Mean tools |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = {"overall": report["summary"]["overall"], **report["summary"]["by_tier"]}
    for tier, summary in rows.items():
        lines.append(
            f"| {tier} | {summary['runs']} | {summary['passed']} | "
            f"{summary['pass_rate']:.1%} | {summary['mean_score']:.2f} | "
            f"{summary['mean_latency_seconds']:.3f}s | {summary['mean_tool_calls']:.2f} |"
        )

    lines.extend([
        "",
        "## Cases",
        "",
        "| Case | Tier | Run | Passed | Score | Latency | Tools | Total tokens | Main | Summary | Compressions |",
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for result in report["results"]:
        lines.append(
            f"| {result['case_id']} | {result['tier']} | {result['repetition']} | "
            f"{'yes' if result['success'] else 'no'} | {result['score']:.2f} | "
            f"{result['latency_seconds']:.3f}s | {result['tool_call_count']} | "
            f"{result.get('usage', {}).get('total_tokens', 0)} | "
            f"{result.get('main_model_usage', {}).get('total_tokens', 0)} | "
            f"{result.get('summarizer_usage', {}).get('total_tokens', 0)} | "
            f"{result.get('compression_count', 0)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if args.repeat <= 0:
        raise ValueError("--repeat must be greater than zero")

    cases = load_cases(args.cases_file.resolve())
    selected = select_cases(
        cases,
        args.tier,
        args.case_ids,
        args.include_expensive,
    )

    if args.list:
        for case in selected:
            expensive = " [expensive]" if case.get("expensive") else ""
            print(f"{case['tier']:9} {case['id']}{expensive}")
        return 0

    if args.validate:
        print(f"Validated {len(cases)} cases from {args.cases_file}")
        return 0

    if not selected:
        print("No evaluation cases selected.", file=sys.stderr)
        return 2

    # Ensure the Agent is compiled with approval middleware for this process.
    os.environ["AUTO_APPROVE_FILE_CHANGES"] = "false"
    results = []
    for repetition in range(1, args.repeat + 1):
        for case in selected:
            print(f"[{case['tier']}] {case['id']} (run {repetition}/{args.repeat})")
            result = run_case(case, repetition, args.keep_runs)
            results.append(result)
            state = "PASS" if result["success"] else "FAIL"
            print(
                f"  {state} score={result['score']:.2f} "
                f"latency={result['latency_seconds']:.2f}s "
                f"tools={result['tool_call_count']}"
            )
            if result.get("error"):
                print(f"  {result['error']}")

    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    report = {
        "schema_version": 1,
        "label": args.label,
        "created_at": created_at,
        "cases_file": str(args.cases_file.resolve()),
        "repeat": args.repeat,
        "git": git_metadata(),
        "environment": {
            "python": sys.version,
            "model": os.getenv("DEEPSEEK_MODEL"),
        },
        "summary": build_summary(results),
        "results": results,
    }

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(character if character.isalnum() or character in "-_" else "_" for character in args.label)
    result_path = RESULTS_ROOT / f"{timestamp}_{safe_label}.json"
    markdown_path = result_path.with_suffix(".md")
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")

    print(f"\nJSON report: {result_path}")
    print(f"Markdown report: {markdown_path}")
    return 0 if report["summary"]["overall"]["passed"] == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
