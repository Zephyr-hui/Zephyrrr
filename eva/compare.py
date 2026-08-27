"""Compare two JSON reports produced by eva.run_eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two Eval reports.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def group(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in report["results"]:
        grouped.setdefault(result["case_id"], []).append(result)
    return grouped


def average(items: list[dict[str, Any]], metric: str) -> float:
    return mean(float(item.get(metric, 0)) for item in items)


def main() -> int:
    args = parse_args()
    baseline = load(args.baseline.resolve())
    candidate = load(args.candidate.resolve())
    baseline_cases = group(baseline)
    candidate_cases = group(candidate)
    common = sorted(set(baseline_cases) & set(candidate_cases))

    if not common:
        raise ValueError("The reports contain no common case ids")

    print(f"Baseline:  {baseline['label']}")
    print(f"Candidate: {candidate['label']}")
    print()
    print("| Case | Score change | Latency change | Tool calls change | Pass change |")
    print("|---|---:|---:|---:|---:|")

    for case_id in common:
        before = baseline_cases[case_id]
        after = candidate_cases[case_id]
        score_delta = average(after, "score") - average(before, "score")
        latency_delta = average(after, "latency_seconds") - average(before, "latency_seconds")
        tools_delta = average(after, "tool_call_count") - average(before, "tool_call_count")
        pass_delta = mean(item["success"] for item in after) - mean(item["success"] for item in before)
        print(
            f"| {case_id} | {score_delta:+.2f} | {latency_delta:+.3f}s | "
            f"{tools_delta:+.2f} | {pass_delta:+.1%} |"
        )

    baseline_summary = baseline["summary"]["overall"]
    candidate_summary = candidate["summary"]["overall"]
    print()
    print("Overall:")
    print(
        f"  pass rate: {baseline_summary['pass_rate']:.1%} -> "
        f"{candidate_summary['pass_rate']:.1%}"
    )
    print(
        f"  mean score: {baseline_summary['mean_score']:.2f} -> "
        f"{candidate_summary['mean_score']:.2f}"
    )
    print(
        f"  mean latency: {baseline_summary['mean_latency_seconds']:.3f}s -> "
        f"{candidate_summary['mean_latency_seconds']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
