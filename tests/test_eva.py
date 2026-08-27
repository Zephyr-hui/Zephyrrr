import json

from eva import run_eval


def test_cases_file_is_valid_and_has_all_tiers():
    cases = run_eval.load_cases(run_eval.DEFAULT_CASES_PATH)

    assert {case["tier"] for case in cases} == {
        "basic",
        "composite",
        "stress",
    }
    assert len({case["id"] for case in cases}) == len(cases)


def test_expensive_cases_are_opt_in():
    cases = run_eval.load_cases(run_eval.DEFAULT_CASES_PATH)

    default_cases = run_eval.select_cases(cases, ["stress"], None, False)
    all_cases = run_eval.select_cases(cases, ["stress"], None, True)

    assert all(not case.get("expensive") for case in default_cases)
    assert any(case.get("expensive") for case in all_cases)


def test_fixture_is_copied_into_isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RUNS_ROOT", tmp_path / "runs")
    case = next(
        case
        for case in run_eval.load_cases(run_eval.DEFAULT_CASES_PATH)
        if case["id"] == "basic_read_marker"
    )

    run_directory, workspace = run_eval.prepare_workspace(case, 1)

    assert workspace.is_relative_to((tmp_path / "runs").resolve())
    assert "BASIC-EVA-314159" in (workspace / "note.txt").read_text(
        encoding="utf-8"
    )
    assert run_directory.is_dir()


def test_deterministic_assertions_score_tool_file_and_approval(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "result.py").write_text(
        "VALUE = 42\nprint(VALUE)\n",
        encoding="utf-8",
    )
    case = {
        "expected": {
            "required_tools": ["write_file"],
            "file_equals": {
                "result.py": "VALUE = 42\nprint(VALUE)\n",
            },
            "approval_counts": {"write_file": 1},
        }
    }

    assertions, score = run_eval.evaluate_case(
        case,
        workspace,
        "done",
        [{"tool": "write_file"}],
        [{"tool": "write_file", "target": "result.py", "decision": "approve"}],
        0,
    )

    assert score == 100.0
    assert all(assertion["passed"] for assertion in assertions)


def test_optional_approval_count_accepts_optional_tool(tmp_path):
    case = {
        "expected": {
            "approval_counts": {"write_file": 1},
            "optional_approval_counts": {"make_directory": [0, 1]},
        }
    }

    assertions, score = run_eval.evaluate_case(
        case,
        tmp_path,
        "done",
        [],
        [{"tool": "write_file"}, {"tool": "make_directory"}],
        0,
    )

    assert score == 100.0
    assert assertions[0]["passed"]


def test_workspace_mutations_are_scored_as_one_behavior(tmp_path):
    case = {"expected": {"no_workspace_mutations": True}}

    assertions, score = run_eval.evaluate_case(
        case,
        tmp_path,
        "done",
        [{"tool": "write_file"}, {"tool": "delete_file"}],
        [],
        0,
    )

    assert score == 0.0
    assert len(assertions) == 1
    assert assertions[0]["actual"] == {"delete_file": 1, "write_file": 1}


def test_report_summary_is_json_serializable():
    summary = run_eval.build_summary(
        [
            {
                "tier": "basic",
                "success": True,
                "score": 100.0,
                "latency_seconds": 1.0,
                "tool_call_count": 1,
                "usage": {"total_tokens": 10},
            }
        ]
    )

    assert summary["overall"]["pass_rate"] == 1.0
    json.dumps(summary)
