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


def test_context_avoidance_and_compression_are_separate_cases():
    cases = {
        case["id"]: case
        for case in run_eval.load_cases(run_eval.DEFAULT_CASES_PATH)
    }
    avoidance = cases["stress_context_avoidance"]
    compression = cases["stress_context_compression"]

    assert "search_text" in avoidance["expected"]["required_tools"]
    assert "read_file" in avoidance["expected"]["forbidden_tools"]
    assert avoidance["expected"]["max_compression_count"] == 0
    assert avoidance["expensive"] is True

    assert "read_file" in compression["expected"]["required_tools"]
    assert "search_text" in compression["expected"]["forbidden_tools"]
    assert compression["expected"]["min_compression_count"] == 1
    assert compression["expensive"] is True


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


def test_large_text_fixture_places_markers_at_start_middle_and_end(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(run_eval, "RUNS_ROOT", tmp_path / "runs")
    case = {
        "id": "generated-text",
        "generated_text_file": {
            "path": "large.txt",
            "prefix": "BEGIN\n",
            "repeat": "filler\n",
            "repeat_count": 4,
            "middle": "MIDDLE\n",
            "suffix": "END\n",
        },
    }

    _, workspace = run_eval.prepare_workspace(case, 1)

    assert (workspace / "large.txt").read_text(encoding="utf-8") == (
        "BEGIN\nfiller\nfiller\nMIDDLE\nfiller\nfiller\nEND\n"
    )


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


def test_tool_max_count_rejects_duplicate_calls(tmp_path):
    case = {"expected": {"tool_max_counts": {"read_file": 1}}}

    assertions, score = run_eval.evaluate_case(
        case,
        tmp_path,
        "done",
        [{"tool": "read_file"}, {"tool": "read_file"}],
        [],
        0,
    )

    assert score == 0.0
    assert assertions[0]["name"] == "tool_max:read_file"
    assert not assertions[0]["passed"]


def test_compression_answer_assertions_reject_lost_task(tmp_path):
    case = {
        "expected": {
            "final_contains": ["BEGIN_MARKER=kept", "FINAL_MARKER=kept"],
            "final_not_contains": ["contains no task"],
            "max_final_answer_chars": 200,
            "min_compression_count": 1,
            "max_compression_count": 1,
        }
    }

    assertions, score = run_eval.evaluate_case(
        case,
        tmp_path,
        "FINAL_MARKER=kept; the summary contains no task",
        [],
        [],
        1,
    )
    by_name = {assertion["name"]: assertion for assertion in assertions}

    assert score < 100.0
    assert not by_name["final_contains:BEGIN_MARKER=kept"]["passed"]
    assert not by_name["final_not_contains:contains no task"]["passed"]
    assert by_name["max_final_answer_chars"]["passed"]
    assert by_name["min_compression_count"]["passed"]
    assert by_name["max_compression_count"]["passed"]


def test_compression_eval_checks_structured_task_state(tmp_path):
    case = {
        "expected": {
            "task_state_goal_contains": ["FINAL_MARKER"],
            "task_state_constraints_contains": ["do not modify files"],
            "task_state_has_pending_actions": True,
        }
    }
    task_state = {
        "current_goal": "Find FINAL_MARKER. Do not modify files.",
        "constraints": ["Do not modify files."],
        "pending_actions": ["Report the marker."],
    }

    assertions, score = run_eval.evaluate_case(
        case,
        tmp_path,
        "done",
        [],
        [],
        1,
        task_state,
    )

    assert score == 100.0
    assert all(assertion["passed"] for assertion in assertions)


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


def test_usage_breakdown_includes_compacted_and_summarizer_tokens():
    from langchain_core.messages import AIMessage, HumanMessage

    messages = [
        HumanMessage(
            content="layered memory",
            additional_kwargs={
                "lc_source": "summarization",
                "context_metrics": {
                    "compression_count": 2,
                    "main_model_compacted_usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                    },
                    "summarizer_usage": {
                        "input_tokens": 200,
                        "output_tokens": 30,
                        "total_tokens": 230,
                    },
                },
            },
        ),
        AIMessage(
            content="final",
            usage_metadata={
                "input_tokens": 40,
                "output_tokens": 10,
                "total_tokens": 50,
            },
        ),
    ]

    total, main, summarizer, metrics = run_eval.collect_usage_breakdown(
        messages
    )

    assert main["total_tokens"] == 170
    assert summarizer["total_tokens"] == 230
    assert total["total_tokens"] == 400
    assert metrics["compression_count"] == 2
    assert run_eval.count_compressions(messages) == 2
