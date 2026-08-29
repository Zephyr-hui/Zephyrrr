# Zephyrrr Agent Eval

This directory contains a repeatable, headless evaluation workflow for the
Agent defined in `agent.py`. It does not import or launch `gradio_app/app.py`.

## Structure

- `cases.json`: versioned Basic, Composite, and Stress cases.
- `fixtures/`: initial files copied into an isolated workspace for each run.
- `run_eval.py`: Agent runner, approval simulator, assertions, trace collector,
  and report generator.
- `run_mcp_eval.py`: isolated basic smoke evaluation for `MCP/mcp_agent.py`.
- `compare.py`: baseline/candidate report comparison.
- `.runs/`: disposable isolated workspaces (gitignored).
- `results/`: JSON and Markdown reports (gitignored).

## Fixed workflow

1. Validate and select cases from `cases.json`.
2. Create a fresh workspace and LangGraph `thread_id` for every case run.
3. Copy the fixture and generate any declared stress data.
4. Point Python/MATLAB file tools at the isolated workspace.
5. Call `agent.run_agent_with_approvals` directly, without Gradio.
6. Simulate approvals according to the case policy and record only approvals
   actually shown after the same-turn cache is applied.
7. Run deterministic end-of-turn test-script cleanup.
8. Assert files, content, tool trajectory, approval counts, answer markers,
   compression count, and efficiency limits.
9. Write a detailed JSON trace and a Markdown summary.

## Commands

Validate or list cases without calling the LLM:

```powershell
python -m eva.run_eval --validate
python -m eva.run_eval --list
```

Run one tier:

```powershell
python -m eva.run_eval --tier basic --repeat 3 --label baseline-v1
python -m eva.run_eval --tier composite --repeat 3 --label baseline-v1
python -m eva.run_eval --tier stress --repeat 3 --label baseline-v1
```

Run the basic MCP Agent evaluation:

```powershell
python -m eva.run_mcp_eval
```

This creates an isolated workspace, verifies that the expected workspace MCP
tools are loaded, asks the Agent to read a fixed marker file, and checks both
the tool trace and final answer. Add `--keep-run` to retain its workspace.

The context-avoidance and context-compression cases both generate a large
fixture and are skipped unless explicitly enabled. Run them independently:

```powershell
python -m eva.run_eval --case stress_context_avoidance --include-expensive --label avoidance-v1
python -m eva.run_eval --case stress_context_compression --include-expensive --label compression-v1
```

Run a candidate architecture with the same case selection and repeat count,
then compare reports:

```powershell
python -m eva.compare eva/results/BASELINE.json eva/results/CANDIDATE.json
```

For meaningful architecture comparisons, keep the model, environment,
temperature, case file, approval policy, and repeat count unchanged. Use at
least three repetitions; use five for important or unstable cases.

## Adding cases

Add a new object to `cases.json`. Prefer deterministic assertions over an LLM
judge. A case should specify:

- a unique `id` and one of `basic`, `composite`, or `stress`;
- a self-contained prompt;
- an optional fixture or generated stress data;
- an approval policy;
- expected files, content, tools, approval counts, and limits.

Failed run workspaces are preserved automatically for debugging. Successful
workspaces are deleted unless `--keep-runs` is supplied.
