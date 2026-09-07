# Persistent multi-Agent CLI

The Supervisor, Research Agent, and Developer Agent share one asynchronous
SQLite checkpointer. By default, runtime data is stored under:

```text
LocalStore/multiagent/checkpoints.sqlite3
LocalStore/multiagent/sessions.sqlite3
LocalStore/multiagent/operations.sqlite3
```

Start a new persistent conversation:

```bash
python -m multiAgent.supervisor --new
```

The CLI prints a `conversation_thread_id`. Keep it if you want to select that
conversation explicitly later.

List known conversations:

```bash
python -m multiAgent.supervisor --list-sessions
```

Recover a known conversation and any unfinished graph step:

```bash
python -m multiAgent.supervisor --resume <conversation_thread_id>
```

Recover the most recently updated unfinished conversation:

```bash
python -m multiAgent.supervisor --resume-latest
```

Recovery reads the latest checkpoint and invokes the graph with `input=None`.
It does not submit the original user message again. Completed `ToolMessage`
state remains in SQLite, and execution continues from `snapshot.next`.

If the saved state is waiting for approval, the CLI presents that approval
again instead of executing the protected operation automatically.

For a new user turn on the same `conversation_thread_id`, Supervisor carries
the last six visible user/assistant exchanges into a separate
`conversation_history` field. Task-local routing state, run counters, approval
cache, and specialist results are still reset. This lets follow-ups such as
"use the above result" resolve correctly without contaminating the new task.

Explicit requests to save conversation content to long-term memory route to
Research, which owns `add_to_db`. Memory entries use a SHA-256 content ID and
ChromaDB upsert, so replaying the same checkpoint does not create duplicates.

Optional `.env` overrides:

```env
MULTIAGENT_CHECKPOINT_DB=LocalStore/multiagent/checkpoints.sqlite3
MULTIAGENT_SESSION_DB=LocalStore/multiagent/sessions.sqlite3
MULTIAGENT_OPERATION_DB=LocalStore/multiagent/operations.sqlite3
```

## Side-effect recovery

Developer calls to `write_file`, `replace_code`, `delete_file`, `run_python`,
and `run_matlab` are recorded by `tool_call_id` in the operation database.
The registry stores an append-only execution event trail plus the current
operation state. Approval remains outside the recovery middleware, so a new
operation is registered only after it has been approved.

On checkpoint replay, completed calls return their saved `ToolMessage` without
executing the tool again. File operations additionally record before/expected
SHA-256 state: if the process stopped after the file changed but before the
completion record was committed, restart reconciliation recognizes the
expected file state and marks the operation completed. A conflicting file
state is marked `uncertain` and blocks automatic replay.

Script execution cannot generally be reconciled from filesystem state. If
`run_python` or `run_matlab` loses its result, it is marked `uncertain` and is
not automatically repeated. Future PR/email tools should supply a provider
idempotency key or a provider-side status lookup before being added to the
protected tool set.
