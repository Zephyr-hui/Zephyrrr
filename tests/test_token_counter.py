from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from utils.memory_middleware import TokenSafeSummarizationMiddleware
from utils.token_counter import DeepSeekTokenCounter


class FakeTokenizer:
    def __init__(self):
        self.last_messages = []

    def apply_chat_template(self, messages, **kwargs):
        self.last_messages = messages
        size = sum(len(str(message)) for message in messages)
        return {
            "input_ids": list(range(size)),
            "attention_mask": [1] * size,
        }

    @staticmethod
    def encode(text, **kwargs):
        return [ord(character) for character in text]

    @staticmethod
    def decode(token_ids, **kwargs):
        return "".join(chr(token_id) for token_id in token_ids)


def test_counter_includes_create_agent_system_prompt():
    tokenizer = FakeTokenizer()
    counter = DeepSeekTokenCounter(
        system_prompt="fixed system prompt",
        tokenizer=tokenizer,
    )

    assert counter([HumanMessage(content="hello")]) > 0
    assert tokenizer.last_messages[0] == {
        "role": "system",
        "content": "fixed system prompt",
    }


def test_oversized_latest_tool_result_is_compressed_within_turn():
    counter = DeepSeekTokenCounter(
        system_prompt="system",
        tokenizer=FakeTokenizer(),
    )
    middleware = TokenSafeSummarizationMiddleware(
        model=FakeListChatModel(
            responses=["compressed memory", "compressed memory again"]
        ),
        trigger=("tokens", 200),
        keep=("tokens", 100),
        exact_counter=counter,
        summary_prompt="{messages}",
        trim_tokens_to_summarize=100,
    )
    messages = [
        HumanMessage(content="run"),
        AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
            },
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"path": "large.txt"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="large result " * 100,
            tool_call_id="call-1",
        ),
    ]

    update = middleware.before_model(
        {"messages": messages},
        None,  # Runtime is unused by this middleware.
    )

    assert update is not None
    assert len(update["messages"]) == 2
    assert "compressed memory" in update["messages"][1].content
    task_state = update["messages"][1].additional_kwargs["task_state"]
    assert task_state["current_goal"] == "run"
    assert task_state["status"] == ["Inspected: large.txt"]
    assert task_state["completed_tool_calls"] == [
        '{"args":{"path":"large.txt"},"tool":"read_file"}'
    ]
    assert "Do not repeat" in task_state["pending_actions"][0]
    metrics = update["messages"][1].additional_kwargs["context_metrics"]
    assert metrics["compression_count"] == 1
    assert metrics["tokens_before_compression"] > 200
    assert metrics["tokens_after_compression"] < metrics["tokens_before_compression"]
    assert metrics["main_model_compacted_usage"]["total_tokens"] == 12
    assert metrics["summarizer_usage"]["total_tokens"] > 0

    second_messages = [
        update["messages"][1],
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"path": "large.txt"},
                    "id": "call-2",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="another large result " * 100,
            tool_call_id="call-2",
        ),
    ]
    second_update = middleware.before_model(
        {"messages": second_messages},
        None,
    )

    assert second_update is not None
    second_metrics = second_update["messages"][1].additional_kwargs[
        "context_metrics"
    ]
    assert second_metrics["compression_count"] == 2


def test_task_state_preserves_constraints_changes_and_rejections():
    counter = DeepSeekTokenCounter(tokenizer=FakeTokenizer())
    middleware = TokenSafeSummarizationMiddleware(
        model=FakeListChatModel(responses=["memory"]),
        trigger=("tokens", 100),
        keep=("tokens", 50),
        exact_counter=counter,
        summary_prompt="{task_state}\n{messages}",
    )
    messages = [
        HumanMessage(
            content="Fix calculator.py. Do not modify any other files."
        ),
        AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
            },
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"path": "calculator.py"},
                    "id": "write-1",
                    "type": "tool_call",
                },
                {
                    "name": "run_python",
                    "args": {"path": "dangerous.py"},
                    "id": "run-1",
                    "type": "tool_call",
                },
            ],
        ),
        ToolMessage(
            content="Successfully updated file: 'calculator.py'",
            tool_call_id="write-1",
        ),
        ToolMessage(
            content="User rejected this protected tool operation.",
            tool_call_id="run-1",
        ),
    ]

    task_state = middleware._extract_task_state(messages)

    assert task_state["current_goal"] == (
        "Fix calculator.py. Do not modify any other files."
    )
    assert task_state["constraints"] == [
        "Do not modify any other files."
    ]
    assert task_state["files_modified"] == ["calculator.py"]
    assert task_state["rejected_operations"] == [
        "run_python: dangerous.py"
    ]
    assert task_state["completed_tool_calls"] == [
        '{"args":{"path":"calculator.py"},"tool":"write_file"}'
    ]


def test_text_sampling_keeps_beginning_middle_and_end():
    counter = DeepSeekTokenCounter(tokenizer=FakeTokenizer())
    text = (
        "BEGIN_MARKER"
        + "a" * 300
        + "MIDDLE_MARKER"
        + "b" * 300
        + "FINAL_MARKER"
    )

    sampled = counter.sample_text_tokens(text, 180)

    assert "BEGIN_MARKER" in sampled
    assert "MIDDLE_MARKER" in sampled
    assert "FINAL_MARKER" in sampled
    assert "[BEGINNING SLICE]" in sampled
    assert "[MIDDLE SLICE]" in sampled
    assert "[ENDING SLICE]" in sampled


def test_previous_task_state_survives_later_compression():
    counter = DeepSeekTokenCounter(tokenizer=FakeTokenizer())
    middleware = TokenSafeSummarizationMiddleware(
        model=FakeListChatModel(responses=["memory"]),
        trigger=("tokens", 100),
        keep=("tokens", 50),
        exact_counter=counter,
        summary_prompt="{task_state}\n{messages}",
    )
    stored_state = {
        "current_goal": "Preserve the original goal exactly.",
        "constraints": ["Do not modify files."],
        "pending_actions": ["Report the marker."],
        "files_modified": [],
        "rejected_operations": [],
        "status": ["Inspected: huge_context.txt"],
        "completed_tool_calls": [],
    }
    messages = [
        HumanMessage(
            content="layered memory",
            additional_kwargs={
                "lc_source": "summarization",
                "task_state": stored_state,
            },
        ),
        AIMessage(content="continuing"),
    ]

    task_state = middleware._extract_task_state(messages)

    assert task_state == stored_state
