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
        model=FakeListChatModel(responses=["compressed memory"]),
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
