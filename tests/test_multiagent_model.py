import asyncio

import pytest

from multiAgent.core import model


def test_create_llm_uses_shared_environment_configuration(monkeypatch):
    captured = {}

    class FakeChatDeepSeek:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    monkeypatch.setattr(model, "RetryingChatDeepSeek", FakeChatDeepSeek)

    result = model.create_llm(temperature=0.2, max_tokens=1234)

    assert isinstance(result, FakeChatDeepSeek)
    assert captured == {
        "model": "test-model",
        "temperature": 0.2,
        "max_tokens": 1234,
        "max_retries": 0,
    }


def test_create_llm_can_disable_thinking_for_structured_output(monkeypatch):
    captured = {}

    class FakeChatDeepSeek:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    monkeypatch.setattr(model, "RetryingChatDeepSeek", FakeChatDeepSeek)

    model.create_llm(temperature=0.0, thinking="disabled")

    assert captured["extra_body"] == {
        "thinking": {"type": "disabled"},
    }


def test_sync_retry_uses_exponential_backoff():
    calls = 0
    delays = []

    def operation():
        nonlocal calls
        calls += 1
        if calls <= 4:
            raise TimeoutError("temporary timeout")
        return "ok"

    result = model.run_with_llm_retry(
        operation,
        sleep=delays.append,
    )

    assert result == "ok"
    assert calls == 5
    assert delays == [1.0, 2.0, 4.0, 8.0]


def test_async_retry_uses_exponential_backoff():
    calls = 0
    delays = []

    async def operation():
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise ConnectionError("temporary disconnect")
        return "ok"

    async def fake_sleep(delay):
        delays.append(delay)

    result = asyncio.run(
        model.run_with_llm_retry_async(
            operation,
            sleep=fake_sleep,
        )
    )

    assert result == "ok"
    assert calls == 3
    assert delays == [1.0, 2.0]


@pytest.mark.parametrize(
    "error",
    [
        TypeError("invalid call"),
        KeyError("missing key"),
        ValueError("Invalid tool schema for function call"),
    ],
)
def test_programming_and_tool_schema_errors_are_not_retried(error):
    calls = 0
    delays = []

    def operation():
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(type(error)):
        model.run_with_llm_retry(operation, sleep=delays.append)

    assert calls == 1
    assert delays == []


def test_retry_stops_after_configured_maximum():
    calls = 0
    delays = []

    def operation():
        nonlocal calls
        calls += 1
        raise TimeoutError("still unavailable")

    with pytest.raises(TimeoutError):
        model.run_with_llm_retry(
            operation,
            max_retries=2,
            sleep=delays.append,
        )

    assert calls == 3
    assert delays == [1.0, 2.0]


def test_programming_error_in_exception_chain_prevents_retry():
    try:
        try:
            raise KeyError("bad payload key")
        except KeyError as inner:
            raise TimeoutError("misleading outer error") from inner
    except TimeoutError as error:
        assert model.is_transient_llm_error(error) is False


def test_create_agent_runtime_adds_shared_summarization(monkeypatch):
    summary_middleware = object()
    captured = {}

    monkeypatch.setattr(
        model,
        "create_summarization_middleware",
        lambda tools, system_prompt: summary_middleware,
    )
    monkeypatch.setattr(
        model,
        "create_llm",
        lambda **kwargs: "shared-llm",
    )

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return "compiled-agent"

    monkeypatch.setattr(model, "create_agent", fake_create_agent)

    result = model.create_agent_runtime(
        tools=["tool-a"],
        system_prompt="research prompt",
        checkpointer="checkpoint",
    )

    assert result == "compiled-agent"
    assert captured == {
        "model": "shared-llm",
        "tools": ["tool-a"],
        "system_prompt": "research prompt",
        "middleware": [summary_middleware],
        "checkpointer": "checkpoint",
    }
