from multiAgent.core import model


def test_create_llm_uses_shared_environment_configuration(monkeypatch):
    captured = {}

    class FakeChatDeepSeek:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    monkeypatch.setattr(model, "ChatDeepSeek", FakeChatDeepSeek)

    result = model.create_llm(temperature=0.2, max_tokens=1234)

    assert isinstance(result, FakeChatDeepSeek)
    assert captured == {
        "model": "test-model",
        "temperature": 0.2,
        "max_tokens": 1234,
    }


def test_create_llm_can_disable_thinking_for_structured_output(monkeypatch):
    captured = {}

    class FakeChatDeepSeek:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    monkeypatch.setattr(model, "ChatDeepSeek", FakeChatDeepSeek)

    model.create_llm(temperature=0.0, thinking="disabled")

    assert captured["extra_body"] == {
        "thinking": {"type": "disabled"},
    }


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
