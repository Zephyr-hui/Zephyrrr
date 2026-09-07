import asyncio
import hashlib
import sys
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from multiAgent import research_agent


def test_research_tools_only_write_explicit_long_term_memory():
    names = {tool.name for tool in research_agent.RESEARCH_TOOLS}

    assert names == {
        "arxiv_search",
        "crossref_search",
        "ieee_xplore_search",
        "duck_duck_go_search",
        "search_pdf",
        "read_pdf",
        "query_db",
        "add_to_db",
    }
    assert names.isdisjoint(
        {
            "write_file",
            "delete_file",
            "replace_code",
            "run_python",
            "run_matlab",
        }
    )


def test_add_to_db_uses_content_hash_for_idempotent_upsert(monkeypatch):
    captured = {}

    def fake_store(text, metadata, *, document_id, upsert):
        captured.update(
            text=text,
            metadata=metadata,
            document_id=document_id,
            upsert=upsert,
        )
        return document_id

    monkeypatch.setitem(
        sys.modules,
        "retriever",
        SimpleNamespace(_store_text=fake_store),
    )
    text = "Verified conclusion"
    expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    result = research_agent.add_research_memory.invoke(
        {"text": text, "metadata": {"topic": "VME"}}
    )

    assert result == f"research-memory-{expected_hash}"
    assert captured["upsert"] is True
    assert captured["metadata"]["source"] == "explicit_research_memory"
    assert captured["metadata"]["content_sha256"] == expected_hash


def test_run_research_agent_uses_fixed_thread_and_new_input(monkeypatch):
    captured = {}
    expected_messages = [AIMessage(content="research complete")]

    class FakeAgent:
        async def astream(self, agent_input, *, config, stream_mode, version):
            captured["input"] = agent_input
            captured["config"] = config
            captured["stream_mode"] = stream_mode
            captured["version"] = version
            yield {"type": "updates", "data": {}}

        async def aget_state(self, config):
            return SimpleNamespace(
                values={"messages": expected_messages},
                next=(),
                tasks=(),
            )

    monkeypatch.setattr(
        research_agent,
        "get_research_agent",
        lambda: FakeAgent(),
    )
    new_message = HumanMessage(content="new research question")

    result = asyncio.run(
        research_agent.run_research_agent(
            {"messages": [new_message]},
            "conversation-thread",
        )
    )

    assert result == expected_messages
    assert captured["input"]["messages"] == [new_message]
    assert captured["config"]["configurable"]["thread_id"] == (
        "conversation-thread"
    )
    assert captured["stream_mode"] == "updates"
    assert captured["version"] == "v2"
