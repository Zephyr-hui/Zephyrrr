"""Minimal continuously conversational Agent backed by workspace MCP tools."""

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_mcp_adapters.client import MultiServerMCPClient


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = PROJECT_ROOT / "MCP" / "workspace_mcp_server.py"


async def create_mcp_agent(
    *,
    model_name: str | None = None,
    temperature: float = 0.3,
) -> tuple[Any, list[Any]]:
    """Create the conversational Agent and load its workspace MCP tools."""

    model_name = model_name or os.getenv("DEEPSEEK_MODEL")
    if not model_name:
        raise ValueError("DEEPSEEK_MODEL is not set in .env")

    client = MultiServerMCPClient(
        {
            "workspace": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(SERVER_PATH)],
                "env": {
                    "AGENT_WORKSPACE": os.getenv(
                        "AGENT_WORKSPACE",
                        str(PROJECT_ROOT),
                    ),
                },
            }
        }
    )
    mcp_tools = await client.get_tools()

    agent = create_agent(
        model=ChatDeepSeek(
            model=model_name,
            temperature=temperature,
        ),
        tools=mcp_tools,
        system_prompt=(
            "You are a local developer agent. Use the available workspace "
            "tools when local files must be inspected. Do not claim to have "
            "inspected files unless you actually used the relevant tool."
        ),
    )

    return agent, mcp_tools


async def main() -> None:
    agent, mcp_tools = await create_mcp_agent()

    conversation_history = []

    print("Loaded MCP tools:")
    for tool in mcp_tools:
        print(f"- {tool.name}")
    print("\nMCP Agent is ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Conversation ended.")
            break

        try:
            result = await agent.ainvoke(
                {
                    "messages": conversation_history
                    + [
                        {
                            "role": "user",
                            "content": user_input,
                        }
                    ]
                }
            )
        except Exception as exc:
            print(f"Agent error: {exc}\n")
            continue

        conversation_history = list(result["messages"])
        final_answer = conversation_history[-1].content
        if not isinstance(final_answer, str):
            final_answer = str(final_answer)

        print(f"\nAssistant > {final_answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
