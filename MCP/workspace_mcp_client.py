import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = PROJECT_ROOT / "MCP" / "workspace_mcp_server.py"


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()

            print("Available MCP tools:")
            for tool in tools_result.tools:
                print(f"- {tool.name}")
                print(f"  description: {tool.description}")
                print(f"  schema: {tool.inputSchema}")

            result = await session.call_tool(
                "mcp_list_files",
                arguments={},
            )

            print("\nTool call result:")
            print(f"is_error = {result.isError}")

            for block in result.content:
                print(block)


if __name__ == "__main__":
    asyncio.run(main())