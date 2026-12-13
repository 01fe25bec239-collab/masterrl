"""Interoperate with the external Python MCP SDK on the test core's loopback port."""

import asyncio
import importlib
import os


async def main() -> None:
    sdk = importlib.import_module("mcp")
    stream = importlib.import_module("mcp.client.streamable_http")
    headers = {"Authorization": "Bearer " + os.environ["MRL_TEST_PAT"]}
    async with (
        stream.streamablehttp_client(os.environ["MRL_TEST_MCP_URL"], headers=headers) as io,
        sdk.ClientSession(io[0], io[1]) as client,
    ):
        await client.initialize()
        tools = await client.list_tools()
        assert len(tools.tools) == 14
        models = await client.call_tool("list_models", {})
        assert not models.isError
        assert len(models.structuredContent["versions"]) == 2


if __name__ == "__main__":
    asyncio.run(main())
