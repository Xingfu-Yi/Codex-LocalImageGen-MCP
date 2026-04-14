from __future__ import annotations

import sys

import anyio
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def _main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "local_imagegen_mcp"],
    )

    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.list_tools()
            names = {tool.name for tool in result.tools}
            expected = {"generate_image", "edit_image"}
            missing = expected - names
            if missing:
                raise RuntimeError(f"Missing expected tools: {sorted(missing)}")
            print("Discovered tools:", ", ".join(sorted(names)))


if __name__ == "__main__":
    anyio.run(_main)
