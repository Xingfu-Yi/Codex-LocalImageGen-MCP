from __future__ import annotations

import asyncio
import unittest

from local_imagegen_mcp.server import create_server


class ToolDiscoveryTests(unittest.TestCase):
    def test_expected_tools_are_registered(self) -> None:
        server = create_server()
        tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

        self.assertEqual(set(tools), {"generate_image", "edit_image"})
        self.assertIn("request", tools["generate_image"].inputSchema["properties"])
        self.assertIn("image_path", tools["edit_image"].inputSchema["properties"])


if __name__ == "__main__":
    unittest.main()
