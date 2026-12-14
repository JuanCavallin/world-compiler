import asyncio
import base64
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from sdsl_compilers import blender, read_scene
from sdsl_core import parse_dsl

ROOT = Path(__file__).parents[3]
ALLEY = (ROOT / "examples/cyberpunk_alley_01.sdsl").read_text()
DRAFT = (ROOT / "examples/cyberpunk_alley_01.draft.sdsl").read_text()


@asynccontextmanager
async def server(folder):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sdsl_mcp"],
        env={**os.environ, "SDSL_OUTPUT_DIR": str(folder)},
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        yield client


def test_stdio_authoring_loop(tmp_path):
    async def run():
        async with server(tmp_path) as client:
            assert {t.name for t in (await client.list_tools()).tools} == {
                "validate_dsl",
                "compile_dsl",
                "get_zone_dsl",
                "render_view",
                "render_canonical_views",
            }
            invalid = await client.call_tool("validate_dsl", {"dsl_text": "scene: ["})
            assert invalid.structuredContent["errors"]
            result = await client.call_tool("validate_dsl", {"dsl_text": DRAFT})
            assert not result.structuredContent["valid"]
            assert "overlaps" in result.structuredContent["collisions"][0]["message"]
            rejected = await client.call_tool("compile_dsl", {"dsl_text": DRAFT, "target": "rojo"})
            assert rejected.isError
            assert not list(tmp_path.rglob("*.model.json"))
            result = await client.call_tool("validate_dsl", {"dsl_text": ALLEY})
            assert result.structuredContent["valid"]
            query = {"scene_id": "cyberpunk_alley_01", "zone_id": "objects"}
            zone = await client.call_tool("get_zone_dsl", query)
            assert len(parse_dsl(zone.content[0].text).entities) == 3
            for target in ("blender", "openusd", "rojo"):
                result = await client.call_tool(
                    "compile_dsl", {"dsl_text": ALLEY, "target": target}
                )
                assert not result.isError, result.content
                path = Path(result.structuredContent["path"])
                assert path.is_relative_to(tmp_path)
                assert path.is_file()
                if target != "blender":
                    assert read_scene(path) == parse_dsl(ALLEY)

    asyncio.run(run())


@pytest.mark.blender
@pytest.mark.skipif(not blender.find_blender(), reason="Blender is not installed")
def test_mcp_returns_png_content(tmp_path):
    async def run():
        async with server(tmp_path) as client:
            result = await client.call_tool("render_canonical_views", {"dsl_text": ALLEY})
            assert not result.isError, result.content
            assert len(result.content) == 6
            probe = await client.call_tool(
                "render_view",
                {"dsl_text": ALLEY, "pos": [1, 6, 2], "look_at": [5, 1, 1], "mode": "som"},
            )
            assert not probe.isError, probe.content
            assert len(probe.content) == 1
            for image in result.content + probe.content:
                assert image.mimeType == "image/png"
                assert base64.b64decode(image.data).startswith(b"\x89PNG\r\n\x1a\n")

    asyncio.run(run())
