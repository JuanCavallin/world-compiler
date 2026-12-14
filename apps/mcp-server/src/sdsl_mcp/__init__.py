"""Local Scene DSL authoring loop over MCP stdio."""

import asyncio
import os
from collections import OrderedDict
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP, Image
from sdsl_compilers import SUFFIX, blender, compile_scene
from sdsl_core import SceneIR, dump_dsl, parse_dsl
from sdsl_core.workflow import check_scene, inspect_dsl, select_zone

mcp = FastMCP("Scene DSL")
_scenes: OrderedDict[str, SceneIR] = OrderedDict()


def _remember(scene: SceneIR) -> None:
    _scenes[scene.scene] = scene
    _scenes.move_to_end(scene.scene)
    if len(_scenes) > 32:
        _scenes.popitem(last=False)


def _folder(scene: SceneIR) -> Path:
    root = Path(os.environ.get("SDSL_OUTPUT_DIR", "artifacts/mcp")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{scene.scene}-", dir=root))


@mcp.tool()
def validate_dsl(dsl_text: str) -> dict[str, Any]:
    """Check v0.1 DSL, report errors and penetrations in metres, and cache parsed scenes for queries."""
    scene, report = inspect_dsl(dsl_text)
    if scene:
        _remember(scene)
    return report


@mcp.tool()
def compile_dsl(
    dsl_text: str, target: Literal["blender", "openusd", "rojo"], prompt: str | None = None
) -> dict[str, Any]:
    """Compile a collision-free scene to a standalone .py, .usda or .model.json file. With SDSL_TRAJECTORY_LOG set, pass prompt to log a verified pair."""
    scene = parse_dsl(dsl_text)
    path = compile_scene(scene, target, _folder(scene) / (scene.scene + SUFFIX[target]))
    _remember(scene)
    if prompt and (log := os.environ.get("SDSL_TRAJECTORY_LOG")):
        from sdsl_eval.oracle import log_session

        log_session(Path(log), prompt, dsl_text)
    return {"scene_id": scene.scene, "target": target, "path": str(path)}


@mcp.tool(structured_output=False)
async def render_canonical_views(dsl_text: str, overlay_ids: bool = True) -> list[Image]:
    """Return Blender PNGs in order: top, front, side, corner 1, corner 2, corner 3."""
    scene = parse_dsl(dsl_text)
    check_scene(scene)
    _remember(scene)
    paths = await asyncio.to_thread(
        blender.render_canonical_views, scene, _folder(scene), overlay_ids
    )
    return [Image(path=path) for path in paths]


@mcp.tool(structured_output=False)
async def render_view(
    dsl_text: str,
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    mode: Literal["rgb", "som", "depth", "wireframe"] = "rgb",
) -> Image:
    """Probe the scene from pos toward look_at in Z-up metres and return a PNG."""
    scene = parse_dsl(dsl_text)
    check_scene(scene)
    _remember(scene)
    path = await asyncio.to_thread(blender.render_view, scene, _folder(scene), pos, look_at, mode)
    return Image(path=path)


@mcp.tool(structured_output=False)
def get_zone_dsl(scene_id: str, zone_id: str) -> str:
    """Get a cached subtree, section or '*' with its relation targets. Validate new DSL first."""
    if scene_id not in _scenes:
        raise ValueError(f"Unknown scene '{scene_id}'. Call validate_dsl first.")
    return dump_dsl(select_zone(_scenes[scene_id], zone_id))


def main() -> None:
    mcp.run(transport="stdio")
