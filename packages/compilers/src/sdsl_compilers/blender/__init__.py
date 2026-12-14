"""Compile a standalone Blender script or run it locally in background mode."""

import math
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_core.geometry import obb
from sdsl_core.models import SceneIR

from ..registry import appearance


def compile_scene(scene: SceneIR, path: Path) -> Path:
    """Embed only primitive literals. No runtime dependencies outside Blender."""
    entities = [
        {
            "entity": item.model_dump(mode="json", by_alias=True),
            "box": asdict(obb(item)),
            "material": asdict(appearance(item)),
        }
        for item in scene.entities
    ]
    payload = (scene.scene, scene.bounds, scene.lighting.model_dump(mode="json"), entities)
    runtime = Path(__file__).with_name("_runtime.py").read_text(encoding="utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"{runtime}\n\nif __name__ == '__main__':\n    main(*{payload!r})\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def find_blender() -> str | None:
    if override := os.environ.get("BLENDER_BIN"):
        return shutil.which(override)
    if path := shutil.which("blender"):
        return path
    if os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        installed = sorted(root.glob("Blender */blender.exe"))
        if installed:
            return str(installed[-1])
    return shutil.which("/Applications/Blender.app/Contents/MacOS/Blender")


def _render(scene, output_dir, names, mode, *args):
    executable = find_blender()
    if not executable:
        raise RuntimeError("Blender is required for rendering. Set BLENDER_BIN to its executable.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Render in isolation so stale outputs cannot mask a failed run.
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary).resolve()
        script = compile_scene(scene, stage / "render.py")
        command = [
            executable,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            "--output",
            str(stage),
            "--mode",
            mode,
            *args,
        ]
        try:
            # The server's stdin is the MCP protocol pipe. The renderer must
            # never wait on it or consume the next request.
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Blender timed out after 300 seconds") from exc
        files = [stage / f"{name}.png" for name in names]
        if result.returncode or not all(f.is_file() for f in files):
            log = result.stdout.decode("utf-8", errors="replace")
            raise RuntimeError(f"Blender failed ({result.returncode})\n{log[-2500:]}")
        return [f.replace(output_dir / f.name) for f in files]


def render_canonical_views(
    scene: SceneIR, output_dir: Path, overlay_ids: bool = True
) -> list[Path]:
    names = ["top", "front", "side", "corner_1", "corner_2", "corner_3"]
    return _render(scene, output_dir, names, "som" if overlay_ids else "rgb")


def render_view(
    scene: SceneIR, output_dir: Path, pos: tuple, look_at: tuple, mode: str = "rgb"
) -> Path:
    if mode not in ("rgb", "som", "depth", "wireframe"):
        raise ValueError(f"Unknown render mode {mode!r}")
    for vector in (pos, look_at):
        if len(vector) != 3 or not all(math.isfinite(v) for v in vector):
            raise ValueError("Camera positions require three finite coordinates")
    if math.dist(pos, look_at) < 1e-6:
        raise ValueError("Camera position and look_at must differ")
    args = ["--pos", *map(str, pos), "--look-at", *map(str, look_at)]
    return _render(scene, output_dir, ["probe"], mode, *args)[0]


def render_canonical_depth(scene: SceneIR, output_dir: Path) -> list[Path]:
    """Render normalized linear Z using the same six camera transforms as RGB."""
    names = ["top", "front", "side", "corner_1", "corner_2", "corner_3"]
    return _render(scene, output_dir, names, "depth")
