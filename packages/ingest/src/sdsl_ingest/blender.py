"""Extract evaluated geometry in an isolated Blender process."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_compilers import blender

from .geometry import assemble, fit


def ingest_blender(path, references=None):
    executable = blender.find_blender()
    if not executable:
        raise RuntimeError("Set BLENDER_BIN to the Blender executable")
    path = Path(path).resolve(strict=True)
    with TemporaryDirectory() as folder:
        output = Path(folder) / "scene.json"
        command = [
            executable,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            str(path),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("_extract.py")),
            "--",
            str(output),
            str(Path(blender.__file__).parent),
        ]
        if references:
            command.append(str(Path(references).resolve()))
        try:
            result = subprocess.run(
                command, check=False, timeout=600, capture_output=True, stdin=subprocess.DEVNULL
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Blender import timed out") from exc
        if result.returncode or not output.exists():
            raise RuntimeError((result.stdout + result.stderr).decode(errors="replace")[-2000:])
        meshes = json.loads(output.read_text(encoding="utf8"))
    records = []
    for mesh in meshes:
        attrs = {}
        if mat := mesh["material"]:
            attrs["mat"] = mat["name"]
            attrs["style"] = (
                "rgba("
                + ",".join(f"{v:.4f}" for v in mat["rgba"])
                + f") roughness={mat['roughness']:.4f}"
            )
        records.append((mesh["name"], fit(mesh["points"]), attrs))
    return assemble(path.stem, records)
