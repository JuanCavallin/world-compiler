"""Translate metric SpatialLM layouts without executing model output."""

import csv
import re
import subprocess
from math import atan2, degrees, dist
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_core.geometry import OBB, find_collisions
from sdsl_core.models import SceneIR

from .geometry import assemble


def _repair(scene):
    """Find a nearby free position for overlapping props, preserving walls."""
    for _ in range(len(scene.objects) + 1):
        hits = find_collisions(scene)
        if not hits:
            return scene
        hit = hits[0]
        item = next((o for o in reversed(scene.objects) if o.id in (hit.a, hit.b)), None)
        if not item:
            raise ValueError(f"Unresolved structural overlap: {hit}")
        x, y, z = item.pos
        for step in range(1, 101):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pos = (x + dx * step / 20, y + dy * step / 20, z)
                data = scene.model_dump()
                for obj in data["objects"]:
                    if obj["id"] == item.id:
                        obj["pos"] = pos
                try:
                    attempt = SceneIR.model_validate(data)
                except ValueError:
                    continue
                if all(item.id not in (c.a, c.b) for c in find_collisions(attempt)):
                    scene = attempt
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Cannot repair {hit}")
    raise ValueError("Unresolved collisions")


def spatiallm_to_scene_ir(text, name="spatial", *, with_origin=False):
    records = []
    walls = {}
    openings = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"(\w+)\s*=\s*(Wall|Door|Window|Bbox)\((.*)\)", line.strip())
        if not match:
            raise ValueError(f"Invalid SpatialLM prediction: {line[:80]}")
        key, kind, args = match.groups()
        fields = next(csv.reader([args], skipinitialspace=True))
        if kind == "Wall":
            x, y, z, u, v, w, h, t = map(float, fields)
            if abs(z - w) > 0.01 or min(h, t) <= 0:
                raise ValueError("Expected a horizontal wall with positive dimensions")
            box = OBB(
                ((x + u) / 2, (y + v) / 2, z + h / 2),
                (dist((x, y), (u, v)), t, h),
                degrees(atan2(v - y, u - x)),
            )
            walls[key] = box
            records.append((key, box, {"kind": "wall"}))
        elif kind == "Bbox":
            x, y, z, angle, a, b, c = map(float, fields[1:])
            records.append((key, OBB((x, y, z), (a, b, c), degrees(angle)), {"class": fields[0]}))
        else:
            openings.append((key, kind.lower(), fields))
    for key, kind, fields in openings:
        parent = fields[0]
        if parent not in walls:
            raise ValueError(f"Missing wall {parent}")
        wall = walls[parent]
        x, y, z, width, height = map(float, fields[1:])
        box = OBB((x, y, z), (width, wall.size[1], height), wall.yaw)
        records.append((key, box, {"class": kind, "collision": False, "rel": f"inside:{parent}"}))
    scene, origin = assemble(name, records, with_origin=True)
    repaired = _repair(scene)
    return (repaired, origin) if with_origin else repaired


def predict_layout(
    cloud,
    python,
    repository,
    checkpoint="manycore-research/SpatialLM1.1-Qwen-0.5B",
    *,
    with_origin=False,
):
    """Run the upstream CUDA environment as a separate process."""
    with TemporaryDirectory() as folder:
        layout = Path(folder) / "layout.txt"
        subprocess.run(
            [
                str(Path(python).absolute()),
                "inference.py",
                "--point_cloud",
                str(Path(cloud).resolve(strict=True)),
                "--output",
                str(layout),
                "--model_path",
                checkpoint,
                "--seed",
                "42",
            ],
            cwd=repository,
            check=True,
            timeout=1800,
        )
        return spatiallm_to_scene_ir(
            layout.read_text(encoding="utf8"), Path(cloud).stem, with_origin=with_origin
        )


def main():
    import argparse

    from sdsl_core import dump_dsl
    from sdsl_eval.benchmark import verify_prediction

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument(
        "--cut-openings",
        action="store_true",
        help="Replace door and window markers with holes in the parent wall",
    )
    parser.add_argument("--repository", type=Path, default=Path("refs/SpatialLM"))
    args = parser.parse_args()
    if args.source.suffix.lower() == ".ply":
        if not args.python:
            parser.error("Supply --python for the SpatialLM environment")
        scene, origin = predict_layout(args.source, args.python, args.repository, with_origin=True)
    else:
        scene, origin = spatiallm_to_scene_ir(
            args.source.read_text(encoding="utf8"), args.source.stem, with_origin=True
        )
    if args.cut_openings:
        from sdsl_core.openings import cut_openings

        scene = cut_openings(scene)
    verify_prediction(scene)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(dump_dsl(scene))
    print("Crop alignment: --offset", *origin)


if __name__ == "__main__":
    main()
