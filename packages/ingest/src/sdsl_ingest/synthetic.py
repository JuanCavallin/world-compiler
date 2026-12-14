"""Reproducible, collision-checked obstacle courses and paired observations."""

import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from sdsl_compilers import blender
from sdsl_core import SceneIR, dump_dsl, parse_dsl
from sdsl_core.geometry import obb
from sdsl_core.workflow import check_scene


def generate(seed):
    rng = Random(seed)
    height = rng.randint(1, 4)
    width = rng.randint(10, 18)
    run = rng.randint(4, 8)
    y = width / 2
    objects = [
        {
            "kind": "box",
            "id": "deck",
            "class": "platform",
            "pos": [run + 6.6, y, height - 0.3],
            "size": [5, 5, 0.3],
            "zone": "upper",
        }
    ]
    for index in range(rng.randint(2, 6)):
        objects.append(
            {
                "kind": "box",
                "id": f"prop_{index}",
                "class": rng.choice(["crate", "barrel", "pallet"]),
                "size": [1, 1, rng.choice([1, 1.5, 2])],
                "pos": [2 + index * 2, rng.choice([1.5, width - 1.5]), 0],
                "yaw": rng.randrange(360),
                "rel": "on_top_of:ground",
                "zone": "lower",
            }
        )
    scene = SceneIR(
        scene=f"course_{seed}",
        bounds=(20, width, 8),
        terrain=[
            {"kind": "flat", "id": "ground", "size": [20, width]},
            {"kind": "ramp", "id": "rise", "p0": [4, y, 0], "p1": [4 + run, y, height], "width": 3},
        ],
        architecture=[
            {"id": "back", "p0": [0, width, 0], "p1": [20, width, 0], "height": 5, "thick": 0.2}
        ],
        objects=objects,
        gameplay=[
            {"kind": "spawn", "id": "start", "pos": [2, y, 0], "zone": "lower"},
            {
                "kind": "trigger",
                "id": "finish",
                "pos": [run + 7, y, height + 1],
                "size": [2, 4, 2],
                "event": "win",
                "zone": "upper",
            },
        ],
    )
    scene = parse_dsl(dump_dsl(scene))
    check_scene(scene)
    return scene


def sample(scene, count, seed):
    rng = np.random.default_rng(seed)
    faces = []
    for item in scene.entities:
        if item.kind in ("spawn", "trigger"):
            continue
        box = obb(item)
        for axis in range(3):
            faces.append((box, axis, box.size[(axis + 1) % 3] * box.size[(axis + 2) % 3]))
    weights = np.array([face[2] for face in faces])
    indices = rng.choice(len(faces), size=count, p=weights / weights.sum())
    points = np.empty((count, 3))
    for i, (box, axis, _) in enumerate(faces):
        mask = indices == i
        local = rng.uniform(-0.5, 0.5, (mask.sum(), 3))
        local[:, axis] = rng.choice([-0.5, 0.5], mask.sum())
        points[mask] = (local * box.size) @ box.axes + box.center
    return points


def export(seed, root, count=32768):
    from sdsl_eval.benchmark import verify_prediction

    if count <= 0:
        raise ValueError("Expected a positive sample size")
    scene = generate(seed)
    verify_prediction(scene)
    root.mkdir(parents=True, exist_ok=True)
    target = root / scene.scene
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / scene.scene
        folder.mkdir()
        (folder / "ground_truth.sdsl").write_text(dump_dsl(scene), encoding="utf8")
        header = f"ply\nformat ascii 1.0\nelement vertex {count}\nproperty float x\nproperty float y\nproperty float z\nend_header"
        np.savetxt(
            folder / "point_cloud.ply",
            sample(scene, count, seed),
            fmt="%.6f",
            header=header,
            comments="",
        )
        blender.render_canonical_views(scene, folder / "multi_view_rgb", False)
        blender.render_canonical_views(scene, folder / "canonical_renders", True)
        blender.render_canonical_depth(scene, folder / "depth")
        folder.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    for seed in range(args.start, args.start + args.count):
        print(export(seed, args.root))
