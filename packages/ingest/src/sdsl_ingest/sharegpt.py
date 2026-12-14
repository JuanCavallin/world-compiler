"""Prepare paired yaw-augmented ShareGPT examples from synthetic XYZ shards."""

import argparse
import json
from pathlib import Path

import numpy as np
from sdsl_core import SceneIR, dump_dsl
from sdsl_eval.oracle import verified


def quarter_turn(scene, points):
    """Rotate a complete scene and XYZ about +Z, including headings and lighting."""
    width, depth, height = scene.bounds

    def rotate(p):
        return (depth - p[1], p[0], p[2])

    data = scene.model_dump()
    data["bounds"] = (depth, width, height)
    x, y, z = scene.lighting.sun_dir
    data["lighting"]["sun_dir"] = (-y, x, z)
    for section in ("terrain", "architecture", "objects", "gameplay"):
        for item in data[section]:
            if item["kind"] == "flat":
                if item["size"] != (width, depth):
                    raise ValueError("Only full-floor slabs can be rotated about the scene bounds")
                item["size"] = (depth, width)
            elif "pos" in item:
                item["pos"] = rotate(item["pos"])
                item["yaw"] = (item["yaw"] + 90) % 360
            else:
                for key in ("p0", "p1"):
                    item[key] = rotate(item[key])
    result = points.copy()
    result[:, 0] = depth - points[:, 1]
    result[:, 1] = points[:, 0]
    return SceneIR.model_validate(data), result


def convert(root, output):
    files = sorted(root.rglob("ground_truth.sdsl"))
    if not files:
        raise ValueError("Expected synthetic shards")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "sharegpt.jsonl").open("w", encoding="utf8") as stream:
        for i, path in enumerate(files):
            scene = verified(path.read_text(encoding="utf8"))
            with path.with_name("point_cloud.ply").open(encoding="ascii") as source:
                header = []
                for line in source:
                    header.append(line.rstrip())
                    if header[-1] == "end_header":
                        break
                if header[:2] != ["ply", "format ascii 1.0"] or header[-4:] != [
                    "property float x",
                    "property float y",
                    "property float z",
                    "end_header",
                ]:
                    raise ValueError("Expected a synthetic XYZ PLY")
                points = np.loadtxt(source, ndmin=2)
            if (
                points.shape != (int(header[2].split()[-1]), 3)
                or not len(points)
                or not np.isfinite(points).all()
            ):
                raise ValueError("Invalid XYZ data")
            for turn in range(4):
                text = dump_dsl(scene)
                verified(text)
                cloud = output / f"{i}_{turn}.ply"
                np.savetxt(cloud, points, header="\n".join(header), comments="", fmt="%.6f")
                messages = [
                    {"from": "human", "value": "<point_cloud>Write Scene DSL v0.1 for this level."},
                    {"from": "gpt", "value": text},
                ]
                stream.write(
                    json.dumps({"conversations": messages, "point_clouds": [cloud.name]}) + "\n"
                )
                scene, points = quarter_turn(scene, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    convert(**vars(parser.parse_args()))
