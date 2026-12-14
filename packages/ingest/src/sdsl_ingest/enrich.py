"""Project world boxes into calibrated keyframes, then validate semantic predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from sdsl_core import SceneIR, dump_dsl, parse_dsl
from sdsl_core.geometry import obb
from sdsl_eval.benchmark import verify_prediction


def project(corners, extrinsic, intrinsic, width, height):
    points = np.asarray(corners) @ extrinsic[:, :3].T + extrinsic[:, 3]
    if (points[:, 2] <= 0).any():
        return None
    pixels = points @ intrinsic.T
    uv = pixels[:, :2] / pixels[:, 2:]
    low = np.maximum(np.floor(uv.min(0)), 0).astype(int)
    high = np.minimum(np.ceil(uv.max(0)), [width, height]).astype(int)
    if np.any(high - low < 8):
        return None
    return tuple(map(int, (*low, *high)))


def crops(scene, folder, output, offset):
    from PIL import Image

    with np.load(folder / "cameras.npz") as cameras:
        width, height = int(cameras["width"]), int(cameras["height"])
        views = list(zip(cameras["world_to_camera"], cameras["intrinsic"], strict=True))
    output.mkdir(parents=True, exist_ok=False)
    for item in scene.objects:
        corners = np.asarray(obb(item).corners()) + np.asarray(offset)
        candidates = []
        for i, (extrinsic, intrinsic) in enumerate(views):
            bounds = project(corners, extrinsic, intrinsic, width, height)
            if bounds:
                left, top, right, bottom = bounds
                candidates.append(((right - left) * (bottom - top), i, bounds))
        if candidates:
            _, index, bounds = max(candidates)
            with Image.open(folder / f"frame_{index}.png") as image:
                if image.size != (width, height):
                    raise ValueError("Frame calibration mismatch")
                image.crop(bounds).save(output / f"{item.id}.png")
    (output / "scene.sdsl").write_text(dump_dsl(scene), encoding="utf8")


def apply_predictions(scene, predictions):
    data = scene.model_dump(by_alias=True)
    items = {item["id"]: item for item in data["objects"]}
    for key, patch in predictions.items():
        if (
            key not in items
            or not isinstance(patch, dict)
            or patch.keys() - {"class", "tags", "style", "mat", "rel", "gameplay"}
        ):
            raise ValueError(f"Invalid semantic patch for {key}")
        item = items[key]
        item.update({k: v for k, v in patch.items() if k != "gameplay"})
        if gameplay := patch.get("gameplay"):
            if gameplay["kind"] not in ("trigger", "spawn"):
                raise ValueError("Invalid gameplay kind")
            volume = {
                "id": key + "_volume",
                "kind": gameplay["kind"],
                "pos": item["pos"],
                "yaw": item["yaw"],
            }
            if volume["kind"] == "trigger":
                x, y, z = item["pos"]
                volume.update(
                    pos=(x, y, z + item["size"][2] / 2), size=item["size"], event=gameplay["event"]
                )
            data["gameplay"] = (*data["gameplay"], volume)
    result = SceneIR.model_validate(data)
    verify_prediction(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--frames", type=Path)
    group.add_argument("--predictions", type=Path)
    parser.add_argument("--offset", type=float, nargs=3, default=(0, 0, 0))
    args = parser.parse_args()
    scene = parse_dsl(args.source.read_text(encoding="utf8"))
    if args.frames:
        crops(scene, args.frames, args.output, args.offset)
    else:
        result = apply_predictions(scene, json.loads(args.predictions.read_text(encoding="utf8")))
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(dump_dsl(result))
