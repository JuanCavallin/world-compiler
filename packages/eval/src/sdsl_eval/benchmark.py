"""Compare directories of verified predictions and reference .sdsl files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sdsl_compilers import SUFFIX, compile_scene, read_scene
from sdsl_core import parse_dsl
from sdsl_core.workflow import check_scene

from .metrics import evaluate_scene
from .terrain import terrain_metrics


def verify_prediction(scene):
    check_scene(scene)
    with TemporaryDirectory() as directory:
        for target in ("openusd", "rojo"):
            path = compile_scene(scene, target, Path(directory) / ("level" + SUFFIX[target]))
            score = evaluate_scene(read_scene(path), scene)
            if (
                min(score["iou_by_id"].values(), default=1) < 0.99
                or score["collision_count"]
                or score["relation_accuracy"] != 1
                or score["semantic_differences"]
            ):
                raise ValueError(f"{target} round-trip failed")


def benchmark(reference, predictions, output, export=False):
    results = {}
    for path in sorted(reference.rglob("*.sdsl")):
        key = path.relative_to(reference).as_posix()
        gt = parse_dsl(path.read_text(encoding="utf-8-sig"))
        check_scene(gt)
        try:
            pred = parse_dsl((predictions / key).read_text(encoding="utf-8-sig"))
            verify_prediction(pred)
            if export:
                destination = output / "compiled" / key
                for target, suffix in SUFFIX.items():
                    compile_scene(pred, target, destination.with_suffix(suffix))
        except (OSError, ValueError, RuntimeError) as exc:
            results[key] = {"valid": False, "error": str(exc)}
            continue
        results[key] = {"valid": True, **evaluate_scene(pred, gt), **terrain_metrics(pred, gt)}
    if not results:
        raise ValueError("No reference scenes")
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    lines = [
        "| Scene | Verified | IoU | Relations | Terrain recall | Gameplay recall |",
        "|---|---|---|---|---|---|",
    ]
    for key, row in results.items():
        cells = [key.replace("|", "\\|"), "yes" if row["valid"] else "no"]
        cells.extend(
            f"{row[k]:.4f}" if k in row else "—"
            for k in ("iou_3d", "relation_accuracy", "terrain_recall", "gameplay_recall")
        )
        lines.append("| " + " | ".join(cells) + " |")
    (output / "scores.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Preserve verified OpenUSD, Rojo and Blender candidates under output/compiled",
    )
    scores = benchmark(**vars(parser.parse_args()))
    return int(any(not score["valid"] for score in scores.values()))


if __name__ == "__main__":
    raise SystemExit(main())
