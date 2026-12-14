"""Local command line for the same compiler and validation loop used by MCP."""

import argparse
import json
import sys
from pathlib import Path

from sdsl_compilers import SUFFIX, blender, compile_scene, read_scene
from sdsl_core import SceneIR, parse_dsl
from sdsl_core.workflow import check_scene, validate_dsl
from sdsl_eval import evaluate_scene


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sdsl")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("validate", "Check syntax, references, bounds and physical collisions"),
        ("compile", "Write a .usda, .model.json, .rbxmx or Blender .py file"),
        ("verify", "Read back a compiled file or round-trip both exchange targets"),
        ("render", "Render the six canonical views or a single camera probe"),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("source", type=Path, help="Input Scene DSL file")
        if command == "compile":
            sub.add_argument("-t", "--target", choices=SUFFIX, required=True)
            sub.add_argument("-o", "--output", type=Path, help="Output file")
        if command in {"verify", "render"}:
            sub.add_argument("-o", "--output", type=Path, help="Output directory")
        if command == "verify":
            sub.add_argument("--artifact", type=Path, help="Check an existing .usda or .model.json")
        if command == "render":
            sub.add_argument("--pos", nargs=3, type=float)
            sub.add_argument("--look-at", nargs=3, type=float)
            sub.add_argument("--mode", choices=("rgb", "som", "depth", "wireframe"), default="som")
    return parser


def _verify(scene: SceneIR, artifact: Path | None, output: Path) -> dict:
    check_scene(scene)
    paths = (
        [artifact]
        if artifact
        else [
            compile_scene(scene, target, output / (scene.scene + SUFFIX[target]))
            for target in ("openusd", "rojo")
        ]
    )
    report = {"valid": True}
    for path in paths:
        recovered = read_scene(path)
        scores = evaluate_scene(recovered, scene)
        scores["path"] = str(path.resolve())
        # Enforce the threshold on every primitive; a large unchanged floor
        # should never hide a broken transform on a small prop.
        scores["valid"] = (
            min(scores["iou_by_id"].values(), default=1) >= 0.99
            and scores["collision_count"] == 0
            and scores["relation_accuracy"] == 1
            and not scores["semantic_differences"]
        )
        report["openusd" if path.suffix == ".usda" else "rojo"] = scores
        report["valid"] &= scores["valid"]
    return report


def _run(args: argparse.Namespace) -> dict:
    source = args.source.read_text(encoding="utf-8-sig")
    if args.command == "validate":
        return validate_dsl(source)
    scene = parse_dsl(source)
    if args.command == "compile":
        path = args.output or Path("artifacts") / (scene.scene + SUFFIX[args.target])
        return {"path": str(compile_scene(scene, args.target, path).resolve())}
    output = args.output or Path("artifacts") / scene.scene
    if args.command == "verify":
        return _verify(scene, args.artifact, output)
    check_scene(scene)
    if args.pos and args.look_at:
        paths = [blender.render_view(scene, output, args.pos, args.look_at, args.mode)]
    elif args.pos or args.look_at or args.mode not in {"som", "rgb"}:
        raise ValueError("A camera probe needs both --pos and --look-at")
    else:
        paths = blender.render_canonical_views(scene, output, args.mode == "som")
    return {"paths": [str(path.resolve()) for path in paths]}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = _run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report.get("valid", True) else 1
