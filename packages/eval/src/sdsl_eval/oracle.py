"""Verified training data and a line-delimited JSON reward service."""

import argparse
import json
import sys
from pathlib import Path

from sdsl_core import dump_dsl, parse_dsl
from sdsl_core.geometry import find_collisions
from sdsl_core.workflow import validate_dsl

from sdsl_eval import evaluate_scene
from sdsl_eval.benchmark import verify_prediction


def verified(text):
    report = validate_dsl(text)
    if not report["valid"]:
        raise ValueError(report)
    scene = parse_dsl(text)
    verify_prediction(scene)
    return scene


def reward(candidate, target):
    expected = verified(target)
    try:
        scene = parse_dsl(candidate)
    except ValueError:
        return 0.0
    hits = find_collisions(scene)
    if hits:
        return 0.2 / (1 + sum(hit.depth for hit in hits))
    try:
        verify_prediction(scene)
    except (ValueError, RuntimeError):
        return 0.2
    metrics = evaluate_scene(scene, expected)
    return (
        0.3
        + 0.5 * metrics["iou_3d"]
        + 0.15 * metrics["relation_accuracy"]
        + 0.05 / (1 + len(metrics["semantic_differences"]))
    )


def log_session(path, prompt, final, history=()):
    """Only persist a trajectory after its final response passes both compilers."""
    scene = verified(final)
    messages = [
        {"role": "user", "content": prompt},
        *history,
        {"role": "assistant", "content": dump_dsl(scene)},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps({"messages": messages}) + "\n")


def _prop(scene):
    floors = {item.z for item in scene.terrain if item.kind == "flat"}
    solids = [item for item in scene.objects if item.collision]
    return next((item for item in solids if item.pos[2] in floors), (solids or scene.objects)[0])


def errors(scene):
    valid = dump_dsl(scene)
    yield "syntax", "scene: [\n" + valid
    if not scene.objects:
        return
    obj = _prop(scene)

    def replace(**fields):
        changed = obj.model_copy(update=fields)
        return dump_dsl(
            scene.model_copy(
                update={
                    "objects": tuple(
                        changed if item.id == obj.id else item for item in scene.objects
                    )
                }
            )
        )

    yield "bounds", replace(pos=(-1, 0, 0))
    missing = "missing"
    while missing in {item.id for item in scene.entities}:
        missing += "_"
    yield "relation", replace(rel=f"inside:{missing}")
    if obj.collision:
        duplicate = obj.model_copy(update={"id": "overlap_copy", "rel": None})
        if duplicate.id not in {item.id for item in scene.entities}:
            yield (
                "penetration",
                dump_dsl(scene.model_copy(update={"objects": (*scene.objects, duplicate)})),
            )
    x, y, z = obj.pos
    if obj.collision and any(
        item.kind == "flat" and item.z == z and item.size[0] >= x and item.size[1] >= y
        for item in scene.terrain
    ):
        floating = replace(pos=(x, y, z + 0.25))
        if validate_dsl(floating)["valid"]:
            yield "floating", floating


def preferences(text):
    scene = verified(text)
    for category, rejected in errors(scene):
        report = validate_dsl(rejected)
        if category == "floating":
            diagnostic = f"{_prop(scene).id} lifted 0.25 m above its original floor"
        elif report["valid"]:
            continue
        else:
            diagnostic = (report["errors"] or [c["message"] for c in report["collisions"]])[0]
        yield {
            "prompt": f"Repair this Scene DSL. {diagnostic}\n{rejected}",
            "chosen": dump_dsl(scene),
            "rejected": rejected,
            "category": category,
        }


def corpus(root, logs):
    for path in sorted(root.rglob("*.sdsl")):
        scene = verified(path.read_text(encoding="utf-8-sig"))
        summary = ", ".join(
            f"{item.id} ({getattr(item, 'class_name', item.kind)})" for item in scene.entities
        )
        yield {
            "messages": [
                {
                    "role": "user",
                    "content": f"Create {scene.scene} within {scene.bounds} metres with {summary}.",
                },
                {"role": "assistant", "content": dump_dsl(scene)},
            ]
        }
    for log in logs:
        with log.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                verified(row["messages"][-1]["content"])
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("reward")
    for name in ("sft", "dpo"):
        sub = commands.add_parser(name)
        sub.add_argument("root", type=Path)
        if name == "sft":
            sub.add_argument("--logs", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.task == "reward":
        for line in sys.stdin:
            try:
                request = json.loads(line)
                result = {"reward": reward(request["candidate"], request["target"])}
            except (TypeError, KeyError, ValueError, RuntimeError) as exc:
                result = {"error": str(exc)}
            print(json.dumps(result), flush=True)
        return
    for row in corpus(args.root, getattr(args, "logs", [])):
        if args.task == "sft":
            print(json.dumps(row))
        else:
            for pair in preferences(row["messages"][-1]["content"]):
                print(json.dumps(pair))


if __name__ == "__main__":
    main()
