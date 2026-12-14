"""Evaluate physical layout and symbolic relations using stable entity IDs."""

import math
from statistics import fmean

from sdsl_core.geometry import (
    EPSILON,
    OBB,
    Vec3,
    cross,
    dot,
    find_collisions,
    obb,
    penetration,
    scale,
    sub,
)
from sdsl_core.models import SceneIR

Face = list[Vec3]


def _centroid(points: list[Vec3]) -> Vec3:
    x, y, z = zip(*points)
    return fmean(x), fmean(y), fmean(z)


def _clip(faces: list[Face], normal: Vec3, limit: float, tangent: Vec3) -> list[Face]:
    """Clip convex polygons to dot(p, normal) <= limit and close the cut."""
    result = []
    cut = []
    for face in faces:
        kept = []
        previous = face[-1]
        d0 = dot(previous, normal) - limit
        for point in face:
            d1 = dot(point, normal) - limit
            if (d0 > EPSILON) != (d1 > EPSILON):
                # Snap vertices within tolerance onto the retained side.
                t = min(1.0, max(0.0, d0 / (d0 - d1)))
                hit = sub(previous, scale(sub(previous, point), t))
                kept.append(hit)
                cut.append(hit)
            if d1 <= EPSILON:
                kept.append(point)
            previous, d0 = point, d1
        if len(kept) >= 3:
            result.append(kept)
    if len(cut) >= 3:
        center = _centroid(cut)
        bitangent = cross(normal, tangent)

        def angle(point: Vec3) -> float:
            p = sub(point, center)
            return math.atan2(dot(p, bitangent), dot(p, tangent))

        result.append(sorted(cut, key=angle))
    return result


def _volume(faces: list[Face]) -> float:
    """Sum tetrahedra from a common interior point to each face triangle."""
    origin = _centroid([point for face in faces for point in face])
    total = 0.0
    for face in faces:
        a, b, *others = [sub(p, origin) for p in face]
        for c in others:
            total += abs(dot(a, cross(b, c)))
            b = c
    return total / 6


def obb_iou(a: OBB, b: OBB) -> float:
    """Exact 3D intersection-over-union, including pitched ramps."""
    if a == b:
        return 1.0
    if not penetration(a, b):
        return 0.0

    # Corners use XYZ sign bits. Each face is wound around its perimeter.
    corners = a.corners()
    order = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    faces = [[corners[i] for i in face] for face in order]
    for i, axis in enumerate(b.axes):
        for sign in (-1, 1):
            normal = scale(axis, sign)
            limit = dot(b.center, normal) + b.size[i] / 2
            faces = _clip(faces, normal, limit, b.axes[(i + 1) % 3])
            if not faces:
                return 0.0
    v1, v2 = math.prod(a.size), math.prod(b.size)
    intersection = min(_volume(faces), v1, v2)
    return intersection / (v1 + v2 - intersection)


def _semantic_differences(pred: SceneIR, gt: SceneIR) -> list[str]:
    """Surface changes that can leave even an exact oriented IoU unchanged."""
    changes = [
        key for key in ("scene", "lighting", "bounds") if getattr(pred, key) != getattr(gt, key)
    ]
    items = {item.id: item for item in pred.entities}
    for expected in gt.entities:
        item = items.get(expected.id)
        if item is None:
            continue  # Missing IDs already have zero IoU.
        if item.kind != expected.kind:
            changes.append(f"{item.id}.kind")
            continue
        for key in ("class_name", "collision", "event", "mat", "state", "style", "tags", "zone"):
            if getattr(item, key, None) != getattr(expected, key, None):
                changes.append(f"{item.id}.{key}")
        if hasattr(item, "yaw") and abs(math.remainder(item.yaw - expected.yaw, 360)) > 1e-6:
            changes.append(f"{item.id}.yaw")
    return changes


def evaluate_scene(pred: SceneIR, gt: SceneIR) -> dict:
    """Mean IoU over the union of IDs and Jaccard score over directed relations.

    Extra or missing geometry scores zero. Two empty sets agree perfectly.
    """
    predicted = {item.id: obb(item) for item in pred.entities}
    expected = {item.id: obb(item) for item in gt.entities}
    scores = {
        key: obb_iou(predicted[key], expected[key]) if key in predicted and key in expected else 0.0
        for key in sorted(predicted.keys() | expected.keys())
    }
    found = {(item.id, item.rel) for item in pred.entities if item.rel}
    wanted = {(item.id, item.rel) for item in gt.entities if item.rel}
    edges = found | wanted
    return {
        "iou_3d": fmean(scores.values()) if scores else 1.0,
        "iou_by_id": scores,
        "collision_count": len(find_collisions(pred)),
        "relation_accuracy": len(found & wanted) / len(edges) if edges else 1.0,
        "semantic_differences": _semantic_differences(pred, gt),
    }
