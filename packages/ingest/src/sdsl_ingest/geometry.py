"""Fit gravity-aligned boxes and translate the level into positive scene coordinates."""

import re
from math import atan2, degrees

import numpy as np
from sdsl_compilers._exchange import SECTIONS, recover_entity
from sdsl_core.geometry import OBB
from sdsl_core.models import SceneIR


def identifier(name):
    value = re.sub("[^a-zA-Z0-9_]", "_", name) or "item"
    return ("_" + value if value[0].isdigit() else value)[:90]


def fit(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Expected at least three finite XYZ vertices")
    delta = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(delta.T @ delta)
    normal = vectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    if 0.707 < normal[2] < 0.99999:
        direction = -normal[:2]
        pitch = degrees(np.arccos(normal[2]))
    else:
        direction = np.linalg.eigh(delta[:, :2].T @ delta[:, :2])[1][:, 1]
        if direction[np.abs(direction).argmax()] < 0:
            direction = -direction
        pitch = 0
    yaw = degrees(atan2(direction[1], direction[0]))
    axes = np.asarray(OBB((0, 0, 0), (1, 1, 1), yaw, pitch).axes)
    local = points @ axes.T
    low, high = local.min(0), local.max(0)
    return OBB(tuple((low + high) / 2 @ axes), tuple(np.maximum(high - low, 0.01)), yaw, pitch)


def assemble(name, records, *, with_origin=False):
    if not records:
        raise ValueError("No supported geometry found")
    corners = np.asarray([point for _, box, _ in records for point in box.corners()])
    origin = corners.min(0)
    # Keep floor slabs anchored to (0, 0). Add a snapping allowance only
    # where a rotated object's footprint actually touches a lower boundary.
    for axis in range(2):
        if any(
            (box.pitch or box.yaw % 90)
            and box.center[axis] - box.extents[axis] < origin[axis] + 0.01
            for _, box, _ in records
        ):
            origin[axis] -= 0.02
    data = {"scene": identifier(name), "bounds": tuple(corners.max(0) - origin + 0.05)}
    used = set()
    for label, box, metadata in records:
        key = base = identifier(label)
        i = 1
        while key in used:
            i += 1
            key = f"{base}_{i}"
        used.add(key)
        attrs = dict(metadata)
        center = tuple(box.center - origin)
        length, width, height = box.size
        axes = box.axes
        kind = attrs.get("kind", "box")
        if kind == "box" and "class" not in attrs:
            if box.pitch and height <= min(length, width) * 0.3:
                kind = "ramp"
            elif height >= 1.5 and width < min(height, length) * 0.25:
                kind = "wall"
            elif height <= 0.25 and abs(box.yaw) % 90 < 1e-6:
                dx, dy, _ = box.extents
                if abs(center[0] - dx) < 1e-6 and abs(center[1] - dy) < 1e-6:
                    length, width = 2 * dx, 2 * dy
                    axes = OBB(center, box.size).axes
                    kind = "flat"
        if kind != "ramp" and box.pitch:
            length, width, height = np.array(box.extents) * 2
            axes = OBB(center, box.size).axes
        if kind == "box":
            attrs.setdefault("class", label or "prop")
        if kind in ("spawn", "flat", "ramp"):
            sign = 1 if kind == "spawn" else -1
            center = tuple(np.array(center) + np.array(axes[2]) * sign * (0.1 - height) / 2)
            height = 0.1
            if kind == "spawn":
                length = width = 1
        attrs["kind"] = kind
        entity = recover_entity(key, attrs, center, (length, width, height), axes)
        data.setdefault(SECTIONS[kind], []).append(entity)
    scene = SceneIR.model_validate(data)
    return (scene, tuple(origin)) if with_origin else scene
