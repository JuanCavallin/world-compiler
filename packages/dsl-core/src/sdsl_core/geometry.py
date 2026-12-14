"""Physical geometry shared by validation, compilation, and evaluation.

Lengths are metres. Local +X follows the heading. Positive pitch raises +X.
"""

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, product

from .models import SceneEntity, SceneIR, Wall

Vec3 = tuple[float, float, float]
STUD_METRES = 0.28
SLAB_THICKNESS = 0.1
EPSILON = 1e-9


def scale(v: Vec3, k: float) -> Vec3:
    return v[0] * k, v[1] * k, v[2] * k


def add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def to_unreal(v: Vec3) -> Vec3:
    return scale(v, 100)


def from_unreal(v: Vec3) -> Vec3:
    return scale(v, 0.01)


def to_roblox(v: Vec3) -> Vec3:
    return scale((v[0], v[2], v[1]), 1 / STUD_METRES)


def from_roblox(v: Vec3) -> Vec3:
    return scale((v[0], v[2], v[1]), STUD_METRES)


def _axes(yaw: float, pitch: float) -> tuple[Vec3, Vec3, Vec3]:
    a, b = math.radians(yaw), math.radians(pitch)
    c, s = math.cos(a), math.sin(a)
    p, q = math.cos(b), math.sin(b)
    return (c * p, s * p, q), (-s, c, 0), (-c * q, -s * q, p)


@dataclass(frozen=True)
class OBB:
    center: Vec3
    size: Vec3
    yaw: float = 0
    pitch: float = 0

    @cached_property
    def axes(self) -> tuple[Vec3, Vec3, Vec3]:
        """Local unit axes expressed in world coordinates."""
        return _axes(self.yaw, self.pitch)

    @cached_property
    def extents(self) -> Vec3:
        """Half-sizes of the enclosing world-aligned box."""
        return self.radius((1, 0, 0)), self.radius((0, 1, 0)), self.radius((0, 0, 1))

    def corners(self) -> tuple[Vec3, ...]:
        """Eight vertices in lexicographic local sign order (Z changes fastest)."""
        x, y, z = (scale(axis, d / 2) for axis, d in zip(self.axes, self.size))
        return tuple(
            add(self.center, add(scale(x, i), add(scale(y, j), scale(z, k))))
            for i, j, k in product((-1, 1), repeat=3)
        )

    def radius(self, axis: Vec3) -> float:
        """Half the length of the projection on a unit axis."""
        return sum(abs(dot(v, axis)) * d for v, d in zip(self.axes, self.size)) / 2


def obb(entity: SceneEntity) -> OBB:
    if entity.kind == "flat":
        x, y = entity.size
        return OBB((x / 2, y / 2, entity.z - SLAB_THICKNESS / 2), (x, y, SLAB_THICKNESS))
    if entity.kind in ("wall", "ramp"):
        dx, dy, dz = sub(entity.p1, entity.p0)
        midpoint = scale(add(entity.p0, entity.p1), 0.5)
        yaw = math.degrees(math.atan2(dy, dx))
        if entity.kind == "wall":
            center = add(midpoint, (0, 0, entity.height / 2))
            return OBB(center, (math.hypot(dx, dy), entity.thick, entity.height), yaw)
        pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        # Endpoints describe the walkable face, including on descending slopes.
        center = sub(midpoint, scale(_axes(yaw, pitch)[2], SLAB_THICKNESS / 2))
        return OBB(center, (math.hypot(dx, dy, dz), entity.width, SLAB_THICKNESS), yaw, pitch)
    if entity.kind == "trigger":
        return OBB(entity.pos, entity.size, entity.yaw)
    size = (1, 1, SLAB_THICKNESS) if entity.kind == "spawn" else entity.size
    return OBB(add(entity.pos, (0, 0, size[2] / 2)), size, entity.yaw)


def penetration(a: OBB, b: OBB) -> float:
    """Minimum translation distance in metres. Flush contact counts as zero.

    The 15 candidate separating axes are six face normals and the nonzero
    cross products of the two sets of edge directions.
    """
    delta = sub(b.center, a.center)
    depth = math.inf
    edges = (cross(u, v) for u in a.axes for v in b.axes)
    for axis in chain(a.axes, b.axes, edges):
        length = math.hypot(*axis)
        if length < EPSILON:
            continue
        overlap = a.radius(axis) + b.radius(axis) - abs(dot(delta, axis))
        if overlap <= EPSILON * length:
            return 0.0
        depth = min(depth, overlap / length)
    return depth


@dataclass(frozen=True)
class Collision:
    a: str
    b: str
    depth: float

    def __str__(self) -> str:
        distance = f"{self.depth:.9f}".rstrip("0").rstrip(".")
        return f"{self.a} overlaps {self.b} by {distance}m"


def _wall_join(a: Wall, b: Wall) -> bool:
    """Allow corner and T joins but reject overlapping collinear runs."""
    u, v = sub(a.p1, a.p0), sub(b.p1, b.p0)
    if abs(cross(u, v)[2]) < EPSILON:
        return False
    for wall, other in ((a, b), (b, a)):
        axis = sub(wall.p1, wall.p0)
        for point in (other.p0, other.p1):
            dp = sub(point, wall.p0)
            if abs(cross(dp, axis)[2]) < EPSILON and 0 <= dot(dp, axis) <= dot(axis, axis):
                return True
    return False


def find_collisions(scene: SceneIR) -> list[Collision]:
    """Sweep along X before exact SAT. Keep diagnostics in source order."""
    entities = scene.entities
    intervals = []
    for i, entity in enumerate(entities):
        if entity.collision:
            box = obb(entity)
            r = box.extents[0]
            intervals.append((box.center[0] - r, box.center[0] + r, i, box))
    intervals.sort()
    active = []
    collisions = []
    for lo, hi, i, box in intervals:
        active = [item for item in active if item[0] > lo + EPSILON]
        for _, j, other in active:
            if abs(box.center[1] - other.center[1]) >= box.extents[1] + other.extents[1]:
                continue
            if abs(box.center[2] - other.center[2]) >= box.extents[2] + other.extents[2]:
                continue
            first, second = sorted((i, j))
            a, b = entities[first], entities[second]
            if a.kind == b.kind == "wall" and _wall_join(a, b):
                continue
            if {a.kind, b.kind} == {"flat", "ramp"}:
                flat, ramp = (a, b) if a.kind == "flat" else (b, a)
                if ramp.p0[2] != ramp.p1[2] and flat.z in (ramp.p0[2], ramp.p1[2]):
                    continue
            if depth := penetration(box, other):
                collisions.append((first, second, Collision(a.id, b.id, depth)))
        active.append((hi, i, box))
    return [item[2] for item in sorted(collisions)]
