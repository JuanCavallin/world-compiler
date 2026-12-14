"""Lower door and window openings to ordinary v0.1 wall segments."""

from .geometry import dot, obb, sub
from .models import SceneIR, Wall


def _segments(wall, markers):
    frame = obb(wall)
    length = frame.size[0]
    axis, normal, _ = frame.axes
    spans = []
    for marker in markers:
        delta = sub(marker.pos, wall.p0)
        if (
            abs(dot(delta, normal)) > wall.thick / 2 + 0.01
            or abs(dot(obb(marker).axes[0], axis)) < 0.9999
        ):
            raise ValueError(f"{marker.id} is not aligned with {wall.id}")
        middle = dot(delta, axis)
        left, right = middle - marker.size[0] / 2, middle + marker.size[0] / 2
        sill = delta[2]
        head = sill + marker.size[2]
        if left < -1e-6 or right > length + 1e-6 or sill < -1e-6 or head > wall.height + 1e-6:
            raise ValueError(f"{marker.id} exceeds {wall.id}")
        spans.append((left, right, sill, head, marker.id))
    cursor = 0
    parts = []

    def section(start, end, z, height):
        if end - start < 0.005 or height < 0.005:
            return

        def point(offset):
            return (wall.p0[0] + offset * axis[0], wall.p0[1] + offset * axis[1], wall.p0[2] + z)

        data = wall.model_dump()
        name = wall.id if not parts else f"{wall.id[:83]}_section_{len(parts)}"
        data.update(id=name, p0=point(start), p1=point(end), height=height)
        parts.append(Wall.model_validate(data))

    for left, right, sill, head, key in sorted(spans):
        if left < cursor - 1e-6:
            raise ValueError(f"{key} overlaps another opening")
        section(cursor, left, 0, wall.height)
        section(left, right, 0, sill)
        section(left, right, head, wall.height - head)
        cursor = right
    section(cursor, length, 0, wall.height)
    if not parts:
        raise ValueError(f"Openings consume all of {wall.id}")
    return parts


def cut_openings(scene: SceneIR) -> SceneIR:
    """Consume noncolliding door/window markers with inside:wall references.

    Markers use bottom-centred boxes. Openings must be disjoint along the
    wall. The first surviving segment keeps the wall ID. References to
    consumed markers are rejected by SceneIR validation.
    """
    walls = {wall.id: [] for wall in scene.architecture}
    objects = []
    for item in scene.objects:
        if (
            not item.collision
            and item.class_name in {"door", "window"}
            and (item.rel or "").startswith("inside:")
            and item.rel[7:] in walls
        ):
            walls[item.rel[7:]].append(item)
        else:
            objects.append(item)
    parts = []
    for wall in scene.architecture:
        if markers := walls[wall.id]:
            parts.extend(_segments(wall, markers))
        else:
            parts.append(wall)
    return SceneIR.model_validate({**scene.model_dump(), "architecture": parts, "objects": objects})
