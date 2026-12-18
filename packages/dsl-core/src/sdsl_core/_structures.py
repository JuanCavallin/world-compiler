"""Authoring conveniences expanded before ordinary scene validation."""

from math import atan2, degrees, hypot
from typing import Annotated, Literal

from pydantic import Field, StrictBool

from .models import Entity, Length, Number, Positive, Size3, Vec3


class _Structure(Entity):
    def box(self, index, label, pos, size, yaw=0):
        common = self.model_dump(include=set(Entity.model_fields))
        return {
            **common,
            "kind": "box",
            "id": self.id if index == 0 else f"{self.id}_{index + 1}",
            "class": label,
            "pos": pos,
            "size": size,
            "yaw": yaw,
        }


class _Stairs(_Structure):
    pos: Vec3
    step: Size3
    steps: Annotated[Number, Field(ge=1, le=256, multiple_of=1)]
    direction: Literal["x", "-x", "y", "-y"] = "x"

    def expand(self):
        x, y, z = self.pos
        run, width, rise = self.step
        dx, dy = {"x": (1, 0), "-x": (-1, 0), "y": (0, 1), "-y": (0, -1)}[self.direction]
        for i in range(int(self.steps)):
            yield self.box(
                i,
                "stair",
                (x + dx * i * run, y + dy * i * run, z),
                (run, width, (i + 1) * rise),
                90 if dy else 0,
            )


class _Bridge(_Structure):
    p0: Vec3
    p1: Vec3
    width: Positive
    thick: Positive

    def expand(self):
        x, y, z = self.p0
        u, v, w = self.p1
        if z != w or (x, y) == (u, v):
            raise ValueError("bridge needs distinct endpoints at the same elevation")
        yield self.box(
            0,
            "bridge",
            ((x + u) / 2, (y + v) / 2, z - self.thick),
            (hypot(u - x, v - y), self.width, self.thick),
            degrees(atan2(v - y, u - x)),
        )


class _Heightmap(_Structure):
    pos: Vec3
    cell: tuple[Positive, Positive]
    heights: tuple[tuple[Annotated[Length, Field(ge=0)], ...], ...]

    def expand(self):
        x, y, z = self.pos
        dx, dy = self.cell
        if (
            not self.heights
            or not self.heights[0]
            or any(len(row) != len(self.heights[0]) for row in self.heights)
        ):
            raise ValueError("heightmap needs a nonempty rectangular grid")
        if len(self.heights) * len(self.heights[0]) > 4096:
            raise ValueError("heightmap exceeds 4096 cells")
        count = 0
        for j, row in enumerate(self.heights):
            for i, height in enumerate(row):
                if height:
                    yield self.box(
                        count, "terrain_cell", (x + i * dx, y + j * dy, z), (dx, dy, height)
                    )
                    count += 1
        if not count:
            raise ValueError("heightmap needs a positive height")


class _Light(_Structure):
    pos: Vec3
    size: Size3
    style: Literal["warm_glow", "neutral_glow", "cool_glow"] = "neutral_glow"
    collision: StrictBool = False

    def expand(self):
        yield self.box(0, "light", self.pos, self.size)


_FORMS = {"stairs": _Stairs, "bridge": _Bridge, "heightmap": _Heightmap, "light": _Light}


def expand_object(call):
    form = _FORMS.get(call["kind"])
    if form is None:
        return (call,)
    fields = {key: value for key, value in call.items() if key != "kind"}
    return form.model_validate(fields).expand()
