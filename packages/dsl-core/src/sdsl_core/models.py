"""Immutable, engine-independent Scene DSL v0.1 model. Lengths are metres, angles degrees."""

from decimal import ROUND_HALF_UP, Decimal
from math import cos, radians, sin
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    model_validator,
)


def _snap(value: float) -> float:
    result = float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return result if result else 0.0


Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Length = Annotated[Number, Field(ge=-1e8, le=1e8), AfterValidator(_snap)]
Positive = Annotated[Length, Field(gt=0)]
Vec3 = tuple[Length, Length, Length]
Size3 = tuple[Positive, Positive, Positive]
ID = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]*$", max_length=96)]
Label = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[^\p{Cc}]+$")]
Zone = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$", max_length=256)
]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Lighting(Model):
    sun_dir: tuple[Number, Number, Number] = (-0.4, 0.2, -0.9)
    fog: Annotated[Number, Field(ge=0, le=1)] = 0.0
    mood: Label = "daylight"

    @model_validator(mode="after")
    def check_direction(self) -> Self:
        if not any(self.sun_dir):
            raise ValueError("sun_dir must be nonzero")
        return self


class Entity(Model):
    id: ID
    zone: Zone | None = None
    mat: Label | None = None
    style: Label | None = None
    tags: tuple[ID, ...] = ()
    state: Label | None = None
    collision: StrictBool = True
    rel: (
        Annotated[
            str,
            StringConstraints(
                pattern=r"^(against|next_to|on_top_of|facing|inside|above|below):[A-Za-z_][A-Za-z_0-9]*$"
            ),
        ]
        | None
    ) = None


class Flat(Entity):
    kind: Literal["flat"] = "flat"
    size: tuple[Positive, Positive]
    z: Length = 0


class Segment(Entity):
    p0: Vec3
    p1: Vec3

    @model_validator(mode="after")
    def nonvertical(self) -> Self:
        if self.p0[:2] == self.p1[:2]:
            raise ValueError(f"{self.id} needs distinct horizontal endpoints")
        return self


class Ramp(Segment):
    kind: Literal["ramp"] = "ramp"
    width: Positive


class Wall(Segment):
    kind: Literal["wall"] = "wall"
    height: Positive
    thick: Positive

    @model_validator(mode="after")
    def level(self) -> Self:
        if self.p0[2] != self.p1[2]:
            raise ValueError(f"{self.id} wall endpoints must have equal elevation")
        return self


class Placed(Entity):
    pos: Vec3
    yaw: Number = 0.0


class ObjectBox(Placed):
    kind: Literal["box"] = "box"
    class_name: Label = Field(alias="class")
    size: Size3


class Spawn(Placed):
    kind: Literal["spawn"] = "spawn"
    collision: StrictBool = False


class Trigger(Placed):
    kind: Literal["trigger"] = "trigger"
    collision: StrictBool = False
    size: Size3
    event: Label


Terrain = Annotated[Flat | Ramp, Field(discriminator="kind")]
Architecture = Wall
GameplayVolume = Annotated[Spawn | Trigger, Field(discriminator="kind")]
SceneEntity = Flat | Ramp | Wall | ObjectBox | Spawn | Trigger
SECTIONS = ("terrain", "architecture", "objects", "gameplay")


def _check_bounds(item: SceneEntity, limits: Size3) -> None:
    """Test authored surfaces. Wall skins and the underside of a deck may cross a boundary."""

    def check(point: Vec3) -> None:
        for axis, coord, limit in zip("xyz", point, limits):
            if not -1e-9 <= coord <= limit + 1e-9:
                raise ValueError(
                    f"{item.id} outside bounds on {axis} ({coord:g}, limit 0..{limit:g})"
                )

    if isinstance(item, Flat):
        check((*item.size, item.z))
    elif isinstance(item, Wall):
        for x, y, z in (item.p0, item.p1):
            check((x, y, z))
            check((x, y, z + item.height))
    elif isinstance(item, Ramp):
        dx, dy = (b - a for a, b in zip(item.p0[:2], item.p1[:2]))
        scale = item.width / (2 * (dx**2 + dy**2) ** 0.5)
        for x, y, z in (item.p0, item.p1):
            for side in (-scale, scale):
                check((x - dy * side, y + dx * side, z))
    elif isinstance(item, Spawn):
        check(item.pos)
    else:
        x, y, z = item.pos
        w, d, h = item.size
        angle = radians(item.yaw)
        c, s = abs(cos(angle)), abs(sin(angle))
        dx, dy = (w * c + d * s) / 2, (d * c + w * s) / 2
        if isinstance(item, Trigger):
            z -= h / 2
        check((x - dx, y - dy, z))
        check((x + dx, y + dy, z + h))


class SceneIR(Model):
    scene: ID
    bounds: Size3
    lighting: Lighting = Lighting()
    terrain: tuple[Terrain, ...] = ()
    architecture: tuple[Architecture, ...] = ()
    objects: tuple[ObjectBox, ...] = ()
    gameplay: tuple[GameplayVolume, ...] = ()

    @property
    def entities(self) -> tuple[SceneEntity, ...]:
        return self.terrain + self.architecture + self.objects + self.gameplay

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        ids = set()
        for item in self.entities:
            if item.id in ids:
                raise ValueError(f"duplicate id '{item.id}'")
            ids.add(item.id)
            _check_bounds(item, self.bounds)
        for item in self.entities:
            if item.rel:
                target = item.rel.split(":")[1]
                if target == item.id:
                    raise ValueError(f"{item.id} has a self reference in rel")
                if target not in ids:
                    raise ValueError(f"{item.id} has dangling rel reference '{target}'")
        return self
