"""Read nested Rojo JSON and Studio XML part trees."""

import json
import xml.etree.ElementTree as ET
from base64 import b64decode
from io import BytesIO
from math import atan2, degrees, dist, hypot
from pathlib import Path

from sdsl_compilers.rojo import _change_basis, _read_model
from sdsl_core.geometry import OBB, add, from_roblox, scale

from .geometry import assemble, fit, identifier


def _attributes(encoded):
    stream = BytesIO(b64decode(encoded))

    def number():
        return int.from_bytes(stream.read(4), "little")

    def string():
        return stream.read(number()).decode()

    result = {}
    for _ in range(number()):
        key = string()
        code = stream.read(1)
        if code == b"\x02":
            result[key] = {"String": string()}
        elif code in (b"\x03", b"\x05", b"\x06"):
            stream.read({3: 1, 5: 4, 6: 8}[code[0]])
        else:
            break
    return result


def _xml(node):
    props = {}
    for prop in node.findall("Properties/*"):
        key = prop.get("name")
        if key in ("Size", "size", "CFrame", "Position"):
            fields = list("XYZ")
            if key == "CFrame":
                fields.extend(f"R{i}{j}" for i in range(3) for j in range(3))
            props["Size" if key == "size" else key] = [float(prop.findtext(k)) for k in fields]
        elif key == "AttributesSerialize":
            props["Attributes"] = _attributes(prop.text or "")
        elif key == "Tags":
            props[key] = (
                b64decode(prop.text or "").decode().strip("\0").split("\0") if prop.text else []
            )
        elif key == "CanCollide":
            props[key] = prop.text == "true"
        elif key == "Name":
            props[key] = prop.text
    return {
        "ClassName": node.get("class"),
        "Name": props.pop("Name", node.get("class")),
        "Properties": props,
        "Children": [_xml(child) for child in node.findall("Item")],
    }


def _walk(node):
    if node.get("ClassName") in {
        "Part",
        "SpawnLocation",
        "MeshPart",
        "WedgePart",
        "UnionOperation",
        "Seat",
        "TrussPart",
    }:
        yield node
    for child in node.get("Children", []):
        yield from _walk(child)


def _record(node):
    props = node["Properties"]
    size = from_roblox(props.get("Size", [4, 1, 2]))
    frame = props.get("CFrame", [*props.get("Position", [0, 0, 0]), 1, 0, 0, 0, 1, 0, 0, 0, 1])
    if len(frame) != 12 or min(size) <= 0:
        raise ValueError("Invalid part transform")
    center = from_roblox(frame[:3])
    axes = _change_basis((frame[3:6], frame[6:9], frame[9:12]))
    x, y, z = axes[0]
    box = OBB(center, size, degrees(atan2(y, x)), degrees(atan2(z, hypot(x, y))))
    if any(dist(a, b) > 1e-5 for a, b in zip(axes, box.axes)):
        points = [center]
        for axis, length in zip(axes, size):
            points = [add(p, scale(axis, s * length / 2)) for p in points for s in (-1, 1)]
        box = fit(points)
    attrs = {
        k: v.get("String") if isinstance(v, dict) else v
        for k, v in props.get("Attributes", {}).items()
        if k in {"class", "kind", "event", "mat", "style", "state", "zone", "rel"}
    }
    if node["ClassName"] == "SpawnLocation":
        attrs["kind"] = "spawn"
    attrs["tags"] = [identifier(tag) for tag in props.get("Tags", []) if tag]
    attrs["collision"] = props.get("CanCollide", attrs.get("kind") not in ("trigger", "spawn"))
    return node.get("Name", node["ClassName"]), box, attrs


def ingest_rojo(path):
    path = Path(path)
    try:
        if path.suffix.lower() == ".rbxmx":
            roots = [_xml(node) for node in ET.parse(path).findall("Item")]
        else:
            roots = [json.loads(path.read_text(encoding="utf-8-sig"))]
        if len(roots) == 1 and "sdsl" in roots[0].get("Properties", {}).get("Attributes", {}):
            return _read_model(roots[0])
        return assemble(
            path.name.removesuffix(".model.json").removesuffix(".rbxmx"),
            [_record(node) for root in roots for node in _walk(root)],
        )
    except (ET.ParseError, KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Roblox level {path}: {exc}") from exc
