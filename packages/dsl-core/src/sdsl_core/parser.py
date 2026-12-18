"""A safe YAML envelope with a deliberately small, non-executable call grammar."""

import json
from typing import Any

import yaml
from lark import Lark, Transformer, UnexpectedInput, v_args
from pydantic import ValidationError

from ._structures import expand_object
from .models import SECTIONS, SceneIR

_GRAMMAR = r"""
    start: CNAME "(" [argument ("," argument)* [","]] ")"
    argument: CNAME "=" value
    ?value: ESCAPED_STRING -> string
          | SIGNED_NUMBER  -> number
          | "true"         -> true
          | "false"        -> false
          | "[" [value ("," value)*] "]" -> array
    %import common.CNAME
    %import common.SIGNED_NUMBER
    %import common.ESCAPED_STRING
    %import common.WS
    %ignore WS
"""


class DSLError(ValueError):
    """A syntax or schema error in the user's text."""


@v_args(inline=True)
class _Arguments(Transformer):
    def start(self, kind, *pairs):
        values = {"kind": str(kind)}
        for key, value in pairs:
            if key in values:
                raise DSLError(f"duplicate or reserved argument '{key}'")
            values[key] = value
        return values

    def argument(self, name, value):
        return str(name), value

    def string(self, value):
        result = json.loads(value)
        result.encode("utf-8")  # Reject unpaired surrogate escapes.
        return result

    def number(self, value):
        return float(value)

    def true(self):
        return True

    def false(self):
        return False

    def array(self, *values):
        return list(values)


_CALL = Lark(_GRAMMAR, parser="lalr", transformer=_Arguments(), maybe_placeholders=False)


class _Source(str):
    line: int


class _Loader(yaml.SafeLoader):
    """Preserve line numbers for calls. Disallow aliases, merge keys and shadowed fields."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise DSLError("YAML aliases are not supported")
        if getattr(self.peek_event(), "tag", None) is not None:
            raise DSLError("explicit YAML tags are not supported")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, val_node in node.value:
            key = self.construct_object(key_node, deep=True)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str):
                raise DSLError(f"line {line}: expected a string key")
            if key in result:
                raise DSLError(f"line {line}: duplicate key '{key}'")
            result[key] = self.construct_object(val_node, deep=True)
        return result


def _source(loader, node):
    value = _Source(loader.construct_scalar(node))
    value.line = node.start_mark.line + 1
    return value


_Loader.add_constructor("tag:yaml.org,2002:str", _source)


def parse_dsl(text: str) -> SceneIR:
    """Validate declarations and references. Physical overlap is checked separately."""
    try:
        data = yaml.load(text, Loader=_Loader)
    except (yaml.YAMLError, RecursionError, OverflowError) as exc:
        raise DSLError(f"invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise DSLError("expected scene and bounds in a YAML mapping")

    lines = {}
    for section in SECTIONS:
        if section not in data:
            continue
        if not isinstance(data[section], list):
            raise DSLError(f"{section}: expected a list of primitive calls")
        items = []
        for index, call in enumerate(data[section]):
            if not isinstance(call, _Source):
                raise DSLError(f"{section}[{index}]: expected a primitive call")
            try:
                parsed = _CALL.parse(call)
                for item in expand_object(parsed) if section == "objects" else (parsed,):
                    lines[section, len(items)] = call.line
                    items.append(item)
            except (UnexpectedInput, ValueError) as exc:
                raise DSLError(f"line {call.line} in {section}: {exc}") from exc
        data[section] = items
    try:
        return SceneIR.model_validate(data)
    except ValidationError as exc:
        messages = []
        for error in exc.errors(include_url=False, include_input=False):
            loc = error["loc"]
            line = lines.get(loc[:2])
            field = ".".join(map(str, loc)) or "scene"
            messages.append((f"line {line} " if line else "") + f"{field}: {error['msg']}")
        raise DSLError("\n".join(messages)) from exc


def _literal(value: Any) -> str:
    # A plain YAML scalar ends at a comment or mapping delimiter even in a call's quotes.
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        .replace("#", r"\u0023")
        .replace(": ", r"\u003a ")
    )


def dump_dsl(scene: SceneIR) -> str:
    """Emit canonical v0.1 text, preserving declaration order and omitting default fields."""
    lines = [f"scene: {_literal(scene.scene)}", f"bounds: {_literal(scene.bounds)}"]
    lighting = scene.lighting.model_dump(mode="json", exclude_defaults=True)
    if lighting:
        # YAML requires a decimal point in an exponent and a single escape for
        # non-BMP characters, unlike the JSON literals used inside calls.
        lines.extend(
            yaml.safe_dump(
                {"lighting": lighting}, default_flow_style=None, sort_keys=False, width=1024
            ).splitlines()
        )
    for section in SECTIONS:
        items = getattr(scene, section)
        if not items:
            continue
        lines.append(section + ":")
        for item in items:
            fields = item.model_dump(by_alias=True, exclude_defaults=True, exclude={"kind"})
            args = ", ".join(f"{k}={_literal(v)}" for k, v in fields.items())
            lines.append(f"  - {item.kind}({args})")
    return "\n".join(lines) + "\n"
