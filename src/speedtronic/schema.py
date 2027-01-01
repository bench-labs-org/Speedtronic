"""Generate a JSON Schema for Speedtronic configuration files."""

from __future__ import annotations

import types
from dataclasses import InitVar, is_dataclass
from typing import Any, Union, get_args, get_origin, get_type_hints

from .config import _config_field_names


def _annotation_schema(annotation: Any, defs: dict[str, Any]) -> dict[str, Any]:
    if isinstance(annotation, InitVar):
        annotation = annotation.type
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        return {"anyOf": [_annotation_schema(item, defs) for item in args]}
    if origin in (list, tuple):
        if origin is tuple and args:
            if len(args) == 2 and args[1] is Ellipsis:
                return {"type": "array", "items": _annotation_schema(args[0], defs)}
            return {
                "type": "array",
                "prefixItems": [_annotation_schema(item, defs) for item in args],
                "minItems": len(args),
                "maxItems": len(args),
            }
        return {
            "type": "array",
            "items": _annotation_schema(args[0], defs) if args else {},
        }
    if annotation is Any:
        return {}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is type(None):
        return {"type": "null"}
    if is_dataclass(annotation):
        annotation_type = annotation if isinstance(annotation, type) else type(annotation)
        name = annotation_type.__name__
        if name not in defs:
            defs[name] = _dataclass_schema(annotation_type, defs)
        return {"$ref": f"#/$defs/{name}"}
    return {}


def _dataclass_schema(cls: type[Any], defs: dict[str, Any]) -> dict[str, Any]:
    hints = get_type_hints(cls)
    properties: dict[str, Any] = {}
    for name in sorted(_config_field_names(cls)):
        annotation = hints.get(name, Any)
        prop = _annotation_schema(annotation, defs)
        if hasattr(cls, name):
            default = getattr(cls, name)
            if not isinstance(default, (property, types.MemberDescriptorType)):
                if isinstance(default, (str, int, float, bool)) or default is None:
                    prop["default"] = default
        properties[name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
    }
    return schema


def config_json_schema() -> dict[str, Any]:
    from .config import SpeedtronicConfig

    defs: dict[str, Any] = {}
    root = _dataclass_schema(SpeedtronicConfig, defs)
    # Document accepted top-level aliases and the compile mapping form.
    root["properties"].update(
        {
            "name": {"type": "string"},
            "seed": {"type": "integer"},
            "device": {"type": "string"},
            "output_dir": {"type": "string"},
            "max_steps": {"type": "integer", "minimum": 1},
            "log_every": {"type": "integer", "minimum": 1},
            "muon_plus": {"type": "boolean"},
            "cautious": {"type": "boolean"},
            "hub": {"$ref": "#/$defs/DistributedConfig"},
            "diloco": {"$ref": "#/$defs/DistributedConfig"},
        }
    )
    root["properties"]["compile"] = {
        "anyOf": [
            {"type": "boolean"},
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {"enabled": {"type": "boolean", "default": False}},
            },
        ]
    }
    root["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    root["title"] = "SpeedtronicConfig"
    root["description"] = (
        "Speedtronic training configuration (canonical schema plus accepted aliases)."
    )
    if defs:
        root["$defs"] = defs
    return root


__all__ = ["config_json_schema"]
