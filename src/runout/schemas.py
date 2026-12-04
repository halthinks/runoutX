"""Load frozen Draft 2020-12 contracts and validate their structural subset.

The gate schemas describe JSON projections of Python result objects, not CLI
output. Encode unavailable/unbounded measurements as null in those projections;
non-finite numbers themselves are never valid payload values.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from importlib.resources import files
from typing import Any

SCHEMA_NAMES: tuple[str, ...] = (
    "runout-static-v1",
    "runout-swept-v1",
    "runout-wall-v1",
    "runout-poses-v1",
    "runout-finding-v1",
)


class SchemaValidationError(ValueError):
    pass


def list_schemas() -> tuple[str, ...]:
    """Return the supported names (without the .schema.json suffix)."""
    return SCHEMA_NAMES


def load_schema(name: str) -> dict[str, Any]:
    """Return a fresh schema document; raise KeyError for an unknown name."""
    if name not in SCHEMA_NAMES:
        raise KeyError(f"Unknown runout schema {name!r}; expected one of {SCHEMA_NAMES}")
    # schemas.py and the schemas/ data directory intentionally share a name.
    # Anchor at the containing package: Python 3.10 requires a package anchor.
    resource = files("runout").joinpath("schemas").joinpath(f"{name}.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def _json_type(value: Any, path: str) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaValidationError(f"{path}: expected a finite number")
        return "integer" if value.is_integer() else "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, list):
        return "array"
    raise SchemaValidationError(f"{path}: expected a JSON value, got {type(value).__name__}")


def _literal_equal(value: Any, literal: Any) -> bool:
    # Python considers True == 1; JSON Schema does not.
    return isinstance(value, bool) == isinstance(literal, bool) and value == literal


def _validate(schema: Mapping[str, Any], value: Any, path: str) -> None:
    kind = _json_type(value, path)
    expected = schema.get("type")
    if expected is not None:
        allowed = [expected] if isinstance(expected, str) else expected
        if kind not in allowed and not (kind == "integer" and "number" in allowed):
            raise SchemaValidationError(f"{path}: expected {expected}, got {kind}")
    if "const" in schema and not _literal_equal(value, schema["const"]):
        raise SchemaValidationError(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and not any(_literal_equal(value, item) for item in schema["enum"]):
        raise SchemaValidationError(f"{path}: expected one of {schema['enum']!r}")

    if kind == "object":
        if any(not isinstance(key, str) for key in value):
            raise SchemaValidationError(f"{path}: object keys must be strings")
        for key in schema.get("required", ()):
            if key not in value:
                raise SchemaValidationError(f"{path}: missing required property {key!r}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", {})
        for key in sorted(value):
            subpath = f"{path}[{key!r}]"
            if key in properties:
                child = properties[key]
            elif additional is False:
                raise SchemaValidationError(f"{subpath}: unexpected property")
            else:
                child = additional if isinstance(additional, Mapping) else {}
            _validate(child, value[key], subpath)
    elif kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            raise SchemaValidationError(f"{path}: invalid array length {len(value)}")
        for index, item in enumerate(value):
            _validate(schema.get("items", {}), item, f"{path}[{index}]")
    elif kind == "string":
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", len(value)):
            raise SchemaValidationError(f"{path}: invalid string length {len(value)}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise SchemaValidationError(f"{path}: expected string matching {schema['pattern']!r}")


def validate_schema_payload(name: str, payload: Mapping[str, Any]) -> None:
    """Raise SchemaValidationError at the first structural violation, if any.

    This is not a general Draft 2020-12 engine. It checks the structural
    keywords used by the bundled documents, not engineering assertions or
    the authenticity of a receipt digest.
    """
    _validate(load_schema(name), payload, "$")
