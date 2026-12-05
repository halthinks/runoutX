"""Local MCP stdio adapter for Runout. No MCP SDK or optional CAD stack required."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_DEVICE = {"type": "string", "enum": ["numpy", "cpu", "auto"], "default": "auto"}
_PATH = {"type": "string", "minLength": 1, "description": "Local .stl or .obj mesh path (coordinates in mm)."}
_CLEARANCE = {"type": "number", "minimum": 0, "default": 0}


def _array(items: dict, minimum: int, maximum: int) -> dict:
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


_VEC3 = _array({"type": "number"}, 3, 3)
_MATRIX = _array(_array({"type": "number"}, 4, 4), 4, 4)
_TRANSFORMS = {
    **_array(_MATRIX, 1, 10_000),
    "description": "Row-major rigid 4x4 SE(3) matrices; translations in mm.",
}


def _tool(name: str, description: str, required: tuple[str, ...] = (), **properties: dict) -> dict:
    return {
        "name": f"runout_{name}",
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {"device": _DEVICE, **properties},
            "required": list(required),
            "additionalProperties": False,
        },
    }


_TOOLS = {tool["name"]: tool for tool in (
    _tool("doctor", "Probe the selected backend and its FP64 precision."),
    _tool("info", "Inspect mesh dimensions, triangle counts, watertightness and volume.",
          ("paths",), paths=_array(_PATH, 1, 128)),
    _tool("check", "Check exact FP64 signed clearance and crossings for all mesh pairs (no boolean volume).",
          ("paths",), paths=_array(_PATH, 2, 128), min_clearance_mm=_CLEARANCE),
    _tool("swept", "Certify continuous straight-line withdrawal past the other parts.",
          ("paths", "moving", "outward"), paths=_array(_PATH, 2, 128),
          moving={"type": "string", "minLength": 1, "description": "File stem of the moving part."},
          outward={**_VEC3, "description": "Nonzero withdrawal direction vector."},
          travel_mm={"type": "number", "exclusiveMinimum": 0, "default": 200}, min_clearance_mm=_CLEARANCE),
    _tool("wall", "Measure sampled opposing-wall thickness and check the minimum requirement.",
          ("path",), path=_PATH, min_wall_mm={"type": "number", "exclusiveMinimum": 0, "default": 1.5},
          n_samples={"type": "integer", "minimum": 1, "maximum": 1_000_000, "default": 60_000}),
    _tool("poses", "Evaluate exact FP64 signed clearance at discrete rigid poses (not a continuous proof).",
          ("path_a", "path_b", "transforms"), path_a=_PATH, path_b=_PATH,
          transforms=_TRANSFORMS, transforms_b=_TRANSFORMS, min_clearance_mm=_CLEARANCE),
)}


def _validate_value(value: Any, rule: dict, label: str) -> None:
    """Validate the subset of JSON Schema used by the tool definitions above."""
    kind = rule["type"]
    if kind == "string":
        if not isinstance(value, str) or len(value) < rule.get("minLength", 0):
            raise ValueError(f"{label} must be a nonempty string")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"{label} must be one of {', '.join(rule['enum'])}")
    elif kind == "array":
        if not isinstance(value, list) or not rule["minItems"] <= len(value) <= rule["maxItems"]:
            raise ValueError(f"{label} must be an array of {rule['minItems']}–{rule['maxItems']} items")
        for i, item in enumerate(value):
            _validate_value(item, rule["items"], f"{label}[{i}]")
    else:
        if type(value) not in ((int,) if kind == "integer" else (float, int)) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite {kind}")
        for limit, invalid, relation in (
            ("minimum", lambda v, b: v < b, ">="),
            ("exclusiveMinimum", lambda v, b: v <= b, ">"),
            ("maximum", lambda v, b: v > b, "<="),
        ):
            if limit in rule and invalid(value, rule[limit]):
                raise ValueError(f"{label} must be {relation} {rule[limit]}")


def _validate_arguments(args: Any, schema: dict) -> dict:
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    values = {}
    properties = schema["properties"]
    for key in args:
        if key not in properties:
            raise ValueError(f"Unknown argument: {key!r}")
    for key, rule in properties.items():
        if key in args:
            _validate_value(args[key], rule, key)
            values[key] = args[key]
        elif key in schema["required"]:
            raise ValueError(f"Missing required argument: {key}")
        elif "default" in rule:
            values[key] = rule["default"]
    return values


def _load(path: str, device: str) -> Any:
    from .mesh_io import load_part_from_file

    file = Path(path)
    if file.suffix.lower() not in (".stl", ".obj"):
        raise ValueError(f"Expected a local .stl or .obj mesh: {path!r}")
    return load_part_from_file(file, device=device)


def _distance_row(result: Any, required: float) -> dict:
    clearance = result.signed_clearance_mm
    return {
        **result.to_dict(),
        "passed": not result.is_penetrating and math.isfinite(clearance) and clearance >= required,
        "is_penetrating": result.is_penetrating,
        "clearance_margin_mm": clearance - required,
    }


def _run_tool(name: str, args: dict) -> dict:
    from .runtime import resolve_device

    device = resolve_device(args["device"])
    payload = {"command": name, "device": device}
    if name == "doctor":
        from . import __version__, fp64_precision_self_test

        probe = fp64_precision_self_test(device)
        return {**payload, "version": __version__, "requested_device": args["device"],
                "passed": probe["passed"], "fp64_self_test": probe,
                "optional_deps": {dep: importlib.util.find_spec(dep) is not None for dep in
                                  ("manifold3d", "nanocct", "OCP", "mujoco", "mujoco_warp")}}

    if name == "wall":
        from .wall_thickness import check_wall_thickness_gpu

        part = _load(args["path"], device)
        result = check_wall_thickness_gpu(part, min_wall_mm=args["min_wall_mm"], n_samples=args["n_samples"])
        has_hits = result.n_valid_hits > 0
        return {**payload, **result.to_dict(), "part": part.name,
                "passed": bool(result.passed) and has_hits,
                "wall_margin_mm": result.thinnest_measured_mm - args["min_wall_mm"] if has_hits else None}

    if name == "poses":
        from .distance import pair_distance_poses_gpu

        a, b = (_load(args[key], device) for key in ("path_a", "path_b"))
        required = args["min_clearance_mm"]
        distances = pair_distance_poses_gpu(a, b, args["transforms"], transforms_b=args.get("transforms_b"))
        poses = [{"index": i, **_distance_row(r, required)} for i, r in enumerate(distances)]
        failures = [row["index"] for row in poses if not row["passed"]]
        return {**payload, "part_a": a.name, "part_b": b.name, "passed": not failures,
                "n_poses": len(poses), "failed_pose_indices": failures, "poses": poses,
                "min_clearance_required_mm": required,
                "min_clearance_mm": min(row["signed_clearance_mm"] for row in poses)}

    parts = {}
    for path in args["paths"]:
        part = _load(path, device)
        if part.name in parts:
            raise ValueError(f"Mesh paths must have distinct file stems; repeated {part.name!r}")
        parts[part.name] = part

    if name == "info":
        rows = [{"name": p.name, "source_path": p.metadata["source_path"], "n_triangles": len(p.tris),
                 "n_vertices": len(p.verts_mm), "watertight": bool(p.watertight), "n_components": p.n_components,
                 "volume_mm3": p.volume_mm3, "aabb_min_mm": p.aabb_min_mm.tolist(),
                 "aabb_max_mm": p.aabb_max_mm.tolist()} for p in parts.values()]
        return {**payload, "n_parts": len(rows), "all_watertight": all(r["watertight"] for r in rows), "parts": rows}

    required = args["min_clearance_mm"]
    if name == "check":
        from .distance import pair_distance_batch_gpu

        pairs = list(itertools.combinations(parts.values(), 2))
        rows = [{"part_a": a.name, "part_b": b.name, **_distance_row(r, required)}
                for (a, b), r in zip(pairs, pair_distance_batch_gpu(pairs), strict=True)]
        return {**payload, "passed": all(row["passed"] for row in rows), "pairs": rows,
                "min_clearance_required_mm": required,
                "min_clearance_mm": min(row["signed_clearance_mm"] for row in rows)}

    # The only remaining registered tool is swept.
    from .swept import check_removable_gpu

    swept = check_removable_gpu(parts, args["moving"], args["outward"], travel_mm=args["travel_mm"],
                                min_clearance_mm=required, device=device)
    if swept.status == "checker_error":
        raise ValueError(swept.note or "Swept check could not run")
    return {**payload, **swept.to_dict(), "travel_requested_mm": args["travel_mm"],
            "min_clearance_required_mm": required}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _tool_content(payload: dict, *, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(_json_safe(payload), allow_nan=False)}],
            "isError": is_error}


def _error(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def handle_jsonrpc_message(msg: dict) -> dict | None:
    """Handle one MCP JSON-RPC message; valid notifications never get replies."""
    if not isinstance(msg, dict):
        return _error(None, -32600, "Invalid Request")
    request_id = msg.get("id")
    if not (request_id is None or type(request_id) in (str, int)
            or (type(request_id) is float and math.isfinite(request_id))):
        return _error(None, -32600, "Invalid Request: invalid id")
    method = msg.get("method")
    if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
        return _error(request_id, -32600, "Invalid Request")
    if "id" not in msg:
        return None
    if method not in ("initialize", "ping", "tools/list", "tools/call"):
        return _error(request_id, -32601, "Method not found")
    params = msg.get("params", {})
    if not isinstance(params, dict):
        return _error(request_id, -32602, "Invalid params: expected an object")

    result: dict[str, Any]
    if method == "initialize":
        from . import __version__

        version = params.get("protocolVersion", _PROTOCOL_VERSIONS[0])
        if not isinstance(version, str):
            return _error(request_id, -32602, "Invalid params: protocolVersion must be a string")
        result = {
            "protocolVersion": version if version in _PROTOCOL_VERSIONS else _PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "runout-mcp", "version": __version__},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": copy.deepcopy(list(_TOOLS.values()))}
    else:
        tool = params.get("name")
        if not isinstance(tool, str) or tool not in _TOOLS:
            return _error(request_id, -32602, "Invalid params: unknown tool name")
        try:
            args = _validate_arguments(params.get("arguments", {}), _TOOLS[tool]["inputSchema"])
            result = _tool_content(_run_tool(tool.removeprefix("runout_"), args))
        except Exception as exc:
            result = _tool_content({"error": str(exc), "type": type(exc).__name__}, is_error=True)
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


def serve_stdio() -> None:
    """Serve newline-delimited UTF-8 JSON-RPC until stdin closes."""
    out = sys.stdout
    for line in sys.stdin.buffer:
        reply: dict | None
        try:
            msg = json.loads(line.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeError, ValueError, RecursionError):
            reply = _error(None, -32700, "Parse error")
        else:
            # Warp startup and other backend diagnostics must not corrupt the wire.
            with contextlib.redirect_stdout(sys.stderr):
                reply = handle_jsonrpc_message(msg)
        if reply is not None:
            print(json.dumps(reply, allow_nan=False), file=out, flush=True)


def main() -> int:
    serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
