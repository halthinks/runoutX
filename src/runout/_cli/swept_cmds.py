"""Swept withdrawal, assembly sequence, and wall thickness commands."""
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ..part import GpuBvhPart
from ..types import DEFAULT_WALL_OPENING_MAX_DEG, PrecisionPreset
from . import _compat as cli


# ---------------------------------------------------------------------------
# Reusable sequence and wall checks (also used by verify)
# ---------------------------------------------------------------------------


def _normalize_sequence_steps(
    raw_steps: Sequence[Mapping[str, Any]],
    *,
    default_travel_mm: float = 200.0,
) -> list[dict[str, Any]]:
    steps_out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_steps):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Sequence step {idx + 1} must be a JSON object")
        step_dict: dict[str, Any] = {}
        if "id" in raw:
            step_dict["id"] = str(raw["id"])
        elif "step_id" in raw:
            step_dict["id"] = str(raw["step_id"])
        else:
            step_dict["id"] = f"{idx + 1:03d}"

        raw_parts = raw.get("parts")
        if raw_parts is None:
            raw_parts = raw.get("moving")
        if raw_parts is None and "part" in raw:
            raw_parts = [raw["part"]]
        if isinstance(raw_parts, str):
            parts_list = [tok.strip() for tok in raw_parts.split(",") if tok.strip()]
        elif isinstance(raw_parts, list):
            if any(not isinstance(p, str) or not p.strip() for p in raw_parts):
                raise ValueError(f"Sequence step {idx + 1} 'parts' must contain non-empty strings")
            parts_list = list(raw_parts)
        else:
            raise ValueError(f"Sequence step {idx + 1} missing valid 'parts' list")
        if not parts_list:
            raise ValueError(f"Sequence step {idx + 1} has empty 'parts' list")
        step_dict["parts"] = parts_list

        if "outward" in raw:
            step_dict["outward"] = cli._parse_dir_vec3(raw["outward"], f"step[{idx + 1}].outward")
        elif "direction" in raw:
            step_dict["direction"] = cli._parse_dir_vec3(raw["direction"], f"step[{idx + 1}].direction")
        elif "dir" in raw:
            step_dict["outward"] = cli._parse_dir_vec3(raw["dir"], f"step[{idx + 1}].dir")
        else:
            raise ValueError(f"Sequence step {idx + 1} requires 'outward' or 'direction'")

        if "travel_mm" in raw:
            step_dict["travel_mm"] = cli._get_manifest_float(
                raw, "travel_mm", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        elif "travel" in raw:
            step_dict["travel_mm"] = cli._get_manifest_float(
                raw, "travel", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        else:
            step_dict["travel_mm"] = cli._validate_finite_float(
                default_travel_mm, f"step[{idx + 1}].travel_mm", min_val=0.0, strictly_greater=True
            )

        if "sliding" in raw and raw["sliding"] is not None:
            sl = raw["sliding"]
            if isinstance(sl, str):
                step_dict["sliding"] = [sl]
            elif isinstance(sl, list) and all(isinstance(s, str) and s.strip() for s in sl):
                step_dict["sliding"] = list(sl)
            else:
                raise ValueError(f"step[{idx + 1}].sliding must be a string or list of strings")
        if "sliding_step_mm" in raw and raw["sliding_step_mm"] is not None:
            step_dict["sliding_step_mm"] = cli._get_manifest_float(
                raw, "sliding_step_mm", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        steps_out.append(step_dict)
    return steps_out


def _run_sequence_check(
    parts_map: dict[str, GpuBvhPart],
    *,
    raw_steps: Sequence[Mapping[str, Any]],
    min_clearance: float = 0.0,
    default_travel: float = 200.0,
    welds: Sequence[Sequence[str]] | None = None,
    stop_on_first_failure: bool = False,
    manifest_label: str | None = None,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_clr = cli._validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    cli._validate_finite_float(default_travel, "--travel", min_val=0.0, strictly_greater=True)
    steps_norm = cli._normalize_sequence_steps(raw_steps, default_travel_mm=default_travel)

    try:
        res = cli.check_assembly_sequence_gpu(
            parts_map,
            steps_norm,
            min_clearance_mm=min_clr,
            chord_penetration_guard=preset.chord_penetration_guard,
            welds=welds,
            stop_on_first_failure=stop_on_first_failure,
            device=dev_arg,
        )
    except ModuleNotFoundError as exc:
        if "manifold3d" in str(exc).lower():
            raise ImportError(
                "Final-position overlap check in sequence requires `manifold3d`. "
                'Install with: pip install "runout[boolean]"'
            ) from exc
        raise

    if res.status == "checker_error":
        detail = "; ".join(res.problems) if res.problems else "Sequence checker error"
        raise ValueError(detail)

    n_steps = len(res.per_step)
    n_passed = sum(1 for s in res.per_step if s.passed)
    n_failed = n_steps - n_passed
    active_dev = next(iter(parts_map.values())).device if parts_map else cli.resolve_device(dev_arg)

    payload: dict[str, Any] = {
        "command": "sequence",
        "passed": bool(res.passed),
        "status": res.status,
        "device": active_dev,
        "precision": preset.name,
        "manifest": manifest_label,
        "min_clearance_required_mm": float(min_clr),
        "stop_on_first_failure": bool(stop_on_first_failure),
        "n_steps": n_steps,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "first_blocked_step": res.first_blocked_step,
        "blocked_by": res.blocked_by,
        "min_gap_mm": cli._json_float(res.min_gap_mm),
        "failure_t_mm": cli._json_float(res.failure_t_mm),
        "n_evals": res.n_evals,
        "gpu_evals": res.gpu_evals,
        "wall_ms": cli._json_float(res.wall_ms),
        "problems": list(res.problems),
        "steps": [
            {
                "step": st.step,
                "step_id": st.step_id,
                "passed": bool(st.passed),
                "status": st.status,
                "reason": st.reason,
                "moving": list(st.moving),
                "placed": list(st.placed),
                "outward": cli._json_vec3(st.outward),
                "blocked_by": st.blocked_by,
                "min_gap_mm": cli._json_float(st.min_gap_mm),
                "failure_t_mm": cli._json_float(st.failure_t_mm),
                "certified_travel_mm": cli._json_float(st.certified_travel_mm),
                "n_evals": st.n_evals,
                "gpu_evals": st.gpu_evals,
                "wall_ms": cli._json_float(st.wall_ms),
                "note": st.note,
            }
            for st in res.per_step
        ],
    }
    summary = f"{n_passed}/{n_steps} steps passed, min_gap={cli._fmt_float(res.min_gap_mm)} mm"
    return bool(res.passed), payload, summary


def _run_wall_check(
    part: GpuBvhPart,
    *,
    min_wall: float = 1.5,
    samples: int = 60_000,
    max_opening_deg: float = DEFAULT_WALL_OPENING_MAX_DEG,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_w = cli._validate_finite_float(min_wall, "--min-wall", min_val=0.0, strictly_greater=True)
    n_samp = cli._validate_bounded_count(
        samples, "--samples", max_count=cli._MAX_CLI_WALL_SAMPLES, bytes_per_item=64
    )
    max_open = cli._validate_finite_float(max_opening_deg, "--max-opening-deg", min_val=0.0, strictly_greater=True)
    if max_open >= 180.0:
        raise ValueError(f"--max-opening-deg must be in (0, 180), got {max_opening_deg!r}")

    res = cli.check_wall_thickness_gpu(
        part,
        min_wall_mm=min_w,
        n_samples=n_samp,
        max_opening_deg=max_open,
        device=dev_arg,
    )
    # Fail closed if zero valid opposing-wall rays hit (guards against open-sheet / inverted pass).
    passed = bool(res.passed) and (res.n_valid_hits > 0)

    payload: dict[str, Any] = {
        "command": "wall",
        "part": part.name,
        "passed": passed,
        "device": res.device,
        "precision": preset.name,
        "min_wall_mm": cli._json_float(res.min_wall_mm),
        "max_opening_deg": cli._json_float(res.max_opening_deg),
        "thinnest_measured_mm": cli._json_float(res.thinnest_measured_mm),
        "p01_mm": cli._json_float(res.p01_mm),
        "p05_mm": cli._json_float(res.p05_mm),
        "median_mm": cli._json_float(res.median_mm),
        "n_rays": res.n_rays,
        "n_valid_hits": res.n_valid_hits,
        "n_violations": res.n_violations,
        "violation_area_frac": cli._json_float(res.violation_area_frac),
        "slenderness_ratio": cli._json_float(res.slenderness_ratio),
        "worst_point_a": cli._json_vec3(res.worst_point_a),
        "worst_point_b": cli._json_vec3(res.worst_point_b),
        "wall_ms": cli._json_float(res.wall_ms),
    }
    summary = f"min_wall={cli._fmt_float(res.thinnest_measured_mm)} mm (req {min_w:.4f} mm)"
    return passed, payload, summary


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_swept(args: argparse.Namespace, out: TextIO) -> int:
    travel = cli._validate_finite_float(args.travel, "--travel", min_val=0.0, strictly_greater=True)
    min_clr = cli._validate_finite_float(args.min_clearance, "--min-clearance", min_val=0.0)
    res_mm: float | None = None
    if args.resolution is not None:
        res_mm = cli._validate_finite_float(args.resolution, "--resolution", min_val=0.0, strictly_greater=True)
    direction = cli._parse_dir_vec3(args.dir, "--dir")

    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    parts_map = cli._load_parts_from_paths(args.paths, preset=preset, device=dev_arg)

    if args.part in parts_map:
        moving: tuple[str, ...] = (args.part,)
    elif "," in args.part:
        candidates = tuple(tok.strip() for tok in args.part.split(",") if tok.strip())
        missing = [c for c in candidates if c not in parts_map]
        if not candidates or missing:
            raise ValueError(
                f"Part(s) {missing or [args.part]} not found. "
                f"Available parts: {', '.join(parts_map.keys())}"
            )
        moving = candidates
    else:
        raise ValueError(
            f"Part {args.part!r} not found. Available parts: {', '.join(parts_map.keys())}"
        )

    try:
        res = cli.check_removable_gpu(
            parts_map,
            moving,
            direction,
            travel_mm=travel,
            min_clearance_mm=min_clr,
            sliding_step_mm=res_mm,
            chord_penetration_guard=preset.chord_penetration_guard,
            device=dev_arg,
        )
    except ModuleNotFoundError as exc:
        if "manifold3d" in str(exc).lower():
            raise ImportError(
                "Final-position overlap check in swept requires optional dependency `manifold3d`. "
                'Install with: pip install "runout[boolean]"'
            ) from exc
        raise

    if res.status == "checker_error":
        raise ValueError(res.note or "Swept disassembly check error")

    payload: dict[str, Any] = {
        "command": "swept",
        "passed": bool(res.passed),
        "status": res.status,
        "reason": res.reason,
        "moving": list(res.moving),
        "placed": list(res.placed),
        "outward": [float(x) for x in res.outward],
        "blocked_by": res.blocked_by,
        "failure_t_mm": cli._json_float(res.failure_t_mm),
        "min_gap_mm": cli._json_float(res.min_gap_mm),
        "min_clearance_required_mm": float(min_clr),
        "resolution_mm": cli._json_float(res_mm),
        "certified_travel_mm": cli._json_float(res.certified_travel_mm),
        "n_evals": res.n_evals,
        "gpu_evals": res.gpu_evals,
        "wall_ms": cli._json_float(res.wall_ms),
        "note": res.note,
        "device": parts_map[moving[0]].device,
        "precision": preset.name,
    }

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if res.passed else f"FAIL ({res.reason or res.status})"
        dir_str = f"({res.outward[0]:.4f}, {res.outward[1]:.4f}, {res.outward[2]:.4f})"
        cli._emit_line(f"Status:     {status}", out)
        cli._emit_line(f"Part(s):    {', '.join(res.moving)} | Dir: {dir_str} | Travel: {travel:g} mm", out)
        if res.blocked_by is not None:
            cli._emit_line(
                f"Blocked by: {res.blocked_by} (failure_t={cli._fmt_float(res.failure_t_mm)} mm)",
                out,
            )
        else:
            cli._emit_line("Blocked by: none", out)
        cli._emit_line(
            f"Min gap:    {cli._fmt_float(res.min_gap_mm)} mm | "
            f"Evals: {res.n_evals} | Time: {res.wall_ms:.2f} ms",
            out,
        )
        if res.note:
            cli._emit_line(f"Note:       {res.note}", out)
    return 0 if res.passed else 1


def _cmd_sequence(args: argparse.Namespace, out: TextIO) -> int:
    if bool(args.manifest) == bool(args.init_manifest):
        raise ValueError("Specify exactly one of --manifest <build.json> or --init-manifest <out.json>")

    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    travel = cli._validate_finite_float(args.travel, "--travel", min_val=0.0, strictly_greater=True)

    parts_map = cli._load_parts_from_paths(args.paths, preset=preset, device=dev_arg)
    active_dev = next(iter(parts_map.values())).device if parts_map else cli.resolve_device(dev_arg)

    if args.init_manifest:
        raw_dir = args.dir if args.dir is not None else "0,0,1"
        dir_vec = cli._parse_dir_vec3(raw_dir, "--dir")
        u = np.asarray(dir_vec, dtype=np.float64)
        u = u / float(np.linalg.norm(u))
        min_clr = cli._validate_finite_float(
            0.0 if args.min_clearance is None else args.min_clearance,
            "--min-clearance",
            min_val=0.0,
        )
        # Order parts by ascending projection along outward withdrawal direction
        # so the lowest part acts as the stationary base and subsequent parts stack outward.
        ordered = sorted(
            parts_map.keys(),
            key=lambda n: (float(parts_map[n].origin_mm @ u), n),
        )
        base_parts = [ordered[0]] if len(ordered) >= 2 else []
        step_parts = ordered[1:] if len(ordered) >= 2 else ordered
        scaffold = {
            "schema_version": 1,
            "base": base_parts,
            "min_clearance_mm": float(min_clr),
            "welds": [],
            "steps": [
                {
                    "id": f"{idx + 1:03d}",
                    "parts": [pname],
                    "outward": [float(u[0]), float(u[1]), float(u[2])],
                    "travel_mm": float(travel),
                }
                for idx, pname in enumerate(step_parts)
            ],
        }
        out_path = Path(args.init_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(scaffold, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        payload_init: dict[str, Any] = {
            "command": "sequence",
            "action": "init_manifest",
            "passed": True,
            "manifest": str(out_path),
            "device": active_dev,
            "precision": preset.name,
            "n_parts": len(parts_map),
            "base": base_parts,
            "n_steps": len(scaffold["steps"]),
            "outward": [float(u[0]), float(u[1]), float(u[2])],
            "travel_mm": float(travel),
        }
        if args.json:
            cli._emit_json(payload_init, out)
        elif not args.quiet:
            cli._emit_line(
                f"Wrote sequence manifest: {out_path} "
                f"({len(scaffold['steps'])} steps, base={', '.join(base_parts) or 'none'})",
                out,
            )
        return 0

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sequence manifest not found: {manifest_path}")
    try:
        raw_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in sequence manifest {manifest_path}: {exc}") from exc

    welds: list[tuple[str, str]] | None = None
    manifest_min_clr = 0.0
    manifest_stop = False
    if isinstance(raw_doc, list):
        raw_steps = raw_doc
    elif isinstance(raw_doc, dict):
        if "steps" not in raw_doc or not isinstance(raw_doc["steps"], list):
            raise ValueError(f"Sequence manifest {manifest_path} must contain a 'steps' list")
        raw_steps = raw_doc["steps"]
        m_clr = cli._get_manifest_float(raw_doc, "min_clearance_mm", 0.0, "manifest", min_val=0.0)
        assert m_clr is not None
        manifest_min_clr = m_clr
        manifest_stop = cli._get_manifest_bool(raw_doc, "stop_on_first_failure", False, "manifest")
        if "welds" in raw_doc:
            welds = cli._validate_manifest_pair_list(raw_doc["welds"], "manifest.welds")
    else:
        raise ValueError(f"Sequence manifest {manifest_path} must be a JSON object or list of steps")

    eff_min_clr = manifest_min_clr if args.min_clearance is None else float(args.min_clearance)
    eff_stop = bool(args.stop_on_first_failure or manifest_stop)

    passed, payload, _ = cli._run_sequence_check(
        parts_map,
        raw_steps=raw_steps,
        min_clearance=eff_min_clr,
        default_travel=travel,
        welds=welds,
        stop_on_first_failure=eff_stop,
        manifest_label=str(manifest_path),
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(
            f"Status:     {status} ({payload['n_passed']}/{payload['n_steps']} steps passed, "
            f"device={payload['device']})",
            out,
        )
        cli._emit_line(
            f"Min gap:    {cli._fmt_float(payload['min_gap_mm'])} mm | "
            f"Evals: {payload['n_evals']} | Time: {cli._fmt_float(payload['wall_ms'], 2)} ms",
            out,
        )
        steps_out = payload["steps"]
        if steps_out:
            w_p = max(5, *(len(",".join(s["moving"])) for s in steps_out))
            cli._emit_line("", out)
            cli._emit_line(
                f"{'Step':<5}  {'Parts':<{w_p}}  {'Status':<6}  "
                f"{'Min Gap (mm)':>12}  {'Blocked By':<16}  Fail t (mm)",
                out,
            )
            cli._emit_line(
                f"{'-' * 5}  {'-' * w_p}  {'-' * 6}  "
                f"{'-' * 12}  {'-' * 16}  {'-' * 11}",
                out,
            )
            for s in steps_out:
                st = "PASS" if s["passed"] else "FAIL"
                cli._emit_line(
                    f"{str(s['step_id'] or s['step']):<5}  {','.join(s['moving']):<{w_p}}  "
                    f"{st:<6}  {cli._fmt_float(s['min_gap_mm']):>12}  "
                    f"{(s['blocked_by'] or 'none'):<16}  {cli._fmt_float(s['failure_t_mm'])}",
                    out,
                )
    return 0 if passed else 1


def _cmd_wall(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = cli._normalize_device_arg(args.device)
    preset = cli._resolve_cli_precision(args.precision)
    part = cli._load_single_part(args.file, preset=preset, device=dev_arg)

    passed, payload, _ = cli._run_wall_check(
        part,
        min_wall=args.min_wall,
        samples=args.samples,
        max_opening_deg=args.max_opening_deg,
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        cli._emit_line(f"Status:     {status} (part={part.name}, device={payload['device']})", out)
        cli._emit_line(
            f"Min wall:   {cli._fmt_float(payload['thinnest_measured_mm'])} mm "
            f"(req: {args.min_wall:.4f} mm)",
            out,
        )
        cli._emit_line(
            f"p05 / med:  {cli._fmt_float(payload['p05_mm'])} mm / {cli._fmt_float(payload['median_mm'])} mm",
            out,
        )
        vfrac = payload["violation_area_frac"] or 0.0
        cli._emit_line(
            f"Violations: {payload['n_violations']} / {payload['n_valid_hits']} valid hits "
            f"(area frac: {vfrac * 100.0:.2f}%)",
            out,
        )
        cli._emit_line(f"Time:       {cli._fmt_float(payload['wall_ms'], 2)} ms", out)
    return 0 if passed else 1
