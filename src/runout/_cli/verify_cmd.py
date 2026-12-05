"""Load verification manifests and run their static, sequence, pose, and wall gates."""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from ..part import GpuBvhPart
from ..types import PrecisionPreset
from . import _compat as cli


def _get_manifest_int(
    mapping: Mapping[str, Any],
    key: str,
    default: int | None,
    context: str,
    *,
    allow_none: bool = False,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be an integer, got null")
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"{context}.{key} must be an integer, got {type(val).__name__} ({val!r})"
        )
    if min_val is not None and val < min_val:
        raise ValueError(f"{context}.{key} must be >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{context}.{key} must be <= {max_val}, got {val!r}")
    return val


def _get_manifest_str(
    mapping: Mapping[str, Any],
    key: str,
    default: str | None,
    context: str,
    *,
    allow_none: bool = False,
    non_empty: bool = True,
) -> str | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be a string, got null")
    if not isinstance(val, str):
        raise ValueError(
            f"{context}.{key} must be a string, got {type(val).__name__} ({val!r})"
        )
    if non_empty and not val.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return val


def _resolve_manifest_path(base_dir: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _load_manifest_parts(
    spec: Any,
    base_dir: Path,
    *,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> dict[str, GpuBvhPart]:
    if spec is None:
        return {}
    if isinstance(spec, str):
        if not spec.strip():
            raise ValueError("Manifest 'parts'/'paths' string must be non-empty")
        return cli._load_parts_from_paths(
            [cli._resolve_manifest_path(base_dir, spec)],
            preset=preset,
            device=dev_arg,
        )
    if isinstance(spec, Mapping):
        parts: dict[str, GpuBvhPart] = {}
        for pname, raw_p in spec.items():
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError(f"Manifest parts key must be a non-empty string, got {pname!r}")
            if not isinstance(raw_p, str) or not raw_p.strip():
                raise ValueError(f"Manifest parts[{pname!r}] path must be a non-empty string, got {raw_p!r}")
            fp = cli._resolve_manifest_path(base_dir, raw_p)
            parts[pname] = cli._load_single_part(fp, name=pname, preset=preset, device=dev_arg)
        return parts
    if isinstance(spec, list):
        resolved: list[Path] = []
        for idx, item in enumerate(spec):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Manifest parts[{idx}] must be a non-empty path string, got {item!r}")
            resolved.append(cli._resolve_manifest_path(base_dir, item))
        return cli._load_parts_from_paths(resolved, preset=preset, device=dev_arg)
    raise ValueError(f"Unsupported 'parts'/'paths' specification in manifest: {type(spec).__name__}")


def _cmd_verify(args: argparse.Namespace, out: TextIO) -> int:
    t_suite = time.perf_counter()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Verify manifest not found: {manifest_path}")
    base_dir = manifest_path.resolve().parent

    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in verify manifest {manifest_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("Verify manifest root must be a JSON object")

    raw_gates = doc.get("gates")
    if not isinstance(raw_gates, list) or not raw_gates:
        raise ValueError("Verify manifest must contain a non-empty 'gates' list")

    raw_suite_name = cli._get_manifest_str(doc, "name", None, "manifest", allow_none=True, non_empty=False)
    if not raw_suite_name:
        raw_suite_name = cli._get_manifest_str(doc, "suite", None, "manifest", allow_none=True, non_empty=False)
    suite_name = raw_suite_name or manifest_path.stem

    if args.precision is not None:
        eff_precision_name: str = args.precision
    else:
        p_doc = cli._get_manifest_str(doc, "precision", "standard", "manifest")
        assert p_doc is not None
        eff_precision_name = p_doc
    preset = cli._resolve_cli_precision(eff_precision_name)

    if args.device != "auto":
        raw_dev: str = args.device
    else:
        d_doc = cli._get_manifest_str(doc, "device", "auto", "manifest")
        assert d_doc is not None
        raw_dev = d_doc
    dev_arg = cli._normalize_device_arg(raw_dev)

    suite_parts_spec = doc.get("parts", doc.get("paths"))
    suite_parts = cli._load_manifest_parts(suite_parts_spec, base_dir, preset=preset, dev_arg=dev_arg)
    active_dev = next(iter(suite_parts.values())).device if suite_parts else cli.resolve_device(dev_arg)

    gate_reports: list[dict[str, Any]] = []
    n_passed = 0
    n_failed = 0
    n_skipped = 0
    halted = False

    for idx, gate in enumerate(raw_gates):
        g_ctx = f"gates[{idx}]"
        if not isinstance(gate, dict):
            raise ValueError(f"Gate #{idx + 1} in verify manifest must be a JSON object")
        raw_g_type = cli._get_manifest_str(gate, "type", "", g_ctx, non_empty=False)
        assert raw_g_type is not None
        g_type = raw_g_type.strip().lower()
        if g_type not in ("static", "sequence", "poses", "wall"):
            raise ValueError(
                f"Gate #{idx + 1} has unsupported type {g_type!r}; "
                "expected one of: static, sequence, poses, wall"
            )
        raw_g_name = cli._get_manifest_str(gate, "name", None, g_ctx, allow_none=True, non_empty=False)
        g_name = raw_g_name or f"{g_type}_{idx + 1}"
        g_ctx = f"gate[{g_name}]"
        enabled = cli._get_manifest_bool(gate, "enabled", True, g_ctx)

        if not enabled:
            n_skipped += 1
            gate_reports.append(
                {
                    "name": g_name,
                    "type": g_type,
                    "status": "skipped",
                    "passed": None,
                    "elapsed_ms": 0.0,
                    "summary": "disabled",
                    "result": None,
                }
            )
            continue

        if halted:
            n_skipped += 1
            gate_reports.append(
                {
                    "name": g_name,
                    "type": g_type,
                    "status": "skipped",
                    "passed": None,
                    "elapsed_ms": 0.0,
                    "summary": "skipped (--fail-fast)",
                    "result": None,
                }
            )
            continue

        tg0 = time.perf_counter()
        g_parts_spec = gate.get("parts", gate.get("paths"))
        g_parts = (
            cli._load_manifest_parts(g_parts_spec, base_dir, preset=preset, dev_arg=dev_arg)
            if g_parts_spec is not None
            else suite_parts
        )

        if g_type == "static":
            if not g_parts:
                raise ValueError(f"Gate {g_name!r} (static) requires suite or gate 'parts'/'paths'")
            exp_raw = cli._get_manifest_str(gate, "export_clash", None, g_ctx, allow_none=True)
            exp_path = cli._resolve_manifest_path(base_dir, exp_raw) if exp_raw else None
            skip_p = (
                cli._validate_manifest_pair_list(gate["skip_pairs"], f"{g_ctx}.skip_pairs")
                if "skip_pairs" in gate
                else []
            )
            st_min_clr = cli._get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert st_min_clr is not None
            st_max_dist = cli._get_manifest_float(
                gate, "max_dist_mm", None, g_ctx, allow_none=True, min_val=0.0
            )
            st_top = cli._get_manifest_int(gate, "top", None, g_ctx, allow_none=True, min_val=1)
            g_ok, g_res, g_sum = cli._run_static_check(
                g_parts,
                min_clearance=st_min_clr,
                max_dist=st_max_dist,
                only_failures=cli._get_manifest_bool(gate, "only_failures", False, g_ctx),
                top=st_top,
                export_clash=exp_path,
                no_volume=cli._get_manifest_bool(gate, "no_volume", False, g_ctx),
                skip_pairs=skip_p,
                preset=preset,
                dev_arg=dev_arg,
            )

        elif g_type == "sequence":
            if not g_parts:
                raise ValueError(f"Gate {g_name!r} (sequence) requires suite or gate 'parts'/'paths'")
            seq_manifest = cli._get_manifest_str(gate, "manifest", None, g_ctx, allow_none=True)
            welds = (
                cli._validate_manifest_pair_list(gate["welds"], f"{g_ctx}.welds")
                if "welds" in gate
                else None
            )
            seq_min_clr = cli._get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert seq_min_clr is not None
            seq_stop = cli._get_manifest_bool(gate, "stop_on_first_failure", False, g_ctx)
            seq_travel = cli._get_manifest_float(
                gate, "travel_mm", 200.0, g_ctx, min_val=0.0, strictly_greater=True
            )
            assert seq_travel is not None
            if seq_manifest:
                sm_path = cli._resolve_manifest_path(base_dir, seq_manifest)
                if not sm_path.is_file():
                    raise FileNotFoundError(f"Gate {g_name!r} sequence manifest not found: {sm_path}")
                try:
                    sm_doc = json.loads(sm_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in gate {g_name!r} manifest {sm_path}: {exc}") from exc
                if isinstance(sm_doc, list):
                    raw_steps = sm_doc
                elif isinstance(sm_doc, dict) and isinstance(sm_doc.get("steps"), list):
                    raw_steps = sm_doc["steps"]
                    if "min_clearance_mm" not in gate and "min_clearance_mm" in sm_doc:
                        sm_clr = cli._get_manifest_float(
                            sm_doc, "min_clearance_mm", 0.0, f"{g_ctx}.manifest", min_val=0.0
                        )
                        assert sm_clr is not None
                        seq_min_clr = sm_clr
                    if welds is None and "welds" in sm_doc:
                        welds = cli._validate_manifest_pair_list(sm_doc["welds"], f"{g_ctx}.manifest.welds")
                else:
                    raise ValueError(f"Invalid sequence manifest format in {sm_path}")
                seq_label: str | None = str(sm_path)
            else:
                raw_steps = gate.get("steps")
                if not isinstance(raw_steps, list):
                    raise ValueError(f"Gate {g_name!r} (sequence) requires 'steps' list or 'manifest'")
                seq_label = None
            g_ok, g_res, g_sum = cli._run_sequence_check(
                g_parts,
                raw_steps=raw_steps,
                min_clearance=seq_min_clr,
                default_travel=seq_travel,
                welds=welds,
                stop_on_first_failure=seq_stop,
                manifest_label=seq_label,
                preset=preset,
                dev_arg=dev_arg,
            )

        elif g_type == "poses":
            if "file_a" in gate:
                fa_s = cli._get_manifest_str(gate, "file_a", None, g_ctx)
                assert fa_s is not None
                pa = cli._load_single_part(
                    cli._resolve_manifest_path(base_dir, fa_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part_a" in gate:
                pname_a = cli._get_manifest_str(gate, "part_a", None, g_ctx)
                assert pname_a is not None
                if pname_a not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part_a {pname_a!r} not found in loaded parts")
                pa = g_parts[pname_a]
            else:
                raise ValueError(f"Gate {g_name!r} (poses) requires 'part_a' or 'file_a'")

            if "file_b" in gate:
                fb_s = cli._get_manifest_str(gate, "file_b", None, g_ctx)
                assert fb_s is not None
                pb = cli._load_single_part(
                    cli._resolve_manifest_path(base_dir, fb_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part_b" in gate:
                pname_b = cli._get_manifest_str(gate, "part_b", None, g_ctx)
                assert pname_b is not None
                if pname_b not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part_b {pname_b!r} not found in loaded parts")
                pb = g_parts[pname_b]
            else:
                raise ValueError(f"Gate {g_name!r} (poses) requires 'part_b' or 'file_b'")

            tb_arr: np.ndarray | None = None
            if "transforms" in gate and gate["transforms"] is not None:
                p_mode = "transforms"
                t_raw = gate["transforms"]
                if isinstance(t_raw, str):
                    ta_arr = cli._load_array_from_file(
                        cli._resolve_manifest_path(base_dir, t_raw),
                        ("transforms_a", "transforms", "T_a", "matrices", "arr_0"),
                    )
                else:
                    ta_arr = cli._validate_rigid_batch(t_raw, f"{g_ctx}.transforms")
                if "transforms_b" in gate and gate["transforms_b"] is not None:
                    tb_raw = gate["transforms_b"]
                    if isinstance(tb_raw, str):
                        tb_arr = cli._load_array_from_file(
                            cli._resolve_manifest_path(base_dir, tb_raw),
                            ("transforms_b", "T_b", "transforms", "matrices", "arr_0"),
                        )
                    else:
                        tb_arr = cli._validate_rigid_batch(tb_raw, f"{g_ctx}.transforms_b")
            elif "rotate_axis" in gate or "angles" in gate:
                if "rotate_axis" not in gate or "angles" not in gate:
                    raise ValueError(f"Gate {g_name!r} (poses) requires both 'rotate_axis' and 'angles'")
                p_mode = "rotate"
                ax_u = cli._parse_axis_vec3(gate["rotate_axis"], f"{g_ctx}.rotate_axis")
                ang_deg = cli._parse_angles_spec(gate["angles"])
                piv = cli._parse_vec3(gate["pivot"], f"{g_ctx}.pivot") if gate.get("pivot") is not None else (0.0, 0.0, 0.0)
                ta_arr = cli._build_rotation_sweep_transforms(ax_u, ang_deg, piv)
            elif "translate" in gate:
                p_mode = "translate"
                delta = cli._parse_vec3(gate["translate"], f"{g_ctx}.translate")
                if "steps" not in gate:
                    raise ValueError(f"Gate {g_name!r} (poses) with 'translate' requires 'steps'")
                p_steps = cli._get_manifest_int(gate, "steps", None, g_ctx, min_val=1)
                assert p_steps is not None
                ta_arr = cli._build_translation_sweep_transforms(delta, p_steps)
            else:
                raise ValueError(
                    f"Gate {g_name!r} (poses) requires 'transforms', 'rotate_axis'+'angles', or 'translate'+'steps'"
                )

            pos_min_clr = cli._get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert pos_min_clr is not None
            pos_max_dist = cli._get_manifest_float(
                gate, "max_dist_mm", None, g_ctx, allow_none=True, min_val=0.0
            )
            g_ok, g_res, g_sum = cli._run_poses_check(
                pa,
                pb,
                transforms_a=ta_arr,
                transforms_b=tb_arr,
                mode=p_mode,
                min_clearance=pos_min_clr,
                max_dist=pos_max_dist,
                preset=preset,
            )

        else:  # wall
            if "file" in gate:
                wf_s = cli._get_manifest_str(gate, "file", None, g_ctx)
                assert wf_s is not None
                w_part = cli._load_single_part(
                    cli._resolve_manifest_path(base_dir, wf_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part" in gate:
                w_name = cli._get_manifest_str(gate, "part", None, g_ctx)
                assert w_name is not None
                if w_name not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part {w_name!r} not found in loaded parts")
                w_part = g_parts[w_name]
            else:
                raise ValueError(f"Gate {g_name!r} (wall) requires 'part' or 'file'")
            w_min = cli._get_manifest_float(
                gate, "min_wall_mm", 1.5, g_ctx, min_val=0.0, strictly_greater=True
            )
            w_samp = cli._get_manifest_int(gate, "samples", 60_000, g_ctx, min_val=1)
            w_open = cli._get_manifest_float(
                gate,
                "max_opening_deg",
                cli.DEFAULT_WALL_OPENING_MAX_DEG,
                g_ctx,
                min_val=0.0,
                strictly_greater=True,
            )
            assert w_min is not None and w_samp is not None and w_open is not None
            g_ok, g_res, g_sum = cli._run_wall_check(
                w_part,
                min_wall=w_min,
                samples=w_samp,
                max_opening_deg=w_open,
                preset=preset,
                dev_arg=dev_arg,
            )

        g_ms = (time.perf_counter() - tg0) * 1.0e3
        if g_ok:
            n_passed += 1
        else:
            n_failed += 1
            if args.fail_fast:
                halted = True

        gate_reports.append(
            {
                "name": g_name,
                "type": g_type,
                "status": "pass" if g_ok else "fail",
                "passed": bool(g_ok),
                "elapsed_ms": cli._json_float(g_ms),
                "summary": g_sum,
                "result": g_res,
            }
        )

    suite_ms = (time.perf_counter() - t_suite) * 1.0e3
    suite_passed = n_failed == 0
    n_enabled_ran = n_passed + n_failed

    payload: dict[str, Any] = {
        "command": "verify",
        "suite": suite_name,
        "manifest": str(manifest_path),
        "passed": suite_passed,
        "device": active_dev,
        "precision": preset.name,
        "fail_fast": bool(args.fail_fast),
        "n_gates": len(gate_reports),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_skipped": n_skipped,
        "elapsed_ms": cli._json_float(suite_ms),
        "gates": gate_reports,
    }

    if args.json:
        cli._emit_json(payload, out)
    elif not args.quiet:
        st_str = "PASS" if suite_passed else "FAIL"
        cli._emit_line(f"Suite:  {suite_name} (device={active_dev}, precision={preset.name})", out)
        cli._emit_line(
            f"Status: {st_str} ({n_passed}/{n_enabled_ran} gates passed, "
            f"{n_failed} failed, {n_skipped} skipped) | Time: {suite_ms:.2f} ms",
            out,
        )
        cli._emit_line("", out)
        w_g = max(4, *(len(g["name"]) for g in gate_reports))
        cli._emit_line(f"{'Gate':<{w_g}}  {'Type':<8}  {'Status':<6}  {'Time (ms)':>9}  Summary", out)
        cli._emit_line(f"{'-' * w_g}  {'-' * 8}  {'-' * 6}  {'-' * 9}  {'-' * 36}", out)
        for g in gate_reports:
            st = "PASS" if g["status"] == "pass" else ("FAIL" if g["status"] == "fail" else "SKIP")
            cli._emit_line(
                f"{g['name']:<{w_g}}  {g['type']:<8}  {st:<6}  "
                f"{cli._fmt_float(g['elapsed_ms'], 2):>9}  {g['summary']}",
                out,
            )
    return 0 if suite_passed else 1
