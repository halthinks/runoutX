"""Argument parser and exit-code handling for the Runout CLI."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import _compat as cli


def _add_common_output_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cuda:0, cpu, or numpy (default: auto).",
    )
    p.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON output.")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress human-readable stdout.")


def _add_precision_flag(p: argparse.ArgumentParser, *, default: str | None = "standard") -> None:
    p.add_argument(
        "--precision",
        choices=cli._precision_choices(),
        default=default,
        help="Precision preset: draft, standard, fine, metrology (plus legacy strict, press_fit).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="runout",
        description="FP64-exact GPU/CPU CAD assembly clearance, swept disassembly, kinematics, and wall-thickness CLI.",
    )
    parser.add_argument("--version", "-V", action="version", version=f"runout {cli.__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="Probe runtime device, optional backends, and FP64 self-test.")
    cli._add_common_output_flags(p_doc)
    p_doc.set_defaults(handler=cli._cmd_doctor)

    # 2. info
    p_info = sub.add_parser("info", help="Print per-part triangle counts, watertightness, volume, and AABB.")
    p_info.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    cli._add_precision_flag(p_info)
    cli._add_common_output_flags(p_info)
    p_info.set_defaults(handler=cli._cmd_info)

    # 3. check
    p_chk = sub.add_parser("check", help="Check static multi-part assembly clearances and overlaps.")
    p_chk.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_chk.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_chk.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    p_chk.add_argument("--only-failures", action="store_true", help="Show/return only failing pairs.")
    p_chk.add_argument("--top", type=int, default=None, metavar="N", help="Show/return only the N tightest pairs.")
    p_chk.add_argument("--all-witnesses", action="store_true", help="Compute FP64 witness points for all emitted pairs (default: failures + 10 closest).")
    p_chk.add_argument("--export-clash", default=None, metavar="PATH", help="Export merged 3D binary STL of colliding pairs.")
    p_chk.add_argument("--no-volume", action="store_true", help="Skip manifold3d boolean overlap volume escalation.")
    cli._add_precision_flag(p_chk)
    cli._add_common_output_flags(p_chk)
    p_chk.set_defaults(handler=cli._cmd_check)

    # 4. pair
    p_pair = sub.add_parser("pair", help="Exact single-pair distance, penetration, and witness points.")
    p_pair.add_argument("file_a", help="Path to first .step/.stp/.stl/.obj part.")
    p_pair.add_argument("file_b", help="Path to second .step/.stp/.stl/.obj part.")
    p_pair.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_pair.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    p_pair.add_argument("--offset-a", default=None, metavar="DX,DY,DZ", help="Translation offset for file_a in mm.")
    p_pair.add_argument("--offset-b", default=None, metavar="DX,DY,DZ", help="Translation offset for file_b in mm.")
    p_pair.add_argument("--transform-a", default=None, metavar="PATH_OR_JSON", help="4x4 rigid SE(3) transform for file_a.")
    p_pair.add_argument("--transform-b", default=None, metavar="PATH_OR_JSON", help="4x4 rigid SE(3) transform for file_b.")
    p_pair.add_argument("--export-clash", default=None, metavar="PATH", help="Export 3D binary STL clash solid if colliding.")
    p_pair.add_argument("--no-volume", action="store_true", help="Skip manifold3d boolean overlap volume escalation.")
    cli._add_precision_flag(p_pair)
    cli._add_common_output_flags(p_pair)
    p_pair.set_defaults(handler=cli._cmd_pair)

    # 5. swept
    p_sw = sub.add_parser("swept", help="Verify continuous zero-tunneling linear withdrawal of a part.")
    p_sw.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_sw.add_argument("--part", required=True, help="Moving part name (or comma-separated names) to withdraw.")
    p_sw.add_argument("--dir", required=True, metavar="DX,DY,DZ", help="Outward withdrawal direction vector as dx,dy,dz.")
    p_sw.add_argument("--travel", type=float, default=200.0, help="Minimum withdrawal travel distance in mm (default: 200.0).")
    p_sw.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance along path in mm (default: 0.0).")
    p_sw.add_argument("--resolution", type=float, default=None, help="Optional sweep/sliding step resolution in mm.")
    cli._add_precision_flag(p_sw)
    cli._add_common_output_flags(p_sw)
    p_sw.set_defaults(handler=cli._cmd_swept)

    # 6. sequence
    p_seq = sub.add_parser("sequence", help="Verify multi-step assembly build order or scaffold a manifest.")
    p_seq.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_seq.add_argument("--manifest", default=None, metavar="BUILD_JSON", help="Path to sequence manifest JSON.")
    p_seq.add_argument("--init-manifest", default=None, metavar="OUT_JSON", help="Write a starter sequence manifest JSON.")
    p_seq.add_argument("--dir", default=None, metavar="DX,DY,DZ", help="Default outward direction for --init-manifest (default: 0,0,1).")
    p_seq.add_argument("--travel", type=float, default=200.0, help="Default travel distance in mm (default: 200.0).")
    p_seq.add_argument("--min-clearance", type=float, default=None, help="Minimum required clearance in mm (overrides manifest).")
    p_seq.add_argument("--stop-on-first-failure", action="store_true", help="Stop evaluating after the first failing step.")
    cli._add_precision_flag(p_seq)
    cli._add_common_output_flags(p_seq)
    p_seq.set_defaults(handler=cli._cmd_sequence)

    # 7. poses
    p_pos = sub.add_parser("poses", help="Batched SE(3) pose sweep between two parts.")
    p_pos.add_argument("file_a", help="Path to moving part .step/.stp/.stl/.obj file.")
    p_pos.add_argument("file_b", help="Path to reference part .step/.stp/.stl/.obj file.")
    p_pos.add_argument("--transforms", default=None, metavar="PATH", help="Path to .npz/.npy/.json (N,4,4) transforms for file_a.")
    p_pos.add_argument("--transforms-b", default=None, metavar="PATH", help="Optional .npz/.npy/.json (N,4,4) transforms for file_b.")
    p_pos.add_argument("--rotate-axis", default=None, metavar="AXIS", help="Rotation axis (x, y, z, or dx,dy,dz).")
    p_pos.add_argument("--angles", default=None, metavar="S,E,N", help="Rotation angles start,end,count in degrees (e.g. 0,360,180).")
    p_pos.add_argument("--pivot", default=None, metavar="PX,PY,PZ", help="Rotation pivot in mm (default: 0,0,0).")
    p_pos.add_argument("--translate", default=None, metavar="DX,DY,DZ", help="Total linear translation vector in mm.")
    p_pos.add_argument("--steps", type=int, default=None, metavar="N", help="Number of poses for --translate sweep.")
    p_pos.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_pos.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    cli._add_precision_flag(p_pos)
    cli._add_common_output_flags(p_pos)
    p_pos.set_defaults(handler=cli._cmd_poses)

    # 8. wall
    p_wall = sub.add_parser("wall", help="Dense inward-normal ray-cast wall-thickness scan on one part.")
    p_wall.add_argument("file", help="Path to a .step/.stp/.stl/.obj part file.")
    p_wall.add_argument("--min-wall", type=float, default=1.5, help="Minimum allowed wall thickness in mm (default: 1.5).")
    p_wall.add_argument("--samples", type=int, default=60_000, help="Number of stratified surface ray samples (default: 60000).")
    p_wall.add_argument(
        "--max-opening-deg",
        type=float,
        default=cli.DEFAULT_WALL_OPENING_MAX_DEG,
        help=f"Maximum opposing-wall normal opening angle in degrees (default: {cli.DEFAULT_WALL_OPENING_MAX_DEG:g}).",
    )
    cli._add_precision_flag(p_wall)
    cli._add_common_output_flags(p_wall)
    p_wall.set_defaults(handler=cli._cmd_wall)

    # 9. verify
    p_ver = sub.add_parser("verify", help="Run a declarative multi-gate verification manifest JSON.")
    p_ver.add_argument("manifest", help="Path to verification manifest JSON file.")
    p_ver.add_argument("--fail-fast", action="store_true", help="Stop after the first failing gate.")
    cli._add_precision_flag(p_ver, default=None)
    cli._add_common_output_flags(p_ver)
    p_ver.set_defaults(handler=cli._cmd_verify)

    # 10. convert
    p_conv = sub.add_parser("convert", help="Convert .step/.stp, .obj, or ASCII .stl to binary .stl.")
    p_conv.add_argument("input", help="Path to input .step/.stp/.stl/.obj file.")
    p_conv.add_argument("output", help="Path to output binary .stl file.")
    cli._add_precision_flag(p_conv)
    cli._add_common_output_flags(p_conv)
    p_conv.set_defaults(handler=cli._cmd_convert)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit code 0 (PASS/OK), 1 (FAIL), or 2 (usage/input/dep error)."""
    parser = cli._build_parser()
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    clean_argv = cli._preprocess_argv(raw_argv)

    try:
        args = parser.parse_args(clean_argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 2

    try:
        with cli._isolated_execution() as out_stream:
            return int(args.handler(args, out_stream))
    except KeyboardInterrupt:
        print("Error: Interrupted", file=sys.stderr)
        return 130
    except ImportError as exc:
        print(f"Error: {cli._enrich_import_error(exc)}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
