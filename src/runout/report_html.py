"""Render Runout verification results as offline, standalone HTML5."""
from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable, Sequence

_STYLE = """
:root { color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif; }
body { max-width: 75rem; margin: 0 auto; padding: 1.25rem; }
h1, h2, h3 { line-height: 1.2; margin-top: 1.4em; }
.table { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1rem; }
th, td { border-bottom: 1px solid GrayText; padding: .45rem .6rem; text-align: left; }
th { font-weight: 650; }
td { overflow-wrap: anywhere; }
"""


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    if isinstance(value, (list, tuple)):
        return ", ".join(_text(item) for item in value) or "—"
    return html.escape(str(value), quote=True)


def _status(row: Mapping[str, Any]) -> str:
    if row.get("passed") is True:
        return "PASS"
    if row.get("passed") is False:
        return "FAIL"
    if row.get("status") == "skipped":
        return "SKIPPED"
    return "Not evaluated"


def _table(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    head = "".join(f'<th scope="col">{_text(name)}</th>' for name in columns)
    body = "".join("<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    if not body:
        return "<p>No findings reported.</p>"
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _rows(payload: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    rows = payload.get(key)
    return [row for row in rows if isinstance(row, Mapping)] if isinstance(rows, (list, tuple)) else []


def _findings(payload: Mapping[str, Any]) -> str:
    sections: list[str] = []
    command = payload.get("command")
    if "pairs" in payload or command == "check":
        sections.append("<h3>Static pairs</h3>" + _table(
            ("Part A", "Part B", "Result", "Signed clearance (mm)", "Required (mm)", "Overlap (mm³)", "Decision"),
            ((row.get("part_a"), row.get("part_b"), _status(row), row.get("signed_clearance_mm"),
              payload.get("min_clearance_required_mm"), row.get("overlap_mm3"), row.get("decided_by"))
             for row in _rows(payload, "pairs")),
        ))
    if command in ("swept", "sequence") or any(key in payload for key in ("steps", "per_step", "moving")):
        if "steps" in payload or "per_step" in payload:
            steps = _rows(payload, "steps" if "steps" in payload else "per_step")
        else:
            steps = [payload]
        sections.append("<h3>Swept steps</h3>" + _table(
            ("Step", "Moving", "Result", "Blocker", "Min. gap (mm)", "Required (mm)",
             "Failure travel (mm)", "Certified travel (mm)", "Reason", "Note"),
            ((row.get("step_id") or row.get("step") or idx, row.get("moving"), _status(row),
              row.get("blocked_by"), row.get("min_gap_mm"), payload.get("min_clearance_required_mm"),
              row.get("failure_t_mm"), row.get("certified_travel_mm"), row.get("reason"), row.get("note"))
             for idx, row in enumerate(steps, start=1)),
        ))
    if command == "wall" or "thinnest_measured_mm" in payload:
        sections.append("<h3>Wall thickness</h3>" + _table(
            ("Part", "Result", "Minimum measured (mm)", "Required (mm)", "Valid hits", "Violations", "Violation area fraction"),
            [(payload.get("part"), _status(payload), payload.get("thinnest_measured_mm"), payload.get("min_wall_mm"),
              payload.get("n_valid_hits"), payload.get("n_violations"), payload.get("violation_area_frac"))],
        ))
    if command == "poses":
        sections.append("<h3>Discrete poses</h3>" + _table(
            ("Part A", "Part B", "Result", "Poses", "Worst clearance (mm)", "Required (mm)", "Failed pose indices"),
            [(payload.get("part_a"), payload.get("part_b"), _status(payload), payload.get("n_poses"),
              payload.get("min_clearance_mm"), payload.get("min_clearance_required_mm"),
              payload.get("failed_pose_indices"))],
        ))
    return "\n".join(sections)


def generate_html_report(payload: Mapping[str, Any], *, title: str = "Runout verification report") -> str:
    """Render a CLI, MCP, or ``to_dict()`` result. Nonfinite/missing values display as dashes."""
    if not isinstance(payload, Mapping):
        raise ValueError("Report payload must be a JSON object")
    safe_title = _text(title)
    overview = _table(("Suite or command", "Result", "Device"), [
        (payload.get("suite", payload.get("command")), _status(payload), payload.get("device")),
    ])
    sections = [_findings(payload)]
    for gate in _rows(payload, "gates"):
        heading = f'<h2>{_text(gate.get("name"))} ({_text(gate.get("type"))})</h2>'
        summary = f'<p><strong>{_status(gate)}</strong> — {_text(gate.get("summary"))}</p>'
        data = gate.get("result")
        sections.append(heading + summary + (_findings(data) if isinstance(data, Mapping) else ""))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{safe_title}</title>
<style>{_STYLE}</style>
</head>
<body><main>
<h1>{safe_title}</h1>
{overview}
{''.join(sections)}
</main></body>
</html>
"""


def write_html_report(payload: Mapping[str, Any], path: str | Path, *, title: str = "Runout verification report") -> Path:
    """Write a UTF-8 report and return its path."""
    output = Path(path)
    output.write_text(generate_html_report(payload, title=title), encoding="utf-8")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Runout CLI JSON as a standalone HTML report.")
    parser.add_argument("input", type=Path, help="Path to CLI --json output.")
    parser.add_argument("output", type=Path, help="Destination HTML file.")
    args = parser.parse_args(argv)
    try:
        write_html_report(json.loads(args.input.read_text(encoding="utf-8")), args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
