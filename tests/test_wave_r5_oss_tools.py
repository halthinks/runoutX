"""Deterministic integration coverage for the Wave R5 OSS entry points."""
from __future__ import annotations

import json
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

import runout
from runout.mcp_server import handle_jsonrpc_message
from runout.report_html import generate_html_report, write_html_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def numpy_backend(monkeypatch):
    monkeypatch.setenv("RUNOUT_DISABLE_WARP", "1")


def _rpc(method, params=None, *, request_id=17):
    request = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    reply = handle_jsonrpc_message(request)
    assert reply["jsonrpc"] == "2.0"
    assert reply["id"] == request_id
    return reply


def _call(tool, *, is_error=False, **arguments):
    reply = _rpc("tools/call", {"name": f"runout_{tool}", "arguments": {"device": "numpy", **arguments}})
    result = reply["result"]
    assert result["isError"] is is_error
    item, = result["content"]
    assert item["type"] == "text"
    return json.loads(item["text"])


def _box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64), np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)


def _radial_solid(radius, z0, z1, *, bore=None, n=16):
    """Oriented closed cylinder or annulus without optional CAD/boolean packages."""
    theta = np.arange(n) * (2 * np.pi / n)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    vertices = [[x * rad, y * rad, z] for rad in ([radius] if bore is None else [radius, bore])
                for z in (z0, z1) for x, y in circle]
    faces = []

    def quad(a, b, c, d):
        faces.extend([(a, b, c), (a, c, d)])

    if bore is None:
        vertices.extend([[0, 0, z0], [0, 0, z1]])
    for i in range(n):
        j = (i + 1) % n
        quad(i, j, j + n, i + n)
        if bore is None:
            faces.extend([(2 * n, j, i), (2 * n + 1, i + n, j + n)])
        else:
            quad(i + 2 * n, i + 3 * n, j + 3 * n, j + 2 * n)
            quad(i, i + 2 * n, j + 2 * n, j)
            quad(i + n, j + n, j + 3 * n, i + 3 * n)
    return np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.int32)


def _stl(directory, name, mesh):
    path = directory / f"{name}.stl"
    runout.write_binary_stl(path, *mesh)
    return str(path)


def test_mcp_initialize_and_tools_list():
    initialized = _rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                      "clientInfo": {"name": "pytest", "version": "1"}}, request_id="handshake")
    assert initialized["result"] == {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                                     "serverInfo": {"name": "runout-mcp", "version": runout.__version__}}
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _rpc("ping")["result"] == {}
    tools = _rpc("tools/list")["result"]["tools"]
    required = {"doctor": set(), "info": {"paths"}, "check": {"paths"},
                "swept": {"paths", "moving", "outward"}, "wall": {"path"},
                "poses": {"path_a", "path_b", "transforms"}}
    assert len(tools) == 6
    assert {tool["name"] for tool in tools} == {f"runout_{name}" for name in required}
    for tool in tools:
        schema = tool["inputSchema"]
        assert tool["description"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == required[tool["name"].removeprefix("runout_")]
        assert set(schema["required"]) <= schema["properties"].keys()
        assert schema["properties"]["device"]["enum"] == ["numpy", "cpu", "auto"]


def test_mcp_live_tool_calls_doctor_info_check_swept_wall_poses(tmp_path):
    # A 1/1024 mm gap is one binary STL float32 ULP at x = 10,004 mm.
    gap = 2.0**-10
    a = _stl(tmp_path, "plate A", _box((10000, 0, 0), (10004, 4, 2)))
    box_b = _box((10004 + gap, 0, 0), (10008 + gap, 4, 2))
    b = _stl(tmp_path, "plate B", box_b)
    obj = tmp_path / "reference.obj"
    obj.write_text("\n".join(["v %s %s %s" % tuple(v) for v in box_b[0]]
                             + ["f %s %s %s" % tuple(t + 1) for t in box_b[1]]) + "\n", encoding="utf-8")

    for device in ("numpy", "cpu", "auto"):
        doctor = _call("doctor", device=device)
        assert doctor["requested_device"] == device
        assert doctor["device"] == "numpy"
        assert doctor["passed"] is True
        assert doctor["fp64_self_test"]["abs_err"] < 1.0e-14

    info = _call("info", paths=[a, b, str(obj)])
    assert info["n_parts"] == 3
    assert info["all_watertight"] is True
    assert [row["n_triangles"] for row in info["parts"]] == [12, 12, 12]
    assert [row["volume_mm3"] for row in info["parts"]] == pytest.approx([32.0, 32.0, 32.0], abs=1.0e-9)

    for reference in (b, str(obj)):
        static = _call("check", paths=[a, reference], min_clearance_mm=gap)
        assert static["passed"] is True
        pair, = static["pairs"]
        assert static["min_clearance_mm"] == pytest.approx(gap, abs=1e-12, rel=0)
        assert pair["clearance_margin_mm"] == pytest.approx(0, abs=1e-12)
    too_tight = _call("check", paths=[a, b], min_clearance_mm=2 * gap)
    assert too_tight["passed"] is False
    assert too_tight["pairs"][0]["clearance_margin_mm"] == pytest.approx(-gap, abs=1e-12, rel=0)

    # Shaft occupies z=[0,6]; a 0.25 mm circlip at z=[9,9.25] obstructs it
    # during +Z withdrawal even though both end poses (0 and 20 mm) are clear.
    shaft = _stl(tmp_path, "shaft", _radial_solid(3, 0, 6))
    clip = _stl(tmp_path, "circlip", _radial_solid(5, 9, 9.25, bore=2))
    assert _call("info", paths=[shaft, clip])["all_watertight"] is True
    sweep = _call("swept", paths=[shaft, clip], moving="shaft", outward=[0, 0, 1], travel_mm=20)
    assert sweep["passed"] is False
    assert sweep["blocked_by"] == "circlip"
    assert 3 - 1e-6 <= sweep["failure_t_mm"] <= 9.25 + 1e-6
    reverse = _call("swept", paths=[shaft, clip], moving="shaft", outward=[0, 0, -1], travel_mm=20)
    assert reverse["passed"] is True
    assert reverse["min_gap_mm"] == pytest.approx(3.0, abs=1e-9, rel=0)

    for threshold, passed in ((1.75, True), (2.25, False)):
        wall = _call("wall", path=a, min_wall_mm=threshold, n_samples=256)
        assert wall["passed"] is passed
        assert wall["thinnest_measured_mm"] == pytest.approx(2.0, abs=1e-8, rel=0)
        assert wall["wall_margin_mm"] == pytest.approx(2.0 - threshold, abs=1e-8, rel=0)
        assert wall["n_valid_hits"] > 0
        assert (wall["n_violations"] == 0) is passed

    # A half-ULP translation at a large coordinate probes FP64 pose processing.
    transforms = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
    transforms[:, 0, 3] = [0.0, gap / 2, 0.5 + gap]
    poses = _call("poses", path_a=a, path_b=b, transforms=transforms.tolist(), min_clearance_mm=gap / 2)
    assert poses["passed"] is False
    assert poses["n_poses"] == 3
    assert poses["failed_pose_indices"] == [2]
    assert [r["signed_clearance_mm"] for r in poses["poses"]] == pytest.approx(
        [gap, gap / 2, -0.5], abs=1e-10, rel=0,
    )
    endpoints = np.repeat(np.eye(4)[None, :, :], 2, axis=0)
    endpoints[1, 2, 3] = 20.0
    assert _call("poses", path_a=shaft, path_b=clip, transforms=endpoints.tolist())["passed"] is True


def test_mcp_error_handling_unknown_tool_and_missing_file(tmp_path):
    assert _rpc("not-a-method")["error"]["code"] == -32601
    assert _rpc("tools/call", {"name": "runout_unknown"})["error"]["code"] == -32602
    assert _rpc("tools/list", [1])["error"]["code"] == -32602
    assert handle_jsonrpc_message({"jsonrpc": "1.0", "method": "ping", "id": 1})["error"]["code"] == -32600
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "ping", "id": True})["error"]["code"] == -32600
    missing = _call("wall", path=str(tmp_path / "missing.stl"), is_error=True)
    assert missing["type"] == "FileNotFoundError"
    assert "missing.stl" in missing["error"]
    assert "required" in _call("wall", is_error=True)["error"]
    assert ".stl or .obj" in _call("wall", path="file.step", is_error=True)["error"]
    assert "device" in _call("doctor", device="bogus", is_error=True)["error"]
    assert "n_samples" in _call("wall", path="a.stl", n_samples=True, is_error=True)["error"]
    assert "finite" in _call("wall", path="a.stl", min_wall_mm=float("inf"), is_error=True)["error"]
    a = _stl(tmp_path, "a", _box((0, 0, 0), (2, 2, 2)))
    not_rigid = np.diag([1, 1.5, 1, 1])[None].tolist()
    assert "transform" in _call("poses", path_a=a, path_b=a, transforms=not_rigid, is_error=True)["error"].lower()
    b = _stl(tmp_path, "b", _box((0, 0, 3), (2, 2, 5)))
    assert "unknown" in _call("swept", paths=[a, b], moving="missing", outward=[0, 0, 1], is_error=True)["error"].lower()


def test_mcp_stdio_wire_and_lazy_imports():
    code = """
import importlib.abc
import sys

optional = {'manifold3d', 'nanocct', 'OCP', 'mujoco', 'mujoco_warp'}
class NoOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in optional:
            raise AssertionError('Unexpected optional import: ' + fullname)

sys.meta_path.insert(0, NoOptionalImports())
import runout
from runout.mcp_server import serve_stdio
assert optional.isdisjoint(sys.modules)
serve_stdio()
"""
    lines = (
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}\n'
        b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        b'{"jsonrpc":"2.0","id":NaN,"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
    )
    run = subprocess.run([sys.executable, "-c", code], input=lines, capture_output=True, check=True, timeout=30)
    initialized, bad_json, tools = [json.loads(line) for line in run.stdout.splitlines()]
    assert initialized["id"] == 1 and initialized["result"]["protocolVersion"] == "2025-03-26"
    assert bad_json["error"]["code"] == -32700 and bad_json["id"] is None
    assert tools["id"] == 2 and len(tools["result"]["tools"]) == 6


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.starts = []

    def handle_starttag(self, tag, attrs):
        self.starts.append((tag, dict(attrs)))


def test_html_report_generation_and_xss_escaping(tmp_path):
    hostile = '<script>alert("x")</script> & <img src=x onerror=bad>'
    static = {"command": "check", "passed": True, "min_clearance_required_mm": 0.25,
              "pairs": [{"part_a": hostile, "part_b": "shaft", "passed": True, "signed_clearance_mm": 0.5}]}
    swept = {"command": "sequence", "passed": False, "steps": [
        {"moving": [hostile], "blocked_by": "circlip", "failure_t_mm": 9.25, "passed": False}]}
    wall = {"command": "wall", "part": hostile, "passed": False, "min_wall_mm": 2.0,
            "thinnest_measured_mm": 1.5, "n_valid_hits": 42, "n_violations": 3}
    report = {"command": "verify", "suite": hostile, "passed": False, "gates": [
        {"name": hostile, "type": "static", "result": static, "passed": True},
        {"name": "Withdrawal", "type": "sequence", "result": swept, "passed": False},
        {"name": "Wall", "type": "wall", "result": wall, "passed": False},
        {"name": "Disabled", "type": "wall", "status": "skipped", "result": None},
    ]}
    output = generate_html_report(report, title=hostile)
    assert output.lower().startswith("<!doctype html>")
    assert output.count(escape(hostile)) == 7
    assert "<script" not in output.lower() and "<img" not in output.lower()
    assert "http://" not in output and "https://" not in output
    assert all(label in output for label in ("Static pairs", "Swept steps", "Wall thickness", "SKIPPED"))
    assert "<td>0.5</td>" in output and "<td>9.25</td>" in output and "<td>42</td>" in output
    tags = _Tags()
    tags.feed(output)
    assert sum(tag == "table" for tag, _ in tags.starts) == 4
    assert not any("src" in attrs or "href" in attrs for _, attrs in tags.starts)
    assert write_html_report(report, tmp_path / "report.html", title=hostile).read_text(encoding="utf-8") == output
    assert "Swept steps" in generate_html_report({"command": "swept", "moving": ["shaft"], "passed": True})
    with pytest.raises(ValueError, match="JSON object"):
        generate_html_report([])


def test_ci_workflow_action_yml_and_docs_valid():
    ci_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    action_text = (ROOT / "action.yml").read_text(encoding="utf-8")
    docs_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")

    for name, text in ((".github/workflows/ci.yml", ci_text), ("action.yml", action_text), ("mkdocs.yml", docs_text)):
        assert "\t" not in text, f"Tab indentation forbidden in YAML: {name}"

    # Pure-stdlib structural checks (always run even without optional PyYAML)
    for token in ("ubuntu-latest", "macos-latest", "windows-latest", '"3.10"', '"3.11"', '"3.12"', '"3.13"', "shell: bash", "test-base-install", "test-mujoco-cpu", "4.0.1", "4.1.0"):
        assert token in ci_text, f"Missing {token!r} in ci.yml"
    for token in ("using: composite", "manifest:", "required: true", "html-report:", "shell: bash", "runout verify", "--json", "runout.report_html"):
        assert token in action_text, f"Missing {token!r} in action.yml"
    assert "name: material" in docs_text
    for page in ("index.md", "cli-and-schemas.md", "mujoco-tuning.md"):
        assert page in docs_text, f"Missing {page!r} in mkdocs.yml"
        assert (ROOT / "docs" / page).is_file(), f"Missing docs/{page}"

    # Full YAML parse check whenever PyYAML is installed
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return

    ci = yaml.safe_load(ci_text)["jobs"]
    matrix = ci["test-matrix"]["strategy"]["matrix"]
    assert {"ubuntu-latest", "macos-latest", "windows-latest"} <= set(matrix["os"])
    assert {"3.10", "3.11", "3.12", "3.13"} <= set(matrix["python-version"])
    assert ci["test-matrix"]["defaults"]["run"]["shell"] == "bash"
    assert ci["test-base-install"]["strategy"]["matrix"]["os"] == ["ubuntu-latest", "macos-latest"]
    assert ci["test-mujoco-cpu"]["strategy"]["matrix"]["mjw-version"] == ["4.0.1", "4.1.0"]

    action = yaml.safe_load(action_text)
    assert action["runs"]["using"] == "composite"
    assert action["inputs"]["manifest"]["required"] is True
    assert action["inputs"]["html-report"]["default"] == ""
    run_steps = [step for step in action["runs"]["steps"] if "run" in step]
    assert all(step["shell"] == "bash" for step in run_steps)
    verify = run_steps[-1]["run"]
    assert "runout verify" in verify and "--json" in verify and "runout.report_html" in verify

    docs = yaml.safe_load(docs_text)
    assert docs["theme"]["name"] == "material"
    nav_paths = {path for page in docs["nav"] for path in page.values()}
    assert nav_paths == {"index.md", "cli-and-schemas.md", "mujoco-tuning.md"}
    assert all((ROOT / "docs" / page).is_file() for page in nav_paths)
