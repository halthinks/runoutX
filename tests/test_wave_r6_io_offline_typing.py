"""Live FP64 mesh interchange and offline packaging checks for Wave R6."""
from __future__ import annotations

import base64
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from runout import (
    GpuBvhPart,
    load_3mf,
    load_glb,
    load_mesh,
    load_part_from_file,
    pair_distance_gpu,
)

ROOT = Path(__file__).resolve().parents[1]
CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
SUB_FP32_SHIFT = 2.0**-30
BOX = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.float64) / 8
TRIS = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
    [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
], dtype=np.int32)


def _model(unit="meter", *, transform="0 1 0 -1 0 0 0 0 1 .5 0 0"):
    points = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in BOX)
    faces = "".join(f'<triangle v1="{i}" v2="{j}" v3="{k}"/>' for i, j, k in TRIS)
    mesh = f"<mesh><vertices>{points}</vertices><triangles>{faces}</triangles></mesh>"
    unit_attr = f' unit="{unit}"' if unit else ""
    return (
        f'<model xmlns="{CORE_NS}"{unit_attr}>'
        f'<resources><object id="1" type="model">{mesh}</object>'
        f'<object id="2" type="model">{mesh}</object></resources>'
        f'<build><item objectid="1"/><item objectid="2" transform="{transform}"/></build></model>'
    )


def _write_3mf(path, model, *, model_path="3D/assembly.model", extra=None):
    rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    uri = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
    types = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '</Types>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", f'{rels}<Relationship Id="rel0" Type="{uri}" '
                         f'Target="/{model_path}"/></Relationships>')
        if model is not None:
            archive.writestr(model_path, model)
        if extra:
            archive.writestr(*extra)


def _assert_box_clearance(mesh, gap_mm):
    verts, tris = mesh
    assert verts.dtype == np.float64
    assert tris.dtype == np.int32
    assert verts.shape == (16, 3) and tris.shape == (24, 3)
    np.testing.assert_array_equal(tris, np.concatenate((TRIS, TRIS + 8)))
    a = GpuBvhPart.from_mesh("a", verts[:8], tris[:12], device="numpy")
    b = GpuBvhPart.from_mesh("b", verts[8:], tris[12:] - 8, device="numpy")
    assert a.watertight and b.watertight
    assert b.aabb_min_mm[0] - a.aabb_max_mm[0] == gap_mm
    result = pair_distance_gpu(a, b, exact=True)
    assert result.min_distance_mm == result.signed_clearance_mm == gap_mm
    assert not result.is_penetrating
    touching = pair_distance_gpu(a, b, offset_a_mm=(gap_mm, 0, 0), exact=True)
    assert touching.signed_clearance_mm == 0.0 and not touching.is_penetrating


def test_load_3mf_unit_scaling_and_build_transform_live_fp64(tmp_path):
    path = tmp_path / "assembly.3mf"
    tx = 0.5 + SUB_FP32_SHIFT
    _write_3mf(path, _model(transform=f"0 1 0 -1 0 0 0 0 1 {tx} 0 0"))
    expected_b = BOX[:, [1, 0, 2]] * [-1, 1, 1] + [tx, 0, 0]
    for loader in (load_3mf, load_mesh):
        mesh = loader(path)
        np.testing.assert_array_equal(mesh[0], np.concatenate((BOX, expected_b)) * 1000)
        _assert_box_clearance(mesh, 250.0 + 1000.0 * SUB_FP32_SHIFT)


@pytest.mark.parametrize(("unit", "mm"), [
    (None, 1.0), ("millimeter", 1.0), ("micrometer", 0.001), ("centimeter", 10.0),
    ("inch", 25.4), ("foot", 304.8), ("meter", 1000.0),
])
def test_3mf_declared_units_and_extra_scale(tmp_path, unit, mm):
    path = tmp_path / "units.3mf"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", _model(unit))
    np.testing.assert_array_equal(load_mesh(path, scale=2.0)[0][:8], BOX * (2.0 * mm))


def _gltf_doc(component=5123, *, indexed=True):
    verts = BOX if indexed else BOX[TRIS.ravel()]
    # Interleaved attribute with both kinds of offsets, and an independent index view.
    interleaved = np.zeros((len(verts), 4), dtype="<f4")
    interleaved[:, 1:] = verts
    data = b"\x00" * 4 + interleaved.tobytes()
    views = [{"buffer": 0, "byteOffset": 4, "byteLength": interleaved.nbytes, "byteStride": 16, "target": 34962}]
    accessors = [{"bufferView": 0, "byteOffset": 4, "componentType": 5126, "count": len(verts),
                  "type": "VEC3", "min": [0, 0, 0], "max": [0.125] * 3}]
    primitive = {"attributes": {"POSITION": 0}}
    if indexed:
        idx = TRIS.astype({5121: "u1", 5123: "<u2", 5125: "<u4"}[component])
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": idx.nbytes, "target": 34963})
        accessors.append({"bufferView": 1, "componentType": component, "count": idx.size, "type": "SCALAR"})
        primitive["indices"] = 1
        data += idx.tobytes()
    return {
        "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(data)}],
        "bufferViews": views, "accessors": accessors, "meshes": [{"primitives": [primitive]}],
        "nodes": [{"mesh": 0}, {"matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.125, 0, 0, 1],
                                "children": [2]}, {"mesh": 0, "translation": [0.25, 0, 0]},
                  {"mesh": 0, "translation": [10, 0, 0]}],
        "scenes": [{"nodes": [3]}, {"nodes": [0, 1]}], "scene": 1,
    }, data


def _embed(path, doc, data):
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(data).decode("ascii")
    path.write_text(json.dumps(doc), encoding="utf-8")


def _glb(doc, data):
    document = json.dumps(doc).encode("utf-8")
    document += b" " * (-len(document) % 4)
    data += b"\x00" * (-len(data) % 4)
    chunks = struct.pack("<I4s", len(document), b"JSON") + document + struct.pack("<I4s", len(data), b"BIN\0") + data
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def test_load_glb_and_gltf_embedded_live_fp64(tmp_path):
    doc, data = _gltf_doc()
    doc["nodes"][2]["translation"][0] += SUB_FP32_SHIFT
    glb, gltf = tmp_path / "assembly.glb", tmp_path / "assembly.gltf"
    glb.write_bytes(_glb(doc, data))
    _embed(gltf, doc, data)
    for path in (glb, gltf):
        for loader in (load_glb, load_mesh):
            mesh = loader(path)
            expected = np.concatenate((BOX, BOX + [0.375 + SUB_FP32_SHIFT, 0, 0]))
            np.testing.assert_array_equal(mesh[0], expected)
            _assert_box_clearance(mesh, 0.25 + SUB_FP32_SHIFT)
            _assert_box_clearance(loader(path, scale=1000.0), 250.0 + 1000.0 * SUB_FP32_SHIFT)
        np.testing.assert_array_equal(load_glb(path, unit_scale_mm=True)[0], load_mesh(path, scale=1000.0)[0])
        part = load_part_from_file(path, device="numpy")
        np.testing.assert_array_equal(part.aabb_max_mm, [500.0 + 1000.0 * SUB_FP32_SHIFT, 125.0, 125.0])


@pytest.mark.parametrize("component", [5121, 5123, 5125, None])
def test_gltf_index_formats_nonindexed_and_trs(tmp_path, component):
    path = tmp_path / "trs.gltf"
    doc, data = _gltf_doc(component, indexed=component is not None)
    # Mirror + scale, then rotate 90 degrees about Z, then translate.
    half = math.sqrt(0.5)
    doc["nodes"] = [{"mesh": 0, "translation": [2, 3, 4], "rotation": [0, 0, half, half], "scale": [-2, 3, 1]}]
    del doc["scene"], doc["scenes"]
    _embed(path, doc, data)
    verts, tris = load_glb(path)
    points = BOX if component is not None else BOX[TRIS.ravel()]
    expected = np.column_stack((2 - 3 * points[:, 1], 3 - 2 * points[:, 0], 4 + points[:, 2]))
    np.testing.assert_allclose(verts, expected, rtol=0, atol=1e-15)
    base = TRIS if component is not None else np.arange(len(points)).reshape(-1, 3)
    np.testing.assert_array_equal(tris, base[:, [0, 2, 1]])


def test_load_3mf_and_glb_reject_malformed_inputs(tmp_path):
    mf, glb, gltf = (tmp_path / f"invalid.{suffix}" for suffix in ("3mf", "glb", "gltf"))
    for loader, path in ((load_3mf, mf), (load_glb, glb), (load_glb, gltf)):
        with pytest.raises(ValueError, match="not found"):
            loader(path)
    mf.write_bytes(b"not a ZIP")
    with pytest.raises(ValueError, match="(?i)zip"):
        load_3mf(mf)
    _write_3mf(mf, None)
    with pytest.raises(ValueError, match="assembly.model"):
        load_3mf(mf)
    _write_3mf(mf, _model(), extra=("bomb", b"x" * (2 * 1024**2)))
    with pytest.raises(ValueError, match="compression-ratio"):
        load_mesh(mf)
    _write_3mf(mf, '<!DOCTYPE model [<!ENTITY x "0">]>' + _model().replace('x="0.0"', 'x="&x;"', 1))
    with pytest.raises(ValueError, match="DTD"):
        load_3mf(mf)
    _write_3mf(mf, _model(transform="1 0 0"))
    with pytest.raises(ValueError, match="12 finite numbers"):
        load_3mf(mf)

    doc, data = _gltf_doc()
    valid = _glb(doc, data)
    glb.write_bytes(b"BAD!" + valid[4:])
    with pytest.raises(ValueError, match="magic"):
        load_glb(glb)
    glb.write_bytes(valid[:12] + struct.pack("<I", len(valid)) + valid[16:])
    with pytest.raises(ValueError, match="chunk length"):
        load_glb(glb)
    gltf.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid glTF"):
        load_mesh(gltf)
    doc["buffers"][0]["uri"] = "https://example.invalid/mesh.bin"
    gltf.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="external URIs are not read"):
        load_glb(gltf)
    doc["accessors"][0]["count"] += 1
    _embed(gltf, doc, data)
    with pytest.raises(ValueError, match="exceeds its buffer view"):
        load_glb(gltf)
    doc, data = _gltf_doc()
    _embed(gltf, doc, data[:-2] + b"\xff\xff")
    with pytest.raises(ValueError, match="index out of bounds"):
        load_glb(gltf)
    doc["nodes"][2]["children"] = [1]
    _embed(gltf, doc, data)
    with pytest.raises(ValueError, match="cycle"):
        load_glb(gltf)
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        load_mesh(gltf, scale=0)


def test_action_yml_offline_wheelhouse_and_ci_mypy_ruff():
    action = (ROOT / "action.yml").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "\t" not in action + workflow
    assert re.search(r'^  wheelhouse:\n    description: "[^"\n]+"\n    required: false\n    default: ""$', action, re.M)
    assert "RUNOUT_WHEELHOUSE: ${{ inputs.wheelhouse }}" in action
    assert 'if [[ -n "$RUNOUT_WHEELHOUSE" ]]; then' in action
    assert 'pip install --no-index --find-links "$RUNOUT_WHEELHOUSE" "$RUNOUT_ACTION_PATH"' in action
    assert 'pip install "$RUNOUT_ACTION_PATH"' in action
    lint = workflow.split("  lint:\n", 1)[1].split("  typecheck:\n", 1)[0]
    typing = workflow.split("  typecheck:\n", 1)[1].split("  build-dist:\n", 1)[0]
    assert "ruff check --select F,E9 src/ tests/ examples/" in lint
    assert "ruff check --select F,E9,B,UP,I" in lint
    assert 'python-version: "3.12"' in typing and "test -f src/runout/py.typed" in typing
    assert "mypy --ignore-missing-imports" in typing
    assert (ROOT / "src/runout/py.typed").is_file()
    for module in ("types", "schemas", "findings", "escape", "helical", "gradients", "mcp_server", "report_html"):
        assert f"src/runout/{module}.py" in lint and f"src/runout/{module}.py" in typing


def test_readme_visuals_and_new_api_docs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "halthinks/runoutX" in readme and "Axial-Compute/runout" in readme
    for api in ("check_step_assembly_geometry_gpu", "runout-mcp", "load_3mf", "load_glb", "load_mesh",
                "find_escape_direction_gpu", "check_helical_removable_gpu", "pair_clearance_gradient_gpu", "--no-index"):
        assert api in readme
    for name in ("splined_clearance_comparison", "nozzle_wall_heatmap", "circlip_swept_trap"):
        relative = f"docs/assets/{name}.svg"
        source = (ROOT / relative).read_text(encoding="utf-8")
        svg = ET.fromstring(source)
        assert svg.tag == "{http://www.w3.org/2000/svg}svg" and "viewBox" in svg.attrib
        assert not re.search(r"https?://", source.replace("http://www.w3.org/2000/svg", ""))
        for element in svg.iter():
            for attr, value in element.attrib.items():
                if attr.rsplit("}", 1)[-1] in ("href", "src"):
                    assert value.startswith("#")
        assert re.search(rf"!\[[^\]]+\]\((?:https://raw\.githubusercontent\.com/halthinks/runoutX/main/)?{re.escape(relative)}\)", readme)
