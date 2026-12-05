"""Offline Wave R7 regression tests with measured FP64 contact margins."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from runout import (
    BayonetLockInsertionEnv,
    InsertionEnv,
    InsertionEnvConfig,
    PegInHoleInsertionEnv,
    RunoutContentCache,
    SplinedShaftInsertionEnv,
    __version__,
    compute_runout_cache_key,
    mesh_digest_sha256,
    pair_distance_gpu,
)

_ROOT = Path(__file__).resolve().parents[1]
_F64 = NDArray[np.float64]


def test_content_cache_memory_disk_invalidation_and_tamper_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    digest = mesh_digest_sha256(vertices, triangles)
    assert digest == "7bb8f4adfb6faf52017ee6a1260e5cd98652a41861a987b280c63678af40a137"
    assert mesh_digest_sha256(np.asfortranarray(vertices, dtype=">f8"), triangles.astype(">i8")) == digest
    moved = vertices.copy()
    moved[0, 0] += 1e-6  # mm, not rounded or quantized away
    changed = mesh_digest_sha256(moved, triangles)
    assert changed != digest
    with pytest.raises(ValueError, match="int32"):
        mesh_digest_sha256(vertices, [[0, 1, 2**32 + 2]])

    params = {"exact": True, "pose": [0., 0., 0.]}
    original: dict[str, Any] = {"operation": "distance", "mesh_digests": {"a": digest, "b": changed}, "params": params,
                "backend": "numpy", "runout_version": __version__}
    key = compute_runout_cache_key(**original)
    encoded = json.dumps(original, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    assert key == hashlib.sha256(encoded).hexdigest()
    equal_key = compute_runout_cache_key(
        backend="numpy", params={"pose": [0., 0., 0.], "exact": True},
        mesh_digests={"b": changed, "a": digest}, operation="distance",
    )
    assert key == equal_key
    for field, value in [("backend", "cpu"), ("runout_version", "other"), ("operation", "wall")]:
        assert key != compute_runout_cache_key(**(original | {field: value}))
    other = compute_runout_cache_key(**(original | {"mesh_digests": {"a": changed, "b": changed}}))
    assert key != other
    with pytest.raises(ValueError):
        compute_runout_cache_key(**(original | {"params": {"pose": [math.nan]}}))
    with pytest.raises(ValueError, match="object keys"):
        compute_runout_cache_key(**(original | {"params": {"nested": {1: 2}}}))

    memory = RunoutContentCache()
    calls = 0
    payload = {"clearances_mm": [0.23]}

    def compute() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return payload

    result, hit = memory.get_or_compute(key, compute)
    assert not hit and result == payload and calls == 1
    result["clearances_mm"].append(-10.0)
    payload["clearances_mm"].append(-20.0)
    assert memory.get_or_compute(equal_key, compute) == ({"clearances_mm": [0.23]}, True)
    assert calls == 1
    assert memory.put(other, {}) == other
    assert memory.invalidate_mesh_digest(digest) == 1
    assert memory.get(key) is None and memory.get(other) == {}

    directory = tmp_path / "cache"
    disk = RunoutContentCache(directory)
    assert disk.put(key, payload) == key
    disk.put(other, {"clearances_mm": []})
    with pytest.raises(ValueError, match="filename"):
        disk.put("../escape", {})
    with pytest.raises(ValueError):
        disk.put(key, {"clearances_mm": [math.inf]})

    def failed_replace(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent == directory
        assert source.suffix == ".tmp" and destination.name == f"{key}.json"
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", failed_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            disk.put(key, {"clearances_mm": [-0.50]})
    assert not list(directory.glob("*.tmp"))

    reopened = RunoutContentCache(str(directory))
    assert reopened.get(str(key)) == payload  # no in-process dependency metadata required
    assert reopened.invalidate_mesh_digest(digest) == 1
    assert not (directory / f"{key}.json").exists()
    assert reopened.get(other) == {"clearances_mm": []}
    assert reopened.invalidate_mesh_digest(digest) == 0

    # A deserialized key can supply dependency metadata explicitly on first write.
    disk.put(str(key), {"mesh_digests": {"a": digest}, "clearances_mm": [0.23]})
    disk.put(str(key), {"clearances_mm": [0.23]})
    path = directory / f"{key}.json"
    raw = path.read_text(encoding="utf-8")
    record = json.loads(raw)
    assert record["mesh_digests"] == [digest]
    body = {name: value for name, value in record.items() if name != "entry_sha256"}
    body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    assert record["entry_sha256"] == hashlib.sha256(body_bytes).hexdigest()
    path.write_text('{"key":"ignored",' + raw[1:], encoding="utf-8")
    assert reopened.get(key) is None
    for edit in ({"payload": {"clearances_mm": [-0.5]}}, {"mesh_digests": [changed]}, {"entry_sha256": "0" * 64}):
        path.write_text(json.dumps(record | edit), encoding="utf-8")
        assert reopened.get(key) is None
    # A valid file transplanted from another key and a partial file also fail closed.
    path.write_bytes((directory / f"{other}.json").read_bytes())
    assert reopened.get(key) is None
    path.write_text('{"partial":', encoding="utf-8")
    assert reopened.get(key) is None
    assert reopened.get_or_compute(key, compute) == (payload, False)
    assert calls == 2
    assert reopened.invalidate_mesh_digest(digest) == 1 and disk.get(other) is not None


def _follow(
    env: InsertionEnv, obs: _F64, goal: _F64,
) -> tuple[_F64, float, bool, dict[str, Any]]:
    for _ in range(16):
        obs, reward, terminated, truncated, info = env.step(goal - obs[:6])
        assert not info["is_penetrating"] and not info["jammed"] and not truncated
        assert obs[6] == info["signed_clearance_mm"] > 0.0
        assert 0.0 <= obs[-1] <= 1.0
        if terminated or np.linalg.norm(obs[:6] - goal) < 1e-12:
            return obs, reward, terminated, info
    pytest.fail(f"waypoint {goal} not reached from {obs[:6]}")


def _check_mesh_spec(env: InsertionEnv) -> None:
    spec = env.as_mujoco_bridge_spec()
    moving, fixed = (spec["part_names"][kind] for kind in ("moving", "fixed"))
    assert spec["part_unit"] == "mm" and spec["pairs"] == ((moving, fixed),)
    assert set(spec["meshes"]) == set(spec["parts"]) == {moving, fixed}
    for name, (v, t) in spec["meshes"].items():
        assert v.dtype == np.float64 and t.dtype == np.int32 and spec["parts"][name].watertight
        edges = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
        _, counts = np.unique(edges, return_counts=True, axis=0)
        assert (counts == 1).all()
        np.testing.assert_array_equal(np.unique(edges, axis=0), np.unique(edges[:, ::-1], axis=0))
        a, b, c = v[t].transpose(1, 0, 2)
        assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0.0).all()
        assert np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0 > 0.0
    np.testing.assert_allclose(spec["nominal_seating_pose"][:3, 3], env.seating_pose[:3], atol=0.0)


@pytest.mark.parametrize("factory", [PegInHoleInsertionEnv, SplinedShaftInsertionEnv])
def test_peg_in_hole_and_splined_insertion_envs_seating_and_collision(factory: type[InsertionEnv]) -> None:
    env = factory(device="numpy")
    obs, info = env.reset(seed=42)
    assert obs.shape == (11,) and obs.dtype == np.float64 and info["step_count"] == 0
    obs_again, info_again = env.reset(seed=42)
    np.testing.assert_array_equal(obs, obs_again)
    assert info == info_again and not info["is_penetrating"] and not info["seated"]
    assert not np.array_equal(env.reset(seed=43)[0][:6], obs[:6])
    obs, _ = env.reset(seed=42)
    obs, reward, terminated, info = _follow(env, obs, env.seating_pose)
    assert terminated and info["seated"] and reward > 4.0
    assert info["seat_position_margin_mm"] > 0.0 and info["seat_rotation_margin_rad"] > 0.0
    if factory is PegInHoleInsertionEnv:
        # Distance between concentric corresponding faces of the regular dodecagons.
        assert obs[6] == pytest.approx(0.25 * math.cos(math.pi / 12), abs=1e-12)
    else:
        assert 0.17 < obs[6] < 0.25
    np.testing.assert_allclose(obs[7:10], info["grad_translation"], rtol=0, atol=0)
    assert np.linalg.norm(obs[7:10]) == pytest.approx(1.0, abs=1e-12)
    assert np.isfinite(info["grad_rotation_rad"]).all()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(6))

    _check_mesh_spec(env)
    spec = env.as_mujoco_bridge_spec()
    moving, fixed = (spec["parts"][name] for name in spec["pairs"][0])
    direct = pair_distance_gpu(moving, fixed, transform_a=spec["nominal_seating_pose"], exact=True)
    assert obs[6] == pytest.approx(direct.signed_clearance_mm, abs=1e-12)

    obs, _ = env.reset(seed=42)
    waypoint = env.seating_pose
    waypoint[2] = 1.2
    obs, _, terminated, _ = _follow(env, obs, waypoint)
    assert not terminated
    obs, reward, terminated, truncated, info = env.step([100, 0, 0, 0, 0, 0])
    assert obs[0] == env.config.translation_step_limit_mm
    assert info["is_penetrating"] and info["jammed"] and not info["seated"]
    assert obs[6] < -0.30 and info["jam_margin_mm"] < 0 and reward < -3.0
    assert terminated and not truncated


def test_bayonet_lock_env_twist_and_pull_and_lazy_imports() -> None:
    env = BayonetLockInsertionEnv()
    _check_mesh_spec(env)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (11,) and obs.dtype == np.float64
    obs, _, terminated, _ = _follow(env, obs, env.twist_pose)
    assert not terminated and obs[6] == pytest.approx(0.20, abs=1e-12)
    np.testing.assert_allclose(obs[7:10], [0, 0, 1], atol=1e-12)
    turned = env.seating_pose
    turned[2] = env.twist_pose[2]
    obs, _, terminated, info = _follow(env, obs, turned)
    assert not terminated and info["seat_position_margin_mm"] < 0
    assert info["progress"] == pytest.approx(0.9)
    obs, reward, terminated, info = _follow(env, obs, env.seating_pose)
    assert terminated and info["seated"] and reward > 5 and obs[-1] == pytest.approx(1.0)
    assert obs[6] > 0.20

    # The groove roof resists a direct extraction at lock angle. The first
    # pull contacts within the allowed depth; the next one crosses the jam threshold.
    obs, _ = env.reset(seed=42)
    obs, *_ = _follow(env, obs, env.twist_pose)
    obs, *_ = _follow(env, obs, turned)
    _, reward, terminated, truncated, info = env.step([0, 0, 0.60, 0, 0, 0])
    assert info["signed_clearance_mm"] == pytest.approx(-0.10, abs=1e-12)
    assert info["is_penetrating"] and not info["jammed"] and reward < 0
    assert not terminated and not truncated
    _, reward, terminated, _, info = env.step([0, 0, 0.20, 0, 0, 0])
    assert info["signed_clearance_mm"] == pytest.approx(-0.30, abs=1e-12)
    assert info["jammed"] and terminated and reward < -3.0

    obs, _ = env.reset(seed=42)
    shallow = env.twist_pose
    shallow[2] = 0.35
    _follow(env, obs, shallow)
    _, reward, terminated, _, info = env.step([0, 0, 0, 0, 0, 0.20])
    assert info["signed_clearance_mm"] < -env.config.max_penetration_mm
    assert info["jammed"] and terminated and reward < 0

    # Use a fresh interpreter, since other tests may have loaded optional libraries.
    proc = subprocess.run(
        [sys.executable, "-c", """
import sys
from runout import BayonetLockInsertionEnv, PegInHoleInsertionEnv
for env_type in (PegInHoleInsertionEnv, BayonetLockInsertionEnv):
    env = env_type()
    env.reset(seed=42)
    env.step([0, 0, -.3, 0, 0, 0])
    assert env.as_mujoco_bridge_spec()['part_unit'] == 'mm'
for name in ('manifold3d', 'nanocct', 'OCP', 'mujoco', 'mujoco_warp', 'gymnasium', 'runout.mujoco'):
    assert name not in sys.modules, name
"""],
        capture_output=True, text=True, check=False, env=os.environ | {"RUNOUT_DISABLE_WARP": "1"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_insertion_validation_and_time_limit() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        InsertionEnvConfig(max_steps=0)
    with pytest.raises(ValueError, match="seat_tolerance_mm"):
        InsertionEnvConfig(seat_tolerance_mm=math.nan)
    env = PegInHoleInsertionEnv(InsertionEnvConfig(compute_gradients=False, max_steps=1, device="numpy"))
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0] * 6)
    env.reset(seed=42)
    for invalid in ([0] * 5, [0] * 5 + [math.nan]):
        with pytest.raises(ValueError, match="finite vector"):
            env.step(invalid)
    obs, reward, terminated, truncated, info = env.step([0] * 6)
    assert not terminated and truncated and reward < 0 and info["step_count"] == 1
    np.testing.assert_array_equal(obs[7:10], [0, 0, 0])
    assert info["gradient_degenerate"] is None


def test_ci_includes_wave_r7_in_ruff_and_mypy() -> None:
    workflow = (_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    lint = workflow.split("  lint:\n", 1)[1].split("  typecheck:\n", 1)[0]
    typing = workflow.split("  typecheck:\n", 1)[1].split("  build-dist:\n", 1)[0]
    for job, command in ((lint, "ruff check --select F,E9,B,UP,I"), (typing, "mypy --ignore-missing-imports")):
        command_block = re.search(rf"^          {re.escape(command)}\n((?:^          [^\n]+\n)+)", job, re.M)
        assert command_block is not None
        for module in ("src/runout/cache.py", "src/runout/rl_env.py"):
            assert module in command_block[1].split()
