"""Offline content-addressed storage for Runout results (IE-W07 / IE-W15)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_KEY_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")


def mesh_digest_sha256(vertices: ArrayLike, triangles: ArrayLike) -> str:
    """Hash mesh shapes and ordered data, in little-endian, C-order FP64/int32.

    This is a content hash, not a geometric equivalence test: vertex and face
    order, winding, and even the sign bit of a floating-point zero are retained.
    """
    points = np.asarray(vertices)
    if np.iscomplexobj(points):
        raise ValueError("vertices must be real")
    verts = np.ascontiguousarray(points, dtype="<f8")
    faces = np.asarray(triangles)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError("vertices must have shape (N, 3) and be finite")
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("triangles must be an integer array of shape (M, 3)")
    if faces.size and (int(faces.min()) < -(2**31) or int(faces.max()) >= 2**31):
        raise ValueError("triangle indices must be representable as int32")
    faces = np.ascontiguousarray(faces, dtype="<i4")
    digest = hashlib.sha256(b"runout/mesh/v1\0")
    for array in (verts, faces):
        digest.update(struct.pack("<QQ", *array.shape))
        digest.update(memoryview(array).cast("B") if array.size else b"")
    return digest.hexdigest()


def _validate_object_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _validate_object_keys(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_object_keys(child)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


class _ContentKey(str):
    """A SHA-256 string with its preimage's dependencies attached in-process."""

    mesh_refs: tuple[str, ...]

    def __new__(cls, digest: str, mesh_refs: tuple[str, ...] = ()) -> _ContentKey:
        key = super().__new__(cls, digest)
        key.mesh_refs = mesh_refs
        return key


def compute_runout_cache_key(
    *,
    operation: str,
    mesh_digests: Mapping[str, str],
    params: Mapping[str, Any],
    backend: str,
    runout_version: str | None = None,
) -> str:
    """Hash canonical JSON over operation, named meshes, parameters, backend and version.

    Parameters must be JSON-serializable with string object keys and finite
    numbers. Pass the returned string directly to the cache to automatically
    persist its mesh dependencies alongside the payload on a write.
    """
    if runout_version is None:
        from . import __version__

        runout_version = __version__
    meshes = dict(mesh_digests)
    if not all(isinstance(name, str) and isinstance(digest, str) for name, digest in meshes.items()):
        raise ValueError("mesh_digests must map string names to string digests")
    parameters = dict(params)
    _validate_object_keys(parameters)
    encoded = _canonical_json({
        "operation": operation,
        "mesh_digests": meshes,
        "params": parameters,
        "backend": backend,
        "runout_version": runout_version,
    })
    return _ContentKey(hashlib.sha256(encoded).hexdigest(), tuple(sorted(set(meshes.values()))))


class RunoutContentCache:
    """Cache JSON mappings in memory or as atomically replaced disk entries.

    A key from :func:`compute_runout_cache_key` registers mesh references on
    write. A bare string (e.g. a serialized key on its first write) can carry
    references in a payload field ``mesh_digests`` mapping names to digests.
    Entries persist these references, so another cache instance can invalidate
    them without recomputing keys or retaining an in-memory index.

    The checksum detects corruption, not forgery by a writer who can also
    recompute it. Disk replacement is atomic, but lookup/compute/invalidation
    across instances is not a transaction; coordinate concurrent writers when
    invalidating. ``get_or_compute`` may compute the same miss more than once.
    """

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self._directory = Path(cache_dir) if cache_dir is not None else None
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, bytes] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or _KEY_PATTERN.fullmatch(key) is None:
            raise ValueError("key must be a safe cache filename stem")

    def _read(self, key: str) -> dict[str, Any] | None:
        try:
            raw = (
                self._entries.get(key) if self._directory is None
                else (self._directory / f"{key}.json").read_bytes()
            )
            if raw is None:
                return None
            entry = json.loads(raw, object_pairs_hook=_unique_object)
            if not isinstance(entry, dict):
                return None
            checksum = entry.pop("entry_sha256", None)
            if set(entry) != {"key", "mesh_digests", "payload"} or entry["key"] != key:
                return None
            if (not isinstance(entry["payload"], dict)
                    or not isinstance(entry["mesh_digests"], list)
                    or not all(isinstance(ref, str) for ref in entry["mesh_digests"])):
                return None
            if checksum == hashlib.sha256(_canonical_json(entry)).hexdigest():
                return entry
        except (OSError, ValueError, RecursionError):
            # Missing or malformed (including non-finite or duplicate JSON fields).
            pass
        return None

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a detached JSON payload, or ``None`` for a miss or invalid entry."""
        self._validate_key(key)
        with self._lock:
            entry = self._read(key)
            return None if entry is None else entry["payload"]

    def _store(self, key: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_key(key)
        with self._lock:
            if isinstance(key, _ContentKey):
                refs = key.mesh_refs
            else:
                existing = self._read(key)
                refs = tuple(existing["mesh_digests"]) if existing is not None else ()
                supplied = payload.get("mesh_digests")
                if isinstance(supplied, Mapping) and all(isinstance(v, str) for v in supplied.values()):
                    refs = tuple(sorted(set(refs).union(supplied.values())))
            content = dict(payload)
            _validate_object_keys(content)
            entry = {"key": key, "mesh_digests": list(refs), "payload": content}
            body = _canonical_json(entry)
            snapshot = json.loads(body)
            snapshot["entry_sha256"] = hashlib.sha256(body).hexdigest()
            raw = _canonical_json(snapshot)
            if self._directory is None:
                self._entries[key] = raw
            else:
                temp_path: Path | None = None
                try:
                    with NamedTemporaryFile(dir=self._directory, suffix=".tmp", delete=False) as tmp:
                        temp_path = Path(tmp.name)
                        tmp.write(raw)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(temp_path, self._directory / f"{key}.json")
                finally:
                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)
            return snapshot["payload"]

    def put(self, key: str, payload: Mapping[str, Any]) -> str:
        """Store a snapshot of a JSON mapping and return its lookup key."""
        self._store(key, payload)
        return key

    def get_or_compute(
        self, key: str, compute_fn: Callable[[], Mapping[str, Any]]
    ) -> tuple[dict[str, Any], bool]:
        """Return ``(payload, hit)``; only call ``compute_fn`` on a miss."""
        hit = self.get(key)
        if hit is not None:
            return hit, True
        return self._store(key, compute_fn()), False

    def invalidate_mesh_digest(self, mesh_digest: str) -> int:
        """Remove verified entries referencing exactly ``mesh_digest`` and count them."""
        removed = 0
        with self._lock:
            if self._directory is None:
                keys = list(self._entries)
            else:
                keys = [path.stem for path in self._directory.glob("*.json")]
            for key in keys:
                if _KEY_PATTERN.fullmatch(key) is None:
                    continue
                entry = self._read(key)
                if entry is None or mesh_digest not in entry["mesh_digests"]:
                    continue
                if self._directory is None:
                    del self._entries[key]
                else:
                    try:
                        (self._directory / f"{key}.json").unlink()
                    except FileNotFoundError:
                        continue
                removed += 1
        return removed
