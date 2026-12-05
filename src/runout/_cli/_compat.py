"""Resolve CLI helpers and backend hooks through the legacy patch points.

Look up attributes at call time so patching runout.cli takes effect in every
command, without requiring the facade to be fully initialized during imports.
"""
from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    from .. import cli

    return getattr(cli, name)
