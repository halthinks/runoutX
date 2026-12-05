"""Keep legacy module-level patch points connected to relocated code."""
from __future__ import annotations

import sys
from types import ModuleType


class _LegacyFacade(ModuleType):
    _legacy_patch_targets: dict[str, tuple[ModuleType, ...]]

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for implementation in self._legacy_patch_targets.get(name, ()):
            setattr(implementation, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        for implementation in self._legacy_patch_targets.get(name, ()):
            delattr(implementation, name)


def _forward_legacy_patches(name: str, *implementations: ModuleType) -> None:
    """Mirror facade assignments and deletions to every matching implementation binding.

    A re-export preserves object identity but not global name lookup: a function
    still looks up its dependencies in the module where it was defined. Route
    patches (and their undo) to the modules that originally shared the binding.
    """
    facade = sys.modules[name]
    missing = object()
    targets = {}
    for symbol, value in vars(facade).items():
        if symbol.startswith('__'):
            continue
        matches = tuple(mod for mod in implementations if vars(mod).get(symbol, missing) is value)
        if matches:
            targets[symbol] = matches
    facade._legacy_patch_targets = targets
    facade.__class__ = _LegacyFacade
