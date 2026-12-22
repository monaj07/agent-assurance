"""Targets: the systems the harness can evaluate.

The harness doesn't know anything about supermarkets. It loads a target by name, and uses only
the five names that every target module provides. See :mod:`pantrybell.target` for the list.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def load_target(name: str) -> ModuleType:
    """Load a target's module by the name of its package.

    Example:
        >>> load_target("pantrybell").__name__
        'pantrybell.target'
    """
    return importlib.import_module(f"{name}.target")
