"""Dependency helpers with actionable error messages."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType


class MissingDependencyError(RuntimeError):
    """Raised when an optional runtime dependency is not available."""


def require_dependency(module_name: str, package_name: str | None = None) -> ModuleType:
    """Import `module_name` or raise a user-facing installation error."""
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        pip_name = package_name or module_name
        raise MissingDependencyError(
            f"Missing dependency '{module_name}'. Install it with: pip install {pip_name}"
        ) from exc
