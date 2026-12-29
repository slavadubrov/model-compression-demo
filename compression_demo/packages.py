"""Check that this computer has what a long job needs, before the job starts."""

from __future__ import annotations

import importlib.util


class SetupError(RuntimeError):
    """A command needs something that this computer does not have."""


def installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def require(*names: str, install: str) -> None:
    """Stop with the install command if one of the packages is missing."""
    missing = [name for name in names if not installed(name)]
    if missing:
        raise SetupError(f"Missing packages: {', '.join(missing)}. Install them with `{install}`.")
