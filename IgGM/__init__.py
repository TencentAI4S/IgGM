# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM: Antibody sequence and structure co-design via generative modeling."""

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    # Read from package metadata ([project].version in pyproject.toml) at
    # runtime to avoid hard-coding a second version literal in the source.
    __version__ = _pkg_version("IgGM")
except PackageNotFoundError:  # fallback when not installed (editable / source tree)
    __version__ = "0.0.0+unknown"

__all__ = ["AbDesigner", "__version__"]


def __getattr__(name):
    """Lazy import to avoid loading heavy dependencies at package import time.

    Note: ``__version__`` is set at module top-level, so attribute lookup
    finds it via ``module.__dict__`` and never reaches this function.
    """
    if name == "AbDesigner":
        from .deploy import AbDesigner
        return AbDesigner
    raise AttributeError(f"module 'IgGM' has no attribute {name!r}")
