# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Configuration entry point: build/clone the global config object."""
from .default import _C, CONFIG_REGISTRY


def get_config(name=None, clone: bool = False):
    """Return the global config (or a registered variant).

    Args:
        name: optional config variant name registered in ``CONFIG_REGISTRY``.
        clone: if True, return a deep copy so callers can mutate safely.
    """
    cfg = _C if name is None else CONFIG_REGISTRY[name](_C)
    return cfg.clone() if clone else cfg
