# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM runner package: CLI entry point and batch inference orchestration."""

from .cli import parse_args, normalize_args, main


def batch_predict(args):
    """Lazy wrapper to avoid heavy imports at package load time."""
    from .batch_runner import batch_predict as _batch_predict
    return _batch_predict(args)