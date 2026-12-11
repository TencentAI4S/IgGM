# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""``@configurable`` decorator: build instances from CfgNode via ``from_config``."""
import functools
import inspect

from ml_collections import ConfigDict

from .config_node import CfgNode


def configurable(init_func):
    """Decorate a class ``__init__`` so it can be built from a CfgNode.

    The decorated class must define a ``from_config`` classmethod that
    converts a config object into kwargs for ``__init__``.

    Example:
        class A:
            @configurable
            def __init__(self, a, b=2, c=3):
                ...

            @classmethod
            def from_config(cls, cfg):
                return {'a': cfg.A, 'b': cfg.B}

        A(a=1, b=2)        # regular construction
        A(cfg)             # construct from cfg
        A(cfg, b=3, c=4)   # cfg + extra overrides
    """
    assert init_func.__name__ == '__init__', \
        '@configurable should only be used for __init__!'

    @functools.wraps(init_func)
    def wrapped(self, *args, **kwargs):
        try:
            from_config_func = type(self).from_config
        except AttributeError:
            raise AttributeError(
                'Class with @configurable must have a "from_config" classmethod.')
        if not inspect.ismethod(from_config_func):
            raise TypeError(
                'Class with @configurable must have a "from_config" classmethod.')

        if _called_with_cfg(*args, **kwargs):
            explicit_args = _get_args_from_config(from_config_func, *args, **kwargs)
            init_func(self, **explicit_args)
        else:
            init_func(self, *args, **kwargs)

    return wrapped


def _get_args_from_config(from_config_func, *args, **kwargs):
    """Use ``from_config`` to obtain explicit kwargs for ``__init__``."""
    signature = inspect.signature(from_config_func)
    params = list(signature.parameters.keys())
    if not params or params[0] != 'cfg':
        raise TypeError(
            f'{from_config_func.__self__}.from_config must take "cfg" as the first argument!')

    accepts_var_args = any(
        p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        for p in signature.parameters.values()
    )
    if accepts_var_args:
        return from_config_func(*args, **kwargs)

    # Forward only the kwargs supported by from_config; route the rest to __init__.
    supported = set(signature.parameters.keys())
    extra = {k: kwargs.pop(k) for k in list(kwargs) if k not in supported}
    ret = from_config_func(*args, **kwargs)
    ret.update(extra)
    return ret


def _called_with_cfg(*args, **kwargs):
    """True iff the call's first positional or 'cfg' kwarg is a config object."""
    if args and isinstance(args[0], (CfgNode, ConfigDict)):
        return True
    return isinstance(kwargs.pop('cfg', None), (CfgNode, ConfigDict))
