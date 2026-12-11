# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Lightweight registry for module / function lookup by name."""

import logging
import sys
from functools import partial

__all__ = ['get_registry', 'Registry']

GLOBAL_REGISTRY = {}
logger = logging.getLogger(__file__)


def _register_generic(module_dict, module_name, module):
    if module_name in module_dict:
        logger.warning(
            'overriding existing module %s with %s',
            module_name, module.__name__)
    module_dict[module_name] = module


def get_registry(name):
    """Return the registry registered under `name`, or None if missing."""
    reg = GLOBAL_REGISTRY.get(name)
    if reg is None:
        print(f'no registry named: {name}', file=sys.stderr)
    return reg


class Registry(dict):
    """Name -> module mapping with decorator-based registration.

    Examples:
        registry = Registry({'default': default_module})

        # Plain registration
        registry.register('foo', foo)

        # As decorator
        @registry.register('foo')
        @registry.register('foo_alias')
        def foo():
            ...

        # Lookup
        fn = registry['foo']
    """

    def __init__(self, name='registry', *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name
        GLOBAL_REGISTRY[name] = self

    @classmethod
    def get_registry(cls, name):
        return get_registry(name)

    def register(self, module_name=None, module=None, *args, **kwargs):
        """Register a module by name. Usable directly or as a decorator."""
        if module is not None:
            if kwargs:
                module = partial(module, *args, **kwargs)
            _register_generic(self, module_name, module)
            return

        def register_fn(fn):
            name = module_name if module_name else fn.__name__
            target = partial(fn, *args, **kwargs) if kwargs else fn
            _register_generic(self, name, target)
            return fn

        return register_fn
