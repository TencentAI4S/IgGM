# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM configuration system."""
from .build import get_config
from .config_node import CN, CfgNode
from .utils import configurable

__all__ = ['get_config', 'CN', 'CfgNode', 'configurable']
