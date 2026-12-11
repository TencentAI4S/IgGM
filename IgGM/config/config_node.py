# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Compact configuration node built on top of ``ml_collections.ConfigDict``.

Provides a minimal yacs-style API (``clone``, ``freeze``/``defrost``,
``merge_from_other_cfg``, ``merge_from_file``, ``merge_from_list``).
"""
import copy
import logging
from typing import Any, Dict, IO, List, Union

import yaml
from ml_collections import ConfigDict

from IgGM.utils import jload


class CfgNode(ConfigDict):
    """Compact yacs-style config node."""

    @classmethod
    def _open_cfg(cls, filename: str) -> Union[IO[str], IO[bytes]]:
        """Open a config file. Override to support custom file schemas."""
        return open(filename, 'r')

    def freeze(self):
        return self.lock()

    def defrost(self):
        return self.unlock()

    def clone(self):
        return copy.deepcopy(self)

    def merge_from_other_cfg(self, cfg_other: 'CfgNode'):
        return self.update(cfg_other)

    def update(self, cfg_other):
        if isinstance(cfg_other, dict):
            cfg_other = CfgNode(cfg_other)
        super().update(cfg_other)

    def merge_from_list(self, cfg_list: List[str]):
        """Merge flat (key, value) pairs from a list (e.g. CLI overrides).

        Example: ``cfg_list = ['FOO.BAR', 0.5]``.
        """
        assert len(cfg_list) % 2 == 0, (
            f'Override list has odd length: {cfg_list}; must be a list of pairs')
        self.update_from_flattened_dict(dict(zip(cfg_list[0::2], cfg_list[1::2])))

    @classmethod
    def load_yaml(cls, filename: str, allow_unsafe: bool = False) -> Dict[str, Any]:
        """Load a YAML config file.

        Args:
            filename: path to the YAML file.
            allow_unsafe: if True, fall back to ``yaml.unsafe_load`` on
                constructor errors (use with caution).
        """
        with cls._open_cfg(filename) as f:
            try:
                return yaml.safe_load(f)
            except yaml.constructor.ConstructorError:
                if not allow_unsafe:
                    raise
                logging.getLogger(__name__).warning(
                    'Loading config %s with yaml.unsafe_load. The file may '
                    'contain malicious content.', filename)
        with cls._open_cfg(filename) as f:
            return yaml.unsafe_load(f)

    def merge_from_file(self, cfg_filename: str, allow_unsafe: bool = False) -> None:
        """Merge configs from a YAML or JSON file."""
        if cfg_filename.endswith('json'):
            loaded_cfg = jload(cfg_filename)
        else:
            loaded_cfg = self.load_yaml(cfg_filename, allow_unsafe=allow_unsafe)
        self.merge_from_other_cfg(type(self)(loaded_cfg))

    def dump(self, **kwargs):
        return self.to_yaml(**kwargs)

    def is_frozen(self):
        return self.is_locked


CN = CfgNode
