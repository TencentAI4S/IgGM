# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
import logging
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from termcolor import colored


class _ColorfulFormatter(logging.Formatter):
    def __init__(self, *args, **kwargs):
        self._root_name = kwargs.pop('root_name') + '.'
        self._abbrev_name = kwargs.pop('abbrev_name', '')
        if self._abbrev_name:
            self._abbrev_name = self._abbrev_name + '.'
        super().__init__(*args, **kwargs)

    def formatMessage(self, record):
        record.name = record.name.replace(self._root_name, self._abbrev_name)
        log = super().formatMessage(record)
        if record.levelno == logging.WARNING:
            prefix = colored('WARNING', 'red', attrs=['blink'])
        elif record.levelno in (logging.ERROR, logging.CRITICAL):
            prefix = colored('ERROR', 'red', attrs=['blink', 'underline'])
        else:
            return log
        return prefix + ' ' + log


def setup_logger(name=None, color: bool = True, rank=0, abbrev_name=None):
    """Initialize the default logger with optional ANSI colours."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if rank != 0:
        return

    abbrev_name = abbrev_name or name
    if color:
        formatter = _ColorfulFormatter(
            colored('[%(asctime)s %(name)s]: ', 'green') + '%(message)s',
            datefmt='%m/%d %H:%M:%S',
            root_name=str(name),
            abbrev_name=str(abbrev_name),
        )
    else:
        formatter = logging.Formatter(
            '[%(asctime)-15s %(levelname)s %(filename)s:L%(lineno)d] %(message)s',
            datefmt='%m/%d %H:%M:%S',
        )

    if logger.handlers:
        for h in logger.handlers:
            if isinstance(h, logging.StreamHandler):
                h.setLevel(logging.DEBUG)
                h.setFormatter(formatter)
    else:
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        logger.addHandler(ch)


def seed_all_rng(seed=None):
    """Seed Python, NumPy and PyTorch RNGs.

    Args:
        seed: positive integer; if None, a strong random seed is generated.
    """
    if seed is None:
        seed = (os.getpid() +
                int(datetime.now().strftime('%S%f')) +
                int.from_bytes(os.urandom(2), 'big'))
        logging.getLogger(__name__).info('Using a generated random seed %d', seed)

    if seed <= 0:
        raise ValueError(f'Seed ({seed}) should be a positive integer.')

    np.random.seed(seed)
    torch.set_rng_state(torch.manual_seed(seed).get_state())
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def setup(inference=False, seed=42):
    """One-shot setup: disable autograd for inference and seed RNGs."""
    if inference:
        torch.set_grad_enabled(False)
    seed_all_rng(seed)
    setup_logger()
