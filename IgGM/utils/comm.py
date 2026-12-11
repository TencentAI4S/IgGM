# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
import hashlib
import logging
import random

from contextlib import contextmanager
from datetime import datetime


def get_rand_str():
    """Return an MD5 hash derived from current time and a random value."""
    raw = f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}_{random.random()}'
    return hashlib.md5(raw.encode('utf-8')).hexdigest()


@contextmanager
def all_logging_disabled(highest_level=logging.CRITICAL):
    """Context manager that disables logging messages within the block.

    Args:
        highest_level: maximum logging level to disable. Defaults to CRITICAL.
    """
    previous_level = logging.root.manager.disable
    logging.disable(highest_level)
    try:
        yield
    finally:
        logging.disable(previous_level)
