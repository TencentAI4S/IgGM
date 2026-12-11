#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility shim — see :mod:`IgGM.designio.epitope`.

Since IgGM 1.5 the implementation lives in :mod:`IgGM.designio.epitope`,
which is exposed as a stable public API and is also installed as the console
script ``iggm-epitope-convert`` by ``pip install IgGM``.

This shim is preserved so that existing recipes which call::

    python scripts/pdb_epitope_converter.py ...

against a source checkout of IgGM keep working without modification.
New code should use one of the supported entry points instead:

    # console script
    iggm-epitope-convert ...

    # programmatic
    from IgGM.designio import build_pdb_id_to_continuous_idx, convert_epitope
"""
from IgGM.designio.epitope import main

if __name__ == "__main__":
    main()
