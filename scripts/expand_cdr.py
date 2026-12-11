#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility shim — see :mod:`IgGM.designio.expand_cdr`.

Since IgGM 1.5 the implementation lives in :mod:`IgGM.designio.expand_cdr`,
which is exposed as a stable public API and is also installed as the console
script ``iggm-expand-cdr`` by ``pip install IgGM``.

This shim is preserved so that existing recipes which call::

    python scripts/expand_cdr.py ...

against a source checkout of IgGM keep working without modification.
New code should use one of the supported entry points instead:

    # console script
    iggm-expand-cdr ...

    # programmatic
    from IgGM.designio import expand_chain, load_templates, TEMPLATE_VHH_FASTA
"""
from IgGM.designio.expand_cdr import main

if __name__ == "__main__":
    raise SystemExit(main())
