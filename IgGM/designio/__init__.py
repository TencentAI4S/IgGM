# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""IgGM design IO helpers.

This subpackage exposes **stable public APIs** that other tooling can rely on
to:

* **Expand single-X CDR placeholders** in an antibody framework template
  (VHH or Fab, IMGT numbering) into IgGM-ready masked FASTA files
  (:mod:`IgGM.designio.expand_cdr`).
* **Convert PDB residue annotation IDs into 1-based continuous indices**
  compatible with ``design.py --epitope``
  (:mod:`IgGM.designio.epitope`).

Two reference template FASTA files are bundled with the wheel under
``IgGM/designio/data/`` and accessible via :data:`TEMPLATE_VHH_FASTA` /
:data:`TEMPLATE_FAB_FASTA`. They are :class:`importlib.resources.abc.Traversable`
objects; pass ``str(p)`` (or ``os.fspath(p)``) when an API expects a
filesystem path.

The legacy entry points ``scripts/expand_cdr.py`` and
``scripts/pdb_epitope_converter.py`` are now thin shims that re-dispatch into
this subpackage; downstream code should migrate to
``from IgGM.designio import ...``.
"""

from importlib.resources import files as _files

# --- expand_cdr public API ---------------------------------------------------
from .expand_cdr import (
    ANTIGEN_CHAIN_ID,
    N_CDR_PER_CHAIN,
    Template,
    build_records,
    expand_chain,
    load_templates,
    parse_fasta,
    parse_range,
    read_antigen_sequence_from_fasta,
    read_antigen_sequence_from_pdb,
    resolve_lengths,
    write_fasta,
)
from .expand_cdr import main as expand_cdr_main

# --- epitope public API ------------------------------------------------------
from .epitope import (
    RESD_MAP_1TO3,
    RESD_MAP_3TO1,
    RESD_NAMES_3C,
    align_segs_to_seq,
    build_pdb_id_to_continuous_idx,
    build_seq_from_segs,
    convert_epitope,
    get_aa_seq_from_seqres,
    get_segments,
)
from .epitope import main as epitope_main

# --- bundled template FASTAs (importlib.resources.Traversable) ---------------
# Pass `str(TEMPLATE_VHH_FASTA)` to APIs expecting a filesystem path.
TEMPLATE_VHH_FASTA = _files(__name__) / "data" / "template_vhh.fasta"
TEMPLATE_FAB_FASTA = _files(__name__) / "data" / "template_fab.fasta"

__all__ = [
    # expand_cdr
    "ANTIGEN_CHAIN_ID",
    "N_CDR_PER_CHAIN",
    "Template",
    "build_records",
    "expand_chain",
    "expand_cdr_main",
    "load_templates",
    "parse_fasta",
    "parse_range",
    "read_antigen_sequence_from_fasta",
    "read_antigen_sequence_from_pdb",
    "resolve_lengths",
    "write_fasta",
    # epitope
    "RESD_MAP_1TO3",
    "RESD_MAP_3TO1",
    "RESD_NAMES_3C",
    "align_segs_to_seq",
    "build_pdb_id_to_continuous_idx",
    "build_seq_from_segs",
    "convert_epitope",
    "epitope_main",
    "get_aa_seq_from_seqres",
    "get_segments",
    # bundled data
    "TEMPLATE_VHH_FASTA",
    "TEMPLATE_FAB_FASTA",
]
