# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Merge selected chains of a PDB complex into a single antigen chain.

Many IgGM pipelines require the input complex to be expressed as a
canonical antibody-antigen tuple, where antibody chains keep their original
identifiers (``H``/``L`` for paired antibodies, ``H`` for VHHs) and **all**
antigen chains are concatenated into a single chain ``A``.

Given an input PDB file, this script:

1. Loads the antibody chains (e.g. ``H_L``) as-is.
2. Concatenates one or more antigen chains (e.g. ``A_B_C``) into a single
   chain whose identifier is ``A``.
3. Writes the merged structure as a new PDB file and exports the
   corresponding multi-record FASTA file.

Example
-------
    python scripts/merge_chains.py \
        --antigen examples/pdb.files.native/8ucd.pdb \
        --output ./outputs \
        --antibody-ids H_L \
        --merge-ids A_B_C
"""

from __future__ import annotations

import argparse
import os
from collections import OrderedDict
from typing import List, Optional

import torch

from IgGM.protein import export_fasta
from IgGM.protein.parser import PdbParser


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge selected antigen chains of a PDB complex into a single "
            "chain A and export the resulting structure + FASTA."
        )
    )
    parser.add_argument(
        "--antigen", "-ag", type=str, required=True,
        help="Path to the input PDB file containing antibody and antigen chains.",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="outputs",
        help="Output directory for the merged PDB and FASTA files. "
             "Default: 'outputs'.",
    )
    parser.add_argument(
        "--antibody-ids", "--antibody_ids", dest="antibody_ids",
        type=str, default="H_L",
        help="Underscore-separated antibody chain ids to keep as-is, "
             "e.g. 'H_L' for paired antibodies or 'H' for VHHs. "
             "Default: 'H_L'.",
    )
    parser.add_argument(
        "--merge-ids", "--merge_ids", dest="merge_ids",
        type=str, default="A",
        help="Underscore-separated antigen chain ids to concatenate into "
             "the merged antigen chain A, e.g. 'A_B_C'. Default: 'A'.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    antibody_ids = [c for c in args.antibody_ids.split("_") if c]
    merge_ids = [c for c in args.merge_ids.split("_") if c]
    if not merge_ids:
        raise ValueError("--merge-ids must contain at least one chain id.")

    pdb_file = args.antigen
    if not os.path.isfile(pdb_file):
        raise FileNotFoundError(f"Input PDB file not found: {pdb_file}")

    chains: "OrderedDict[str, dict]" = OrderedDict()
    sequences: List[str] = []
    ids: List[str] = []

    # Keep antibody chains untouched.
    for chn_id in antibody_ids:
        aa_seq, atom_cord, atom_cmsk, _, _ = PdbParser.load(
            pdb_file, chain_id=chn_id
        )
        if aa_seq is None:
            continue
        chains[chn_id] = {
            "seq": aa_seq,
            "cord": atom_cord,
            "cmsk": atom_cmsk,
        }
        sequences.append(aa_seq)
        ids.append(chn_id)

    # Concatenate the requested antigen chains into a single chain A.
    antigen_seq = ""
    antigen_cord = []
    antigen_cmsk = []
    for chn_id in merge_ids:
        aa_seq, atom_cord, atom_cmsk, _, _ = PdbParser.load(
            pdb_file, chain_id=chn_id
        )
        if aa_seq is None:
            continue
        antigen_seq += aa_seq
        antigen_cord.append(atom_cord)
        antigen_cmsk.append(atom_cmsk)

    chains["A"] = {
        "seq": antigen_seq,
        "cord": torch.cat(antigen_cord, dim=0),
        "cmsk": torch.cat(antigen_cmsk, dim=0),
    }
    sequences.append(antigen_seq)
    ids.append("A")

    # Build output paths.
    os.makedirs(args.output, exist_ok=True)
    pdb_stem, _ = os.path.splitext(os.path.basename(pdb_file))
    fasta_output = os.path.join(args.output, f"{pdb_stem}_merge.fasta")
    pdb_output = os.path.join(args.output, f"{pdb_stem}_merge.pdb")

    export_fasta(sequences, ids=ids, output=fasta_output)
    PdbParser.save_multimer(chains, pdb_output)
    print(f"Merged chains saved to {pdb_output}")
    print(f"Merged FASTA saved to  {fasta_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
