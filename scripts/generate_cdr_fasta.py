#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate FASTA files with custom CDR lengths for IgGM de novo design.

This utility produces a FASTA file in which the framework regions (FR1-FR4)
are filled with a fixed germline-like template and the CDR regions are
masked with ``X``.  The resulting file can be fed directly into
``design.py`` to design CDR sequences against a target antigen.

Two modes are supported:

* ``vhh``      : single heavy chain (nanobody / VHH).
* ``antibody`` : paired heavy + light chains.

Examples
--------
Generate a VHH FASTA with a CDR-H3 of length 12::

    python scripts/generate_cdr_fasta.py \\
        --type vhh --output vhh.fasta --cdrh3 12

Generate a paired antibody FASTA with custom CDR lengths::

    python scripts/generate_cdr_fasta.py \\
        --type antibody --output ab.fasta --cdrh3 14 --cdrl3 9

Attach an antigen chain (parsed from a PDB file) to the FASTA::

    python scripts/generate_cdr_fasta.py \\
        --type vhh --output vhh.fasta --cdrh3 12 \\
        --antigen-file examples/pdb.files.native/8ucd.pdb
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Framework templates (Chothia numbering)
# ---------------------------------------------------------------------------

# Six commonly observed VHH framework templates, differing mainly in FR1/FR4.
VHH_FR_TEMPLATES: Dict[int, Dict[str, str]] = {
    1: {
        "name": "Common VHH (QVQ FR1, TMVTVSS FR4)",
        "FR1": "QVQLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTMVTVSS",
    },
    2: {
        "name": "VHH with EVQ FR1",
        "FR1": "EVQLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTMVTVSS",
    },
    3: {
        "name": "VHH with QVH FR1",
        "FR1": "QVHLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTMVTVSS",
    },
    4: {
        "name": "VHH with TLVTVSS FR4",
        "FR1": "QVQLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTLVTVSS",
    },
    5: {
        "name": "VHH with TTVTVSS FR4",
        "FR1": "QVQLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTTVTVSS",
    },
    6: {
        "name": "VHH with MTVSA FR4",
        "FR1": "QVQLVESGGGLVQPGGSLRLSCAAS",
        "FR2": "WVRQAPGKGLEWV",
        "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
        "FR4": "WGQGTMVTVSA",
    },
}

# Generic human heavy/light chain framework template (Chothia, kappa light).
ANTIBODY_HEAVY_FR: Dict[str, str] = {
    "FR1": "EVQLVESGGGLVQPGGSLRLSCAAS",
    "FR2": "WVRQAPGKGLEWV",
    "FR3": "ARVTITCDTDRNSPRIYLYAMDWVRQAPGKGL",
    "FR4": "WGQGTLVTVSS",
}

ANTIBODY_LIGHT_FR: Dict[str, str] = {
    "FR1": "DIQMTQSPSSLSASVGDRVTITC",
    "FR2": "WYQQKPGKAPKLLI",
    "FR3": "GVPSRFSGSGSGTEFTLTISSLQPEDFATYYC",
    "FR4": "FGGGTKVEIK",
}

# Default CDR lengths roughly matching the most common observed CDR clusters.
DEFAULT_CDR_LENGTHS: Dict[str, Dict[str, int]] = {
    "vhh": {"cdrh1": 7, "cdrh2": 7, "cdrh3": 12},
    "antibody": {
        "cdrh1": 7, "cdrh2": 7, "cdrh3": 12,
        "cdrl1": 7, "cdrl2": 7, "cdrl3": 8,
    },
}

# Three-letter to one-letter amino acid mapping used for PDB parsing.
_AA_3TO1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# ---------------------------------------------------------------------------
# Sequence builders
# ---------------------------------------------------------------------------

@dataclass
class CDRLengths:
    """CDR length specification.

    For VHH only the heavy-chain CDRs are used; for antibodies all six are.
    """

    cdrh1: int
    cdrh2: int
    cdrh3: int
    cdrl1: Optional[int] = None
    cdrl2: Optional[int] = None
    cdrl3: Optional[int] = None


def build_vhh_sequence(cdrs: CDRLengths, template_id: int = 1) -> str:
    """Build a single-chain VHH sequence with CDRs masked as ``X``.

    Parameters
    ----------
    cdrs:
        CDR length specification. Only ``cdrh1/2/3`` are read.
    template_id:
        Index of the framework template to use (1-6). See
        :data:`VHH_FR_TEMPLATES`.
    """
    if template_id not in VHH_FR_TEMPLATES:
        raise ValueError(
            f"Unknown VHH template id: {template_id}. "
            f"Valid ids are {sorted(VHH_FR_TEMPLATES)}."
        )
    fr = VHH_FR_TEMPLATES[template_id]
    return (
        fr["FR1"]
        + "X" * cdrs.cdrh1
        + fr["FR2"]
        + "X" * cdrs.cdrh2
        + fr["FR3"]
        + "X" * cdrs.cdrh3
        + fr["FR4"]
    )


def build_antibody_sequences(cdrs: CDRLengths) -> Tuple[str, str]:
    """Build heavy + light chain sequences with CDRs masked as ``X``."""
    if cdrs.cdrl1 is None or cdrs.cdrl2 is None or cdrs.cdrl3 is None:
        raise ValueError(
            "CDR-L lengths must be provided for antibody mode "
            "(cdrl1, cdrl2, cdrl3)."
        )

    heavy = (
        ANTIBODY_HEAVY_FR["FR1"]
        + "X" * cdrs.cdrh1
        + ANTIBODY_HEAVY_FR["FR2"]
        + "X" * cdrs.cdrh2
        + ANTIBODY_HEAVY_FR["FR3"]
        + "X" * cdrs.cdrh3
        + ANTIBODY_HEAVY_FR["FR4"]
    )
    light = (
        ANTIBODY_LIGHT_FR["FR1"]
        + "X" * cdrs.cdrl1
        + ANTIBODY_LIGHT_FR["FR2"]
        + "X" * cdrs.cdrl2
        + ANTIBODY_LIGHT_FR["FR3"]
        + "X" * cdrs.cdrl3
        + ANTIBODY_LIGHT_FR["FR4"]
    )
    return heavy, light


# ---------------------------------------------------------------------------
# Antigen parsing & FASTA writing
# ---------------------------------------------------------------------------

def read_antigen_sequence(path: str) -> Optional[str]:
    """Read an antigen sequence from a FASTA/text or PDB file.

    Returns ``None`` if the file cannot be read.
    """
    if not os.path.exists(path):
        print(f"[warn] antigen file not found: {path}", file=sys.stderr)
        return None

    if path.lower().endswith(".pdb"):
        try:
            from Bio.PDB import PDBParser  # type: ignore
        except ImportError:
            print(
                "[error] Biopython is required to parse PDB antigens. "
                "Install with `pip install biopython`.",
                file=sys.stderr,
            )
            return None

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("antigen", path)
        residues = [
            _AA_3TO1[r.get_resname()]
            for r in structure.get_residues()
            if r.get_resname() in _AA_3TO1
        ]
        return "".join(residues) or None

    # Plain FASTA / text fallback: concatenate non-header lines.
    with open(path, "r", encoding="utf-8") as f:
        lines = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith(">")
        ]
    return "".join(lines) or None


def write_fasta(path: str, ids: List[str], sequences: List[str]) -> None:
    """Write ``sequences`` to ``path`` in standard FASTA format."""
    if len(ids) != len(sequences):
        raise ValueError("ids and sequences must have the same length.")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chain_id, seq in zip(ids, sequences):
            f.write(f">{chain_id}\n{seq}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a FASTA file with custom CDR lengths "
            "(framework regions filled, CDR regions masked with X) "
            "for IgGM de novo design."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "VHH framework templates:\n"
            "  1  QVQ FR1 + TMVTVSS FR4 (default)\n"
            "  2  EVQ FR1 + TMVTVSS FR4\n"
            "  3  QVH FR1 + TMVTVSS FR4\n"
            "  4  QVQ FR1 + TLVTVSS FR4\n"
            "  5  QVQ FR1 + TTVTVSS FR4\n"
            "  6  QVQ FR1 + MTVSA   FR4\n"
        ),
    )

    parser.add_argument(
        "--type", "-t", choices=["vhh", "antibody"], default="vhh",
        help="Sequence type: 'vhh' (single heavy chain) or "
             "'antibody' (heavy + light). Default: vhh.",
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Output FASTA file path.",
    )
    parser.add_argument(
        "--template", type=int, choices=sorted(VHH_FR_TEMPLATES), default=1,
        help="VHH framework template id (only used for --type vhh). "
             "Default: 1.",
    )

    parser.add_argument("--cdrh1", type=int, default=None,
                        help="Heavy-chain CDR1 length.")
    parser.add_argument("--cdrh2", type=int, default=None,
                        help="Heavy-chain CDR2 length.")
    parser.add_argument("--cdrh3", type=int, default=None,
                        help="Heavy-chain CDR3 length.")
    parser.add_argument("--cdrl1", type=int, default=None,
                        help="Light-chain CDR1 length (antibody only).")
    parser.add_argument("--cdrl2", type=int, default=None,
                        help="Light-chain CDR2 length (antibody only).")
    parser.add_argument("--cdrl3", type=int, default=None,
                        help="Light-chain CDR3 length (antibody only).")

    parser.add_argument(
        "--antigen-seq", "-ag", dest="antigen_seq", default=None,
        help="Antigen sequence as a literal string (added as chain A).",
    )
    parser.add_argument(
        "--antigen-file", dest="antigen_file", default=None,
        help="Path to a PDB or FASTA file from which to read the antigen "
             "sequence (added as chain A).",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress informational stdout messages.",
    )
    return parser


def _resolve_cdr_lengths(args: argparse.Namespace) -> CDRLengths:
    defaults = DEFAULT_CDR_LENGTHS[args.type]
    return CDRLengths(
        cdrh1=args.cdrh1 if args.cdrh1 is not None else defaults["cdrh1"],
        cdrh2=args.cdrh2 if args.cdrh2 is not None else defaults["cdrh2"],
        cdrh3=args.cdrh3 if args.cdrh3 is not None else defaults["cdrh3"],
        cdrl1=(args.cdrl1 if args.cdrl1 is not None
               else defaults.get("cdrl1")),
        cdrl2=(args.cdrl2 if args.cdrl2 is not None
               else defaults.get("cdrl2")),
        cdrl3=(args.cdrl3 if args.cdrl3 is not None
               else defaults.get("cdrl3")),
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    cdrs = _resolve_cdr_lengths(args)

    # Resolve antigen sequence (CLI string takes precedence over file).
    antigen_seq: Optional[str] = args.antigen_seq
    if antigen_seq is None and args.antigen_file:
        antigen_seq = read_antigen_sequence(args.antigen_file)

    # Build chain sequences according to the requested mode.
    if args.type == "vhh":
        ids: List[str] = ["H"]
        sequences: List[str] = [build_vhh_sequence(cdrs, args.template)]
    else:  # antibody
        heavy, light = build_antibody_sequences(cdrs)
        ids = ["H", "L"]
        sequences = [heavy, light]

    if antigen_seq:
        ids.append("A")
        sequences.append(antigen_seq)

    write_fasta(args.output, ids, sequences)

    if not args.quiet:
        print(f"Wrote FASTA: {args.output}")
        if args.type == "vhh":
            tpl = VHH_FR_TEMPLATES[args.template]
            print(f"  template      : {args.template} ({tpl['name']})")
            print(f"  CDR-H1/H2/H3  : "
                  f"{cdrs.cdrh1}/{cdrs.cdrh2}/{cdrs.cdrh3}")
            print(f"  heavy length  : {len(sequences[0])} aa")
        else:
            print(f"  CDR-H1/H2/H3  : "
                  f"{cdrs.cdrh1}/{cdrs.cdrh2}/{cdrs.cdrh3}")
            print(f"  CDR-L1/L2/L3  : "
                  f"{cdrs.cdrl1}/{cdrs.cdrl2}/{cdrs.cdrl3}")
            print(f"  heavy length  : {len(sequences[0])} aa")
            print(f"  light length  : {len(sequences[1])} aa")
        if antigen_seq:
            print(f"  antigen length: {len(antigen_seq)} aa")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
