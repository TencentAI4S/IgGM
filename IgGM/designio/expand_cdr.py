#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Expand single-X CDR placeholders in an antibody framework template into
masked FASTA files ready for IgGM de novo design.

Two template flavors are supported, auto-detected by their structure:

* **VHH (nanobody)** — a single FASTA record per template containing a heavy
  chain with three single-X placeholders for CDR-H1 / CDR-H2 / CDR-H3
  (IMGT positions 27-38, 56-65, 105-117).  See ``template_vhh.fasta``.

* **Fab (conventional antibody, heavy + light)** — two FASTA records per
  template (heavy first, then kappa/lambda light), each carrying three
  single-X placeholders for its three IMGT CDRs.  See ``template_fab.fasta``.

For each template, this script replaces every single ``X`` marker with
``N`` consecutive ``X`` characters according to the desired CDR length,
optionally appends an antigen chain, and writes the result to a FASTA file
(or a whole grid of files when scanning lengths).

All CDR coordinates referenced by this skill follow the **IMGT** numbering
scheme.

Typical usages
--------------
1) VHH — generate one FASTA from a chosen template with explicit CDR
   lengths::

    python scripts/expand_cdr.py \\
        --template skill/de-novo-design/template_vhh.fasta \\
        --template_id 8xvj \\
        --cdrh1 7 --cdrh2 8 --cdrh3 12 \\
        --antigen_pdb examples/pdb.files.native/8hpu_M_N_A.pdb \\
        --antigen_chain A \\
        --output outputs/expanded/VHH_8xvj_H1_7_H2_8_H3_12.fasta

2) Fab — fix all six CDR (H1/H2/H3 + L1/L2/L3) lengths::

    python scripts/expand_cdr.py \\
        --template skill/de-novo-design/template_fab.fasta \\
        --template_id IGHV3-23_IGHJ4 \\
        --cdrh1 8 --cdrh2 8 --cdrh3 12 \\
        --cdrl1 6 --cdrl2 3 --cdrl3 9 \\
        --antigen_pdb my_antigen.pdb \\
        --antigen_chain A \\
        --output my_fab.fasta

3) Scan a grid of CDR lengths across all templates::

    python scripts/expand_cdr.py \\
        --template skill/de-novo-design/template_vhh.fasta \\
        --all_templates \\
        --cdrh1_range 6-8 --cdrh2_range 7-9 --cdrh3_range 7-19 \\
        --antigen_pdb examples/pdb.files.native/8hpu_M_N_A.pdb \\
        --antigen_chain A \\
        --output_dir outputs/expanded/
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# IgGM expects this chain id for the antigen (see design.py / parse_fasta).
ANTIGEN_CHAIN_ID = "A"

# Number of single-X placeholders expected per chain (one per CDR, IMGT).
N_CDR_PER_CHAIN = 3

# Three-letter to one-letter amino acid mapping used when parsing antigen PDBs.
AA3_TO_AA1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Template:
    """An antibody framework template with single-X CDR placeholders.

    A VHH template carries one chain (``heavy``) with exactly 3 ``X``
    placeholders.  A Fab template carries both ``heavy`` and ``light``,
    each with 3 ``X`` placeholders (6 in total).
    """

    template_id: str
    heavy: str
    light: Optional[str] = None
    # Identifiers of the chains in the source FASTA, kept only for logging.
    raw_records: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def is_fab(self) -> bool:
        return self.light is not None

    def __post_init__(self) -> None:
        n_h = self.heavy.count("X")
        if n_h != N_CDR_PER_CHAIN:
            raise ValueError(
                f"Template '{self.template_id}' heavy chain must contain "
                f"exactly {N_CDR_PER_CHAIN} 'X' placeholders, got {n_h}."
            )
        if self.light is not None:
            n_l = self.light.count("X")
            if n_l != N_CDR_PER_CHAIN:
                raise ValueError(
                    f"Template '{self.template_id}' light chain must contain "
                    f"exactly {N_CDR_PER_CHAIN} 'X' placeholders, got {n_l}."
                )

# ---------------------------------------------------------------------------
# IO utilities
# ---------------------------------------------------------------------------

def parse_fasta(path: str) -> List[Tuple[str, str]]:
    """Read a FASTA file and return a list of ``(id, sequence)`` tuples."""
    records: List[Tuple[str, str]] = []
    current_id: Optional[str] = None
    current_seq: List[str] = []

    with open(path, "r") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    records.append((current_id, "".join(current_seq)))
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                current_seq.append(line)
        if current_id is not None:
            records.append((current_id, "".join(current_seq)))

    return records

def load_templates(fasta_path: str) -> List[Template]:
    """Load templates from a FASTA file.

    The file is interpreted in one of two ways:

    * **VHH mode** — every record contains exactly 3 'X' placeholders and is
      treated as a standalone heavy-only template.
    * **Fab mode** — records come in heavy / light pairs, and each chain
      contains 3 'X' placeholders.  Pairing is positional: record 0 is the
      heavy of template 0, record 1 is the light of template 0, etc.  The
      template id is taken from the heavy record.
    """
    records = parse_fasta(fasta_path)
    if not records:
        raise ValueError(f"No FASTA records found in {fasta_path}")

    counts = [seq.count("X") for _, seq in records]
    all_three = all(c == N_CDR_PER_CHAIN for c in counts)

    if all_three and len(records) % 2 == 0 and _looks_like_fab(records):
        # Fab: pair adjacent records as (heavy, light).
        templates: List[Template] = []
        for (hid, hseq), (lid, lseq) in zip(records[0::2], records[1::2]):
            templates.append(Template(
                template_id=hid,
                heavy=hseq,
                light=lseq,
                raw_records=[(hid, hseq), (lid, lseq)],
            ))
        return templates

    if all_three:
        # VHH: each record is a standalone template.
        return [Template(template_id=tid, heavy=seq, raw_records=[(tid, seq)])
                for tid, seq in records]

    raise ValueError(
        f"Cannot interpret {fasta_path}: every chain must contain exactly "
        f"{N_CDR_PER_CHAIN} 'X' placeholders (one per IMGT CDR). "
        f"Got placeholder counts: {counts}."
    )

def _looks_like_fab(records: List[Tuple[str, str]]) -> bool:
    """Heuristic: detect Fab templates from sequence motifs.

    A heavy chain typically ends with ``WGXGT`` (FR4-IMGT), and a kappa /
    lambda light chain typically ends with ``FGXGT`` (FR4-IMGT).  We use the
    ``FG`` motif near the C-terminus of every even-indexed record to tag the
    file as Fab.
    """
    if len(records) < 2:
        return False
    # Light chains: every odd-indexed record (1, 3, ...) should contain "FG"
    # close to the C-terminus.
    for _, seq in records[1::2]:
        if "FG" not in seq[-15:]:
            return False
    return True

def read_antigen_sequence_from_pdb(pdb_path: str, chain_id: str) -> str:
    """Extract a one-letter amino-acid sequence from a PDB chain.

    Only standard residues are kept; unknown residues are skipped to keep the
    output FASTA clean (the structural epitope information is provided
    separately to ``design.py`` via ``--epitope``).
    """
    sequence: List[str] = []
    seen_residues: set = set()
    with open(pdb_path, "r") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            atom_chain = line[21].strip()
            if atom_chain != chain_id:
                continue
            res_name = line[17:20].strip()
            res_seq = line[22:27].strip()  # includes insertion code
            key = (atom_chain, res_seq)
            if key in seen_residues:
                continue
            seen_residues.add(key)
            aa1 = AA3_TO_AA1.get(res_name)
            if aa1 is not None:
                sequence.append(aa1)

    if not sequence:
        raise ValueError(
            f"Could not extract any standard residue from chain '{chain_id}' "
            f"in {pdb_path}."
        )
    return "".join(sequence)

def read_antigen_sequence_from_fasta(fasta_path: str,
                                     chain_id: Optional[str] = None) -> str:
    """Read an antigen sequence from a FASTA file.

    If ``chain_id`` is given, the matching record is returned; otherwise the
    first record is used.
    """
    records = parse_fasta(fasta_path)
    if not records:
        raise ValueError(f"No FASTA records found in {fasta_path}")
    if chain_id is None:
        return records[0][1]
    for rid, seq in records:
        if rid == chain_id:
            return seq
    raise ValueError(f"Chain '{chain_id}' not found in {fasta_path}")

def write_fasta(path: str, records: Iterable[Tuple[str, str]]) -> None:
    """Write FASTA records to ``path`` (creating parent dirs as needed)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        for rid, seq in records:
            fh.write(f">{rid}\n{seq}\n")

# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def expand_chain(sequence: str, cdr_lengths: Tuple[int, int, int]) -> str:
    """Replace each single-X placeholder with ``N`` consecutive X's.

    The three lengths are applied in N-to-C order (CDR1, CDR2, CDR3).  Each
    replacement updates the search index so earlier expansions never collide
    with later ``find`` calls.
    """
    if min(cdr_lengths) <= 0:
        raise ValueError("CDR lengths must be positive integers.")

    seq = sequence
    cursor = 0
    for cdr_len in cdr_lengths:
        idx = seq.find("X", cursor)
        if idx == -1:
            raise ValueError(
                "Template chain has fewer than 3 X markers; "
                "cannot expand all CDRs."
            )
        seq = seq[:idx] + ("X" * cdr_len) + seq[idx + 1:]
        cursor = idx + cdr_len
    return seq

def parse_range(spec: str) -> List[int]:
    """Parse a length spec like ``"7"``, ``"7-12"`` or ``"7,9,11"``."""
    spec = spec.strip()
    if not spec:
        raise ValueError("Empty range specification.")
    if "," in spec:
        return [int(x) for x in spec.split(",") if x.strip()]
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        lo_i, hi_i = int(lo), int(hi)
        if lo_i > hi_i:
            raise ValueError(f"Invalid range '{spec}': lower bound > upper bound.")
        return list(range(lo_i, hi_i + 1))
    return [int(spec)]

def resolve_lengths(fixed: Optional[int],
                    spec: Optional[str],
                    default: int) -> List[int]:
    """Resolve a CDR length axis from CLI flags.

    Priority: explicit ``--cdrXX_range`` (grid spec) > ``--cdrXX`` (single int)
    > ``default`` (single int).
    """
    if spec is not None:
        return parse_range(spec)
    if fixed is not None:
        return [fixed]
    return [default]

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expand single-X CDR placeholders in a VHH or Fab framework "
            "template (IMGT numbering) into IgGM-ready masked FASTA files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ------------------------------------------------------------------
    # Template input
    # ------------------------------------------------------------------
    src = parser.add_argument_group("template input")
    src.add_argument(
        "--template", "-tf", type=str, default=None,
        help=("Path to a FASTA file containing one or more templates. "
              "VHH templates have one record per template; Fab templates "
              "have two consecutive records (heavy then light). Each chain "
              "must carry exactly 3 single-X markers (one per IMGT CDR)."),
    )
    src.add_argument(
        "--template_id", type=str, default=None,
        help=("Template id to use (matches the heavy-chain FASTA header). "
              "When --template has multiple templates, this picks one."),
    )
    src.add_argument(
        "--all_templates", action="store_true",
        help=("Expand the same CDR length combination across every template "
              "in the FASTA. Requires --output_dir."),
    )

    # ------------------------------------------------------------------
    # CDR length spec
    # ------------------------------------------------------------------
    fixed = parser.add_argument_group("CDR lengths (single value per CDR)")
    fixed.add_argument("--cdrh1", type=int, default=None, help="CDR-H1 length.")
    fixed.add_argument("--cdrh2", type=int, default=None, help="CDR-H2 length.")
    fixed.add_argument("--cdrh3", type=int, default=None, help="CDR-H3 length.")
    fixed.add_argument("--cdrl1", type=int, default=None,
                       help="CDR-L1 length (Fab only).")
    fixed.add_argument("--cdrl2", type=int, default=None,
                       help="CDR-L2 length (Fab only).")
    fixed.add_argument("--cdrl3", type=int, default=None,
                       help="CDR-L3 length (Fab only).")

    grid = parser.add_argument_group("CDR length grid (scan)")
    grid.add_argument("--cdrh1_range", type=str, default=None,
                      help="CDR-H1 length range, e.g. '6-8' or '6,7,8'.")
    grid.add_argument("--cdrh2_range", type=str, default=None,
                      help="CDR-H2 length range, e.g. '7-9'.")
    grid.add_argument("--cdrh3_range", type=str, default=None,
                      help="CDR-H3 length range, e.g. '7-19'.")
    grid.add_argument("--cdrl1_range", type=str, default=None,
                      help="CDR-L1 length range (Fab only).")
    grid.add_argument("--cdrl2_range", type=str, default=None,
                      help="CDR-L2 length range (Fab only).")
    grid.add_argument("--cdrl3_range", type=str, default=None,
                      help="CDR-L3 length range (Fab only).")

    # ------------------------------------------------------------------
    # Antigen
    # ------------------------------------------------------------------
    ag = parser.add_argument_group("antigen (optional)")
    ag.add_argument("--antigen_pdb", type=str, default=None,
                    help=("Antigen PDB file. The chain selected via "
                          "--antigen_chain is converted to a 1-letter sequence."))
    ag.add_argument("--antigen_fasta", type=str, default=None,
                    help="Antigen FASTA file (alternative to --antigen_pdb).")
    ag.add_argument("--antigen_chain", type=str, default="A",
                    help=("Antigen chain id to read from the PDB / FASTA "
                          "(default: A). The chain id written into the output "
                          "FASTA is the same value (must match the antigen "
                          "PDB you pass to design.py)."))
    ag.add_argument("--antigen_seq", type=str, default=None,
                    help="Antigen sequence given inline (overrides files).")

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    out = parser.add_argument_group("output")
    out.add_argument("--output", "-o", type=str, default=None,
                     help="Output FASTA path (single-FASTA mode).")
    out.add_argument("--output_dir", type=str, default=None,
                     help="Output directory (grid / --all_templates mode).")
    out.add_argument(
        "--name_pattern_vhh", type=str,
        default="VHH_{template_id}_H1_{h1}_H2_{h2}_H3_{h3}.fasta",
        help=("Filename pattern for VHH grid output. Available fields: "
              "template_id, h1, h2, h3."),
    )
    out.add_argument(
        "--name_pattern_fab", type=str,
        default=("Fab_{template_id}"
                 "_H1_{h1}_H2_{h2}_H3_{h3}"
                 "_L1_{l1}_L2_{l2}_L3_{l3}.fasta"),
        help=("Filename pattern for Fab grid output. Available fields: "
              "template_id, h1, h2, h3, l1, l2, l3."),
    )

    return parser

def resolve_antigen(args: argparse.Namespace) -> Optional[str]:
    """Return the antigen sequence according to the user-provided sources."""
    if args.antigen_seq:
        return args.antigen_seq
    if args.antigen_pdb:
        return read_antigen_sequence_from_pdb(args.antigen_pdb,
                                              args.antigen_chain)
    if args.antigen_fasta:
        return read_antigen_sequence_from_fasta(args.antigen_fasta,
                                                args.antigen_chain)
    return None

def resolve_templates(args: argparse.Namespace) -> List[Template]:
    """Build the list of templates to operate on, honouring CLI filters."""
    if args.template is None:
        raise SystemExit("Error: --template is required.")

    templates = load_templates(args.template)

    if args.template_id is not None:
        templates = [t for t in templates if t.template_id == args.template_id]
        if not templates:
            raise SystemExit(
                f"Template id '{args.template_id}' not found in {args.template}."
            )
    elif not args.all_templates and len(templates) > 1:
        raise SystemExit(
            f"{args.template} contains {len(templates)} templates; "
            f"specify --template_id or pass --all_templates."
        )

    return templates

def is_grid_mode(args: argparse.Namespace, fab: bool) -> bool:
    range_flags = [args.cdrh1_range, args.cdrh2_range, args.cdrh3_range]
    if fab:
        range_flags += [args.cdrl1_range, args.cdrl2_range, args.cdrl3_range]
    return any(r is not None for r in range_flags) or args.all_templates

def build_records(template: Template,
                  h_lens: Tuple[int, int, int],
                  l_lens: Optional[Tuple[int, int, int]],
                  antigen_seq: Optional[str]) -> List[Tuple[str, str]]:
    """Materialise the FASTA records for one (template × CDR-length) point."""
    records: List[Tuple[str, str]] = [("H", expand_chain(template.heavy, h_lens))]
    if template.is_fab:
        assert l_lens is not None, "Fab template requires --cdrl1/2/3."
        records.append(("L", expand_chain(template.light, l_lens)))
    if antigen_seq is not None:
        records.append((ANTIGEN_CHAIN_ID, antigen_seq))
    return records

def format_filename(args: argparse.Namespace,
                    template: Template,
                    h_lens: Tuple[int, int, int],
                    l_lens: Optional[Tuple[int, int, int]]) -> str:
    if template.is_fab:
        return args.name_pattern_fab.format(
            template_id=template.template_id,
            h1=h_lens[0], h2=h_lens[1], h3=h_lens[2],
            l1=l_lens[0], l2=l_lens[1], l3=l_lens[2],
        )
    return args.name_pattern_vhh.format(
        template_id=template.template_id,
        h1=h_lens[0], h2=h_lens[1], h3=h_lens[2],
    )

def run(args: argparse.Namespace) -> None:
    templates = resolve_templates(args)
    antigen_seq = resolve_antigen(args)

    # All templates loaded from one file share the same flavor (VHH or Fab).
    fab = templates[0].is_fab
    if fab and any(not t.is_fab for t in templates):
        raise SystemExit("Mixed VHH / Fab records in one file is not supported.")

    # Resolve length axes, applying defaults for VHH only (Fab requires
    # explicit light-chain lengths).
    h1 = resolve_lengths(args.cdrh1, args.cdrh1_range, default=7)
    h2 = resolve_lengths(args.cdrh2, args.cdrh2_range, default=8)
    h3 = resolve_lengths(args.cdrh3, args.cdrh3_range, default=12)

    if fab:
        if args.cdrl1 is None and args.cdrl1_range is None:
            raise SystemExit("Fab template requires --cdrl1 or --cdrl1_range.")
        if args.cdrl2 is None and args.cdrl2_range is None:
            raise SystemExit("Fab template requires --cdrl2 or --cdrl2_range.")
        if args.cdrl3 is None and args.cdrl3_range is None:
            raise SystemExit("Fab template requires --cdrl3 or --cdrl3_range.")
        l1 = resolve_lengths(args.cdrl1, args.cdrl1_range, default=6)
        l2 = resolve_lengths(args.cdrl2, args.cdrl2_range, default=3)
        l3 = resolve_lengths(args.cdrl3, args.cdrl3_range, default=9)
    else:
        l1 = l2 = l3 = [None]  # type: ignore[list-item]

    grid_mode = is_grid_mode(args, fab)

    if grid_mode:
        if args.output_dir is None:
            raise SystemExit("Error: --output_dir is required in grid / "
                             "--all_templates mode.")
        os.makedirs(args.output_dir, exist_ok=True)

        total = 0
        for template in templates:
            for combo in itertools.product(h1, h2, h3, l1, l2, l3):
                h_lens = combo[:3]
                l_lens = combo[3:] if fab else None
                records = build_records(template, h_lens, l_lens, antigen_seq)
                fname = format_filename(args, template, h_lens, l_lens)
                out_path = os.path.join(args.output_dir, fname)
                write_fasta(out_path, records)
                total += 1

        print(f"[ok] wrote {total} FASTA file(s) to {args.output_dir}")
        print(f"     templates={len(templates)}  flavor={'Fab' if fab else 'VHH'}  "
              f"H1={h1} H2={h2} H3={h3}"
              + (f" L1={l1} L2={l2} L3={l3}" if fab else "")
              + f"  antigen={'yes' if antigen_seq else 'no'}")
        return

    # ---- single-FASTA mode ----
    if args.output is None:
        raise SystemExit("Error: --output is required when not in grid mode.")
    if len(templates) != 1:
        raise SystemExit(
            "Single-FASTA mode expects exactly one template; use --template_id."
        )
    template = templates[0]
    h_lens = (h1[0], h2[0], h3[0])
    l_lens = (l1[0], l2[0], l3[0]) if fab else None
    records = build_records(template, h_lens, l_lens, antigen_seq)
    write_fasta(args.output, records)

    print(f"[ok] wrote {args.output}")
    summary = (f"     template_id={template.template_id}  "
               f"flavor={'Fab' if fab else 'VHH'}  "
               f"H1={h_lens[0]} H2={h_lens[1]} H3={h_lens[2]}")
    if fab:
        summary += f"  L1={l_lens[0]} L2={l_lens[1]} L3={l_lens[2]}"
    summary += f"  antigen={'yes' if antigen_seq else 'no'}"
    print(summary)

def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    run(args)
    return 0

if __name__ == "__main__":
    sys.exit(main())
