#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generic IgGM affinity-maturation result collector.

This script aggregates the per-sample FASTA files emitted by an IgGM
``affinity_maturation`` (or ``fr_design``) run and turns them into
human-readable artefacts:

* ``<prefix>_dup.csv``              -- every generated sequence (with duplicates)
* ``<prefix>_dedup.csv``            -- unique sequences only
* ``<prefix>_dedup_diff_freq.csv``  -- unique sequences + per-residue mutations
                                       (vs. the reference sequence) + occurrence
                                       count
* ``<prefix>_position_stats.csv``   -- per-masked-position amino acid frequency
                                       table (one row per masked residue, 20
                                       columns ``Freq_<AA>`` plus a summary)
* ``<prefix>_suggested_mutations.csv`` -- mutations seen at frequency >= a user
                                          threshold
* ``dup/{logo,stacked_bar_chart}.png``       -- amino acid logo / stacked bars
                                                (of duplicated sequences)
* ``original/{logo,stacked_bar_chart}.png``  -- same for the wild-type reference,
                                                useful to overlay against ``dup``

The script auto-detects whether the task is a VHH (heavy chain only) or a Fab
(heavy + light) by inspecting the mask FASTA: any record whose id starts with
``H`` or ``L`` is treated as antibody, anything else (typically ``A``) is the
antigen and ignored for the analysis.

Both single-task and batch invocations are supported:

(1) Single task via flags::

      python scripts/collect_maturation_results.py \\
          --task-name 8hpu_CDR_H3 \\
          --mask    examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta \\
          --reference examples/fasta.files.native/8hpu_M_N_A.fasta \\
          --fasta-dir outputs/maturation/8hpu_CDR_H3

(2) Several tasks at once -- repeat ``--task``, each value is a 4-tuple
    ``name:mask_fasta:reference_fasta:fasta_dir``::

      python scripts/collect_maturation_results.py \\
          --task 8hpu_CDR_H3:examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_H3.fasta:examples/fasta.files.native/8hpu_M_N_A.fasta:outputs/maturation/8hpu_CDR_H3 \\
          --task 8hpu_CDR_All:examples/fasta.files.design/8hpu_M_N_A/8hpu_M_N_A_CDR_All.fasta:examples/fasta.files.native/8hpu_M_N_A.fasta:outputs/maturation/8hpu_CDR_All

The reference FASTA is the sequence used to compute mutation differences. For
projects with **fixed pre-mutations** already locked in (e.g. a previous round
of maturation produced a partially humanized variant you want to keep),
point ``--reference`` to the **post-fixation** sequence so that the diff column
reflects the mutations IgGM proposed *on top of* those fixes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import warnings
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")

import numpy as np
import pandas as pd

# Plotting libraries are imported lazily inside the plot helpers so that the
# CSV/statistics half of this script keeps working in environments where
# logomaker / matplotlib / seaborn are not installed.


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AA_LIST: List[str] = list("ACDEFGHIKLMNPQRSTVWY")
ANTIBODY_CHAIN_IDS: Tuple[str, ...] = ("H", "L")  # ids treated as antibody chains
DEFAULT_RESULTS_ROOT: str = "outputs/maturation/results"


# ---------------------------------------------------------------------------
# FASTA utilities
# ---------------------------------------------------------------------------


def _parse_fasta_string(fasta_string: str) -> "OrderedDict[str, str]":
    """Parse a FASTA string into ``{record_id: sequence}``."""
    sequences: "OrderedDict[str, str]" = OrderedDict()
    current_id: Optional[str] = None
    for raw in fasta_string.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            current_id = line[1:].split(None, 1)[0]
            sequences[current_id] = ""
            continue
        if current_id is None:
            raise ValueError("FASTA content does not start with a '>' header line")
        sequences[current_id] += line
    return sequences


def parse_fasta(path: str) -> "OrderedDict[str, str]":
    """Read a FASTA file (plain or gzip) into an ordered ``{id: sequence}`` map."""
    open_fn = partial(gzip.open, mode="rt") if path.endswith(".gz") else partial(open, mode="r")
    with open_fn(path) as f:
        return _parse_fasta_string(f.read())


def select_antibody_records(records: "OrderedDict[str, str]") -> "OrderedDict[str, str]":
    """Return only antibody chains (H, L), preserving FASTA order.

    Records whose id does not start with H/L (typically the antigen chain) are
    dropped because they are identical across all generated samples.
    """
    selected: "OrderedDict[str, str]" = OrderedDict()
    for record_id, seq in records.items():
        if record_id and record_id[0].upper() in ANTIBODY_CHAIN_IDS:
            selected[record_id[0].upper()] = seq
    if not selected:
        raise ValueError(
            "No antibody chains (id starting with 'H' or 'L') found in FASTA"
        )
    return selected


# ---------------------------------------------------------------------------
# Per-task data containers
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    """A single maturation task to be aggregated."""

    name: str
    mask_fasta: str
    reference_fasta: str
    fasta_dir: str
    output_dir: Optional[str] = None  # defaults to <results_root>/<name>


# ---------------------------------------------------------------------------
# Mask handling
# ---------------------------------------------------------------------------


def get_mask_positions(mask_records: "OrderedDict[str, str]") -> Dict[str, List[int]]:
    """Return 0-based mask-X positions per antibody chain id."""
    return {
        chain_id: [i for i, ch in enumerate(seq) if ch == "X"]
        for chain_id, seq in mask_records.items()
    }


# ---------------------------------------------------------------------------
# Result collection
# ---------------------------------------------------------------------------


def collect_fasta_results(
    fasta_dir: str, antibody_chain_ids: Sequence[str]
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Walk ``fasta_dir`` and return ``(per-sample chain dicts, file names)``.

    Each ``per-sample chain dict`` is ``{chain_id: sequence}`` for the antibody
    chains only, missing chains are silently skipped.
    """
    if not os.path.isdir(fasta_dir):
        print(f"  [warn] FASTA directory not found: {fasta_dir}")
        return [], []

    fasta_names = sorted(f for f in os.listdir(fasta_dir) if f.endswith(".fasta"))
    print(f"  Found {len(fasta_names)} FASTA file(s) in {fasta_dir}")

    samples: List[Dict[str, str]] = []
    filenames: List[str] = []
    for name in fasta_names:
        path = os.path.join(fasta_dir, name)
        try:
            records = parse_fasta(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] failed to parse {name}: {exc}")
            continue
        sample = {
            cid: records[cid]
            for cid in antibody_chain_ids
            if cid in records
        }
        if not sample:
            # try chain ids stripped to first character, mirroring select_antibody_records
            normalised = {k[0].upper(): v for k, v in records.items()}
            sample = {cid: normalised[cid] for cid in antibody_chain_ids if cid in normalised}
        if not sample:
            print(f"  [warn] no antibody chains in {name}, skipped")
            continue
        samples.append(sample)
        filenames.append(name)
    return samples, filenames


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def analyze_position_frequencies(
    samples: Sequence[Dict[str, str]],
    reference: Dict[str, str],
    mask_positions: Dict[str, List[int]],
) -> pd.DataFrame:
    """Build a per-position amino acid frequency table across all samples."""
    if not samples:
        return pd.DataFrame()

    rows: List[Dict[str, object]] = []
    n_samples = len(samples)
    for chain_id, positions in mask_positions.items():
        ref_seq = reference.get(chain_id)
        if ref_seq is None:
            print(f"  [warn] reference is missing chain '{chain_id}', skipped")
            continue
        for pos in positions:
            orig_aa = ref_seq[pos] if pos < len(ref_seq) else "?"
            counts: Dict[str, int] = defaultdict(int)
            for sample in samples:
                seq = sample.get(chain_id)
                if seq is not None and pos < len(seq):
                    counts[seq[pos]] += 1
            freqs = {aa: counts.get(aa, 0) / n_samples for aa in AA_LIST}
            top_aa = max(freqs, key=freqs.get)
            row: Dict[str, object] = {
                "Chain": chain_id,
                "Position": pos + 1,  # report 1-based positions
                "Original_AA": orig_aa,
                "Top_AA": top_aa,
                "Top_Freq": f"{freqs[top_aa]:.4f}",
                "Mutation_Rate": f"{1.0 - freqs.get(orig_aa, 0.0):.4f}",
            }
            for aa in AA_LIST:
                row[f"Freq_{aa}"] = f"{freqs[aa]:.4f}"
            rows.append(row)
    return pd.DataFrame(rows)


def find_suggested_mutations(stats_df: pd.DataFrame, freq_threshold: float) -> pd.DataFrame:
    """Pick ``(chain, position, aa)`` triples whose frequency meets the threshold."""
    if stats_df.empty:
        return pd.DataFrame()

    suggestions: List[Dict[str, object]] = []
    for _, row in stats_df.iterrows():
        chain = row["Chain"]
        pos = int(row["Position"])
        orig = row["Original_AA"]
        for aa in AA_LIST:
            if aa == orig:
                continue
            freq = float(row[f"Freq_{aa}"])
            if freq >= freq_threshold:
                suggestions.append(
                    {
                        "Chain": chain,
                        "Position": pos,
                        "From": orig,
                        "To": aa,
                        "Frequency": f"{freq:.4f}",
                        "Mutation": f"{chain}:{orig}{pos}{aa}",
                    }
                )
    return pd.DataFrame(suggestions)


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------


def _format_chain_columns(chain_ids: Sequence[str]) -> List[str]:
    return [f"antibody_seq_{cid.lower()}" for cid in chain_ids]


def _diff_string(
    sample: Dict[str, str], reference: Dict[str, str], chain_ids: Sequence[str]
) -> Tuple[str, int]:
    """Return ``(human-readable diff, total mutation count)`` vs. the reference."""
    parts: List[str] = []
    total = 0
    for cid in chain_ids:
        seq = sample.get(cid, "")
        ref = reference.get(cid, "")
        for i in range(min(len(seq), len(ref))):
            if seq[i] != ref[i]:
                parts.append(f"{cid}:{ref[i]}{i + 1}{seq[i]}")
                total += 1
    return "; ".join(parts), total


def write_csvs(
    samples: Sequence[Dict[str, str]],
    filenames: Sequence[str],
    reference: Dict[str, str],
    chain_ids: Sequence[str],
    out_dir: str,
    prefix: str,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Emit dup / dedup / dedup_diff_freq CSVs. Returns dedup samples & filenames."""
    os.makedirs(out_dir, exist_ok=True)
    chain_cols = _format_chain_columns(chain_ids)

    # --- dup ---------------------------------------------------------------
    dup_path = os.path.join(out_dir, f"{prefix}_dup.csv")
    with open(dup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", *chain_cols])
        for fname, sample in zip(filenames, samples):
            writer.writerow([fname, *(sample.get(cid, "") for cid in chain_ids)])
    print(f"  Wrote: {dup_path}")

    # --- dedup -------------------------------------------------------------
    seen: set = set()
    dedup_samples: List[Dict[str, str]] = []
    dedup_files: List[str] = []
    for fname, sample in zip(filenames, samples):
        key = tuple(sample.get(cid, "") for cid in chain_ids)
        if key in seen:
            continue
        seen.add(key)
        dedup_samples.append(sample)
        dedup_files.append(fname)

    dedup_path = os.path.join(out_dir, f"{prefix}_dedup.csv")
    with open(dedup_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", *chain_cols])
        for fname, sample in zip(dedup_files, dedup_samples):
            writer.writerow([fname, *(sample.get(cid, "") for cid in chain_ids)])
    print(f"  Wrote: {dedup_path}")

    # --- dedup + diff + freq ----------------------------------------------
    freq_counter: Dict[Tuple[str, ...], int] = defaultdict(int)
    for sample in samples:
        freq_counter[tuple(sample.get(cid, "") for cid in chain_ids)] += 1

    diff_path = os.path.join(out_dir, f"{prefix}_dedup_diff_freq.csv")
    with open(diff_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["filename", *chain_cols, "Change_Info", "Change_Num", "Frequency"]
        )
        for fname, sample in zip(dedup_files, dedup_samples):
            change_str, change_num = _diff_string(sample, reference, chain_ids)
            key = tuple(sample.get(cid, "") for cid in chain_ids)
            writer.writerow(
                [fname, *(sample.get(cid, "") for cid in chain_ids), change_str, change_num, freq_counter[key]]
            )
    print(f"  Wrote: {diff_path}")

    return dedup_samples, dedup_files


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _build_color_map() -> Dict[str, Tuple[float, float, float, float]]:
    from seaborn import palettes  # lazy import

    colors = palettes.color_palette("cubehelix", 26)
    color_map: Dict[str, Tuple[float, float, float, float]] = {}
    for i, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        if letter == "X":
            color_map[letter] = (1.0, 1.0, 1.0, 0.0)  # transparent for masked
        else:
            color_map[letter] = colors[i]
    return color_map


def plot_chain_distribution(
    samples: Sequence[Dict[str, str]],
    chain_id: str,
    positions: Sequence[int],
    title: str,
    out_dir: str,
    maturation_emphasis: bool = True,
) -> None:
    """Render stacked bar + sequence-logo plots for one antibody chain."""
    if not samples or not positions:
        return

    try:
        import logomaker  # lazy import
        import matplotlib

        matplotlib.use("Agg")  # headless-safe
        from matplotlib import pyplot as plt
    except ImportError as exc:
        print(f"  [warn] plotting libraries unavailable ({exc}); skipping plots")
        return

    os.makedirs(out_dir, exist_ok=True)

    sub_seqs: List[str] = []
    for sample in samples:
        seq = sample.get(chain_id)
        if seq is None:
            continue
        try:
            sub_seqs.append("".join(seq[p] for p in positions))
        except IndexError:
            continue
    if not sub_seqs:
        return

    counts_df = logomaker.alignment_to_matrix(sequences=sub_seqs, to_type="counts")
    counts_df[:] = counts_df.values / counts_df.sum(axis=1).values.reshape(-1, 1)

    if maturation_emphasis:
        # Visually amplify deviations from a strongly conserved residue.
        n = len(positions)
        # ``DataFrame.map`` was added in pandas 2.1 (it superseded
        # ``applymap``). Fall back to ``applymap`` on older versions.
        elementwise = getattr(counts_df, "map", None) or counts_df.applymap
        counts_df = elementwise(
            lambda x: 1 - n * (1 - x) if 0.5 < x < 1.0 else (x * n if 0 < x < 0.5 else x)
        )

    plot_df = counts_df.copy()
    plot_df.index = np.arange(1, len(plot_df) + 1)
    x_ticks = [p + 1 for p in positions]
    color_map = _build_color_map()

    # Stacked bar chart
    ax = plot_df.plot(kind="bar", color=color_map, stacked=True, figsize=(max(8, len(positions) * 0.6), 2.5))
    plt.title(f"Amino acid mutation probability - {title} (chain {chain_id})")
    plt.xlabel("Residue index")
    plt.ylabel("Proportion (%)")
    ax.set_xticks(np.arange(0, len(plot_df)))
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xticklabels(x_ticks, rotation=0)
    ax.set_yticklabels([f"{int(round(v * 100))}" for v in ax.get_yticks()], rotation=0)
    ax.legend(title="Amino Acids", bbox_to_anchor=(1.05, 1.0), loc="upper left", ncol=3)
    plt.tight_layout()
    bar_path = os.path.join(out_dir, f"stacked_bar_chart_{chain_id}.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()

    # Sequence logo
    fig, ax = plt.subplots(1, 1, figsize=(max(6, len(positions)), 2.5))
    ss_logo = logomaker.Logo(
        plot_df,
        width=0.8,
        vpad=0.05,
        fade_below=0.2,
        stack_order="big_on_top",
        color_scheme=color_map,
        ax=ax,
    )
    ss_logo.style_spines(spines=["left", "right"], visible=False)
    ss_logo.ax.set_ylabel("Probability")
    ss_logo.ax.set_xlabel("Amino acid position")
    ax.set_xticks(np.arange(1, len(plot_df) + 1))
    ax.set_xticklabels(x_ticks, rotation=0)
    ax.set_yticklabels([f"{int(round(v * 100))}" for v in ax.get_yticks()])
    plt.title(f"{title} (chain {chain_id})")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    logo_path = os.path.join(out_dir, f"logo_{chain_id}.png")
    plt.savefig(logo_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"  Plots: {bar_path}, {logo_path}")


# ---------------------------------------------------------------------------
# Per-task driver
# ---------------------------------------------------------------------------


def run_task(task: TaskSpec, results_root: str, freq_threshold: float) -> None:
    print("\n" + "-" * 80)
    print(f"Task: {task.name}")
    print("-" * 80)

    if not os.path.isfile(task.mask_fasta):
        print(f"  [error] mask FASTA not found: {task.mask_fasta}")
        return
    if not os.path.isfile(task.reference_fasta):
        print(f"  [error] reference FASTA not found: {task.reference_fasta}")
        return

    mask_records = select_antibody_records(parse_fasta(task.mask_fasta))
    reference_records = select_antibody_records(parse_fasta(task.reference_fasta))
    chain_ids = list(mask_records.keys())

    # sanity-check chain agreement
    for cid in chain_ids:
        if cid not in reference_records:
            print(f"  [error] reference is missing chain '{cid}', skipping task")
            return
        if len(reference_records[cid]) != len(mask_records[cid]):
            print(
                f"  [warn] chain '{cid}' length differs between mask "
                f"({len(mask_records[cid])}) and reference "
                f"({len(reference_records[cid])})"
            )

    mask_positions = get_mask_positions(mask_records)
    total_mask = sum(len(p) for p in mask_positions.values())
    print(f"  Antibody chains: {chain_ids}")
    for cid, positions in mask_positions.items():
        print(f"    chain {cid}: {len(positions)} masked position(s) -> {[p + 1 for p in positions]}")
    print(f"  Total masked positions: {total_mask}")

    samples, filenames = collect_fasta_results(task.fasta_dir, chain_ids)
    if not samples:
        print("  No samples collected, nothing to do.")
        return

    out_dir = task.output_dir or os.path.join(results_root, task.name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"  Output directory: {out_dir}")

    # --- CSV outputs -------------------------------------------------------
    write_csvs(samples, filenames, reference_records, chain_ids, out_dir, prefix=task.name)

    # --- Stats + suggestions ----------------------------------------------
    stats_df = analyze_position_frequencies(samples, reference_records, mask_positions)
    if not stats_df.empty:
        stats_path = os.path.join(out_dir, f"{task.name}_position_stats.csv")
        stats_df.to_csv(stats_path, index=False)
        print(f"  Wrote: {stats_path}")

        suggestions = find_suggested_mutations(stats_df, freq_threshold)
        if not suggestions.empty:
            sugg_path = os.path.join(out_dir, f"{task.name}_suggested_mutations.csv")
            suggestions.to_csv(sugg_path, index=False)
            print(f"  Wrote: {sugg_path}")
            print(f"\n  Suggested mutations (frequency >= {freq_threshold:.0%}):")
            for _, row in suggestions.iterrows():
                print(f"    {row['Mutation']}  (freq={row['Frequency']})")
        else:
            print(f"  No mutations exceed frequency threshold {freq_threshold:.0%}")

    # --- Plots -------------------------------------------------------------
    dup_dir = os.path.join(out_dir, "dup")
    original_dir = os.path.join(out_dir, "original")
    for cid, positions in mask_positions.items():
        plot_chain_distribution(samples, cid, positions, task.name, dup_dir, maturation_emphasis=True)
        plot_chain_distribution([reference_records], cid, positions, f"{task.name}_original", original_dir, maturation_emphasis=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_task_arg(value: str) -> TaskSpec:
    """``name:mask:reference:fasta_dir[:output_dir]`` -> :class:`TaskSpec`."""
    parts = value.split(":")
    if len(parts) not in (4, 5):
        raise argparse.ArgumentTypeError(
            f"--task expects 'name:mask:reference:fasta_dir[:output_dir]', got '{value}'"
        )
    name, mask, reference, fasta_dir = parts[:4]
    output_dir = parts[4] if len(parts) == 5 else None
    return TaskSpec(name=name, mask_fasta=mask, reference_fasta=reference,
                    fasta_dir=fasta_dir, output_dir=output_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate IgGM affinity-maturation FASTAs into CSV stats and plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Multi-task batch mode
    parser.add_argument(
        "--task", action="append", type=_parse_task_arg, default=[],
        metavar="NAME:MASK:REF:FASTA_DIR[:OUT_DIR]",
        help="Add one task; may be supplied multiple times.",
    )

    # Single-task convenience flags (used only when --task is not given)
    parser.add_argument("--task-name", help="Single-task: identifier (used as output sub-dir name and CSV prefix).")
    parser.add_argument("--mask",       help="Single-task: mask FASTA with X markers on H/L chain(s).")
    parser.add_argument("--reference",  help="Single-task: reference (post-fixation) FASTA used for diffs.")
    parser.add_argument("--fasta-dir",  help="Single-task: directory containing IgGM-generated FASTAs.")
    parser.add_argument("--output-dir", help="Single-task: override the per-task output directory.")

    # Global options
    parser.add_argument(
        "--results-root", default=DEFAULT_RESULTS_ROOT,
        help=f"Root directory for per-task outputs (default: {DEFAULT_RESULTS_ROOT}).",
    )
    parser.add_argument(
        "--freq-threshold", type=float, default=0.05,
        help="Minimum per-position frequency for a residue to be flagged as a "
             "suggested mutation (default: 0.05).",
    )
    return parser


def parse_args(argv: Optional[List[str]] = None) -> Tuple[List[TaskSpec], argparse.Namespace]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    tasks: List[TaskSpec] = list(args.task)
    if not tasks:
        required = (args.task_name, args.mask, args.reference, args.fasta_dir)
        if any(x is None for x in required):
            parser.error(
                "Either provide one or more --task, or all of "
                "--task-name --mask --reference --fasta-dir for the single-task mode."
            )
        tasks = [
            TaskSpec(
                name=args.task_name,
                mask_fasta=args.mask,
                reference_fasta=args.reference,
                fasta_dir=args.fasta_dir,
                output_dir=args.output_dir,
            )
        ]
    return tasks, args


def main(argv: Optional[List[str]] = None) -> int:
    tasks, args = parse_args(argv)

    print("=" * 80)
    print("IgGM affinity-maturation result collector")
    print("=" * 80)
    print(f"Number of tasks: {len(tasks)}")
    print(f"Results root   : {args.results_root}")
    print(f"Freq threshold : {args.freq_threshold:.0%}")

    for task in tasks:
        run_task(task, args.results_root, args.freq_threshold)

    print("\n" + "=" * 80)
    print("Done.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
