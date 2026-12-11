# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""CSV utilities for ranking scores and batch summaries."""

import csv
import os


def write_ranking_csv(csv_path, records):
    """Write per-sample ranking records to CSV.

    Args:
        csv_path: output CSV file path.
        records: list of dicts with keys like seed, sample, ranking_confidence.
    """
    if not records:
        return

    optional = ['ranking_confidence', 'ipTM', 'plddt_binder', 'plddt_design']
    fieldnames = ['seed', 'sample'] + [k for k in optional
                                       if any(k in r for r in records)]

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {k: record.get(k, '') for k in fieldnames}
            for k in fieldnames:
                if k != 'seed' and isinstance(row[k], float):
                    row[k] = f'{row[k]:.4f}'
            writer.writerow(row)


def write_batch_summary(csv_path, summary_records):
    """Write a global batch summary CSV with the best seed per task.

    Args:
        csv_path: output CSV file path.
        summary_records: list of summary dicts.
    """
    if not summary_records:
        return

    optional = ['best_sample', 'best_ranking_confidence', 'best_ipTM',
                'best_plddt_binder', 'best_plddt_design',
                'num_seeds', 'elapsed_sec']
    fieldnames = ['name', 'task', 'best_seed'] + [
        k for k in optional if any(k in r for r in summary_records)]

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in summary_records:
            row = {k: record.get(k, '') for k in fieldnames}
            for k in fieldnames:
                if isinstance(row[k], float):
                    row[k] = f'{row[k]:.4f}'
            writer.writerow(row)


def read_ranking_csv(csv_path):
    """Read ranking records from a previously written CSV file."""
    int_keys = ('seed', 'sample')
    float_keys = ('ranking_confidence', 'ipTM', 'plddt_binder', 'plddt_design')

    records = []
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            record = {}
            for k in int_keys:
                if row.get(k):
                    record[k] = int(row[k])
            for k in float_keys:
                if row.get(k):
                    record[k] = float(row[k])
            records.append(record)
    return records


def is_task_completed(output_dir, name, seeds, num_samples=1):
    """Whether the output directory already covers every (seed, sample) pair.

    Used by `--resume` to skip finished tasks. Falls back to checking the
    presence of `<name>.fasta` for legacy outputs that lack a CSV.
    """
    csv_path = os.path.join(output_dir, f'{name}_ranking_scores.csv')
    if not os.path.exists(csv_path):
        return os.path.exists(os.path.join(output_dir, f'{name}.fasta'))

    try:
        with open(csv_path, 'r') as f:
            completed = {(int(row.get('seed', 0)), int(row.get('sample', 0)))
                         for row in csv.DictReader(f)}
        expected = {(s, i) for s in seeds for i in range(num_samples)}
        return expected.issubset(completed)
    except Exception:
        return False
