# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Progress tracking utilities for batch inference."""

import logging
import sys
import time

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def format_seconds(seconds):
    """Format seconds to HH:MM:SS."""
    if seconds is None or seconds < 0:
        return '--:--:--'
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f'{h:02d}:{m:02d}:{s:02d}'


def log_progress_snapshot(done, total, start_time, completed, skipped, failed):
    """Print batch progress snapshot (fallback when tqdm is unavailable)."""
    if total <= 0:
        return

    ratio = done / total
    percent = ratio * 100
    bar_width = 24
    bar_filled = int(bar_width * ratio)
    bar = '#' * bar_filled + '-' * (bar_width - bar_filled)

    elapsed = time.time() - start_time
    eta = (elapsed / done) * (total - done) if done > 0 else None
    logging.info(
        'Progress [%s] %d/%d (%.1f%%) | ETA=%s | ok=%d skip=%d fail=%d',
        bar, done, total, percent, format_seconds(eta),
        completed, skipped, failed,
    )


def create_progress_bar(total):
    """Create a tqdm progress bar if available and in interactive terminal.

    Args:
        total: total number of items

    Returns:
        pbar: tqdm progress bar or None
    """
    if tqdm is not None and total > 0 and sys.stderr.isatty():
        pbar = tqdm(
            total=total,
            desc='Batch Inference',
            dynamic_ncols=True,
            bar_format=(
                '{l_bar}{bar}| {n_fmt}/{total_fmt} '
                '[{elapsed}<{remaining}, {rate_fmt}]'
            ),
        )
        pbar.set_postfix(ok=0, skip=0, fail=0)
        return pbar
    elif total > 0:
        if tqdm is None:
            logging.info('tqdm unavailable, using log output for progress (with ETA)')
        else:
            logging.info('Non-interactive terminal detected, using log output for progress (with ETA)')
    return None


def build_summary_record(name, task, seeds, ranking_records, elapsed):
    """Build summary record from ranking records.

    Best score priority: ranking_confidence > ipTM > plddt_binder.

    Args:
        name: task name
        task: task type
        seeds: seed list
        ranking_records: ranking records for this task
        elapsed: elapsed time (seconds)

    Returns:
        summary: summary dict
    """
    summary = {
        'name': name,
        'task': task,
        'num_seeds': len(seeds),
        'elapsed_sec': round(elapsed, 1),
    }

    if not ranking_records:
        summary['best_seed'] = seeds[0] if seeds else ''
        return summary

    best_record = None
    best_score = -1.0
    for record in ranking_records:
        score = record.get('ranking_confidence',
                           record.get('ipTM',
                           record.get('plddt_binder', 0)))
        if score > best_score:
            best_score = score
            best_record = record

    if best_record is not None:
        summary['best_seed'] = best_record.get('seed', '')
        summary['best_sample'] = best_record.get('sample', '')
        if 'ranking_confidence' in best_record:
            summary['best_ranking_confidence'] = best_record['ranking_confidence']
        if 'ipTM' in best_record:
            summary['best_ipTM'] = best_record['ipTM']
        if 'plddt_binder' in best_record:
            summary['best_plddt_binder'] = best_record['plddt_binder']
        if 'plddt_design' in best_record:
            summary['best_plddt_design'] = best_record['plddt_design']

    return summary
