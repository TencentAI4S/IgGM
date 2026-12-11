# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Batch inference orchestration for IgGM antibody design.

Supports both JSON and FASTA+PDB input modes with resume, worker sharding,
and progress tracking.
"""

import functools
import logging
import os
import random
import time

from IgGM.utils.csv_utils import (
    is_task_completed,
    read_ranking_csv,
    write_batch_summary,
    write_ranking_csv,
)
from IgGM.utils.json_loader import (
    build_chains_from_fasta,
    build_chains_from_json_entry,
    infer_task_from_chains,
    load_json_entries,
)

from .progress import build_summary_record, create_progress_bar, log_progress_snapshot


def _setup_torch():
    """Lazy import torch and patch torch.load.

    Avoids loading torch when --help is requested.
    """
    import torch

    _original_torch_load = torch.load

    @functools.wraps(_original_torch_load)
    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load
    return torch


def _get_dtype_map():
    """Return precision mapping dict (lazy import torch)."""
    import torch
    return {
        'fp32': None,
        'fp16': torch.float16,
        'bf16': torch.bfloat16,
    }


def _load_designer(args):
    """Load AbDesigner with weight overrides from CLI args.

    Args:
        args: normalized command-line arguments

    Returns:
        designer: AbDesigner instance on the selected device
    """
    import torch
    from IgGM.deploy import AbDesigner
    from IgGM.model.pretrain import load_weights

    # Select device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda' and not torch.cuda.is_available():
        logging.warning('CUDA not available, falling back to CPU')
        device = torch.device('cpu')
    logging.info('Using device: %s', device)

    # Parse precision
    dtype = _get_dtype_map().get(args.precision)
    if dtype is not None:
        logging.info('Using %s precision for inference', args.precision)

    # Load weights with overrides
    igso3_override = getattr(args, 'igso3_buffer_path', None)
    weights = load_weights(
        version=args.version,
        task=args.effective_task,
        ckpt_path=getattr(args, 'ckpt_path', None),
        plm_path=getattr(args, 'plm_path', None),
        igso3_buffer_path=igso3_override,
        use_ppi_pt=getattr(args, 'use_ppi_pt', False),
    )

    # Apply additional CLI overrides for edge cases
    ckpt_path = getattr(args, 'ckpt_path', None)
    if ckpt_path and weights.get('design_path') != ckpt_path:
        weights['design_path'] = ckpt_path

    plm_path_override = getattr(args, 'plm_path', None)
    if plm_path_override and weights.get('plm_path') != plm_path_override:
        weights['plm_path'] = plm_path_override
        if getattr(args, 'use_ppi_pt', False):
            weights['plm_type'] = 'ppi'
        else:
            weights['plm_type'] = 'esm'

    igso3_buffer_path = getattr(args, 'igso3_buffer_path', None)
    if igso3_buffer_path:
        if igso3_buffer_path.lower() == 'none':
            weights['buffer_path'] = None
        elif os.path.exists(igso3_buffer_path):
            weights['buffer_path'] = igso3_buffer_path
        else:
            logging.warning('IGSO3 buffer file not found: %s, using default', igso3_buffer_path)

    # For v1.5 with use_ppi_pt, switch to PPI PLM
    if args.version == 'v1.5' and getattr(args, 'use_ppi_pt', False) and weights['plm_type'] != 'ppi':
        from IgGM.model.pretrain import esm_ppi_650m_ab
        weights['plm_type'] = 'ppi'
        if not getattr(args, 'plm_path', None):
            weights['plm_path'] = esm_ppi_650m_ab()

    logging.info('Loading model...')
    logging.info('  PLM type: %s', weights['plm_type'])
    logging.info('  PLM path: %s', weights['plm_path'])
    logging.info('  Design checkpoint: %s', weights['design_path'])
    logging.info('  IGSO3 buffer: %s', weights.get('buffer_path', 'N/A'))

    # Build designer
    ppi_path = weights["plm_path"] if weights["plm_type"] == "ppi" else None
    plm_path = weights["plm_path"] if weights["plm_type"] == "esm" else None
    buffer_path = weights["buffer_path"]

    designer = AbDesigner(
        config=args,
        ppi_path=ppi_path,
        design_path=weights["design_path"],
        buffer_path=buffer_path,
        plm_type=weights["plm_type"],
        plm_path=plm_path,
    )
    designer.to(device)

    # Apply precision conversion
    if dtype is not None:
        designer = designer.to(device=device, dtype=dtype)

    return designer


def run_json_entry(designer, entry, args):
    """Run inference for a single JSON entry.

    Loops modelSeeds then num_samples, producing per-entry output directory
    and ranking CSV.

    Args:
        designer: AbDesigner instance
        entry: JSON entry dict
        args: normalized command-line arguments

    Returns:
        ranking_records: ranking records for this entry
        task: actual task type used
    """
    import numpy as np
    import torch

    name = entry['name']
    seeds = entry.get('modelSeeds', [42])

    chains, inferred_task = build_chains_from_json_entry(
        entry, max_antigen_size=args.max_antigen_size
    )
    effective_task = infer_task_from_chains(chains, task_override=args.effective_task)

    if effective_task != inferred_task:
        logging.info('Task override: inferred=%s, using=%s', inferred_task, effective_task)

    logging.info('Input chains:')
    for c in chains:
        x_count = c['sequence'].count('X')
        logging.info('  %s: length=%d, design sites=%d', c['id'], len(c['sequence']), x_count)

    if args.init_from_input_cord:
        ligand_chains = chains[:-1]
        missing_coord = [c['id'] for c in ligand_chains if 'cord' not in c]
        if missing_coord:
            logging.warning(
                'init_from_input_cord enabled but chains %s lack PDB coordinates, using zero coords',
                ','.join(missing_coord),
            )

    output_dir = os.path.join(args.output, name)
    os.makedirs(output_dir, exist_ok=True)

    chunk_size = args.chunk_size
    num_samples = args.num_samples
    ranking_records = []

    for seed in seeds:
        logging.info('-' * 40)
        logging.info('seed=%d', seed)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        for sample_idx in range(num_samples):
            output_path = os.path.join(
                output_dir, f'{name}_seed-{seed}_model_{sample_idx}')

            logging.info('  seed=%d, sample=%d/%d -> %s',
                         seed, sample_idx + 1, num_samples, output_path)

            _, outputs = designer.infer_pdb(
                chains,
                filename=output_path,
                task=effective_task,
                pmsk_type=args.pmsk_type,
                n_steps=args.steps,
                chunk_size=chunk_size,
                init_from_input_cord=args.init_from_input_cord,
                relax=args.relax,
                temperature=args.temperature,
                no_need_pdb=args.effective_no_pdb,
                backbone_only=args.backbone_only,
                debug_infer=args.debug_infer,
            )

            record = {'seed': seed, 'sample': sample_idx}

            # Extract confidence metrics
            if isinstance(outputs, dict) and 'conf_metric' in outputs:
                conf_metric = outputs['conf_metric']
                if 'ranking_confidence' in conf_metric:
                    v = conf_metric['ranking_confidence']
                    record['ranking_confidence'] = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v)
                if 'iptm' in conf_metric:
                    v = conf_metric['iptm']
                    record['ipTM'] = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v)
                if 'plddt_binder' in conf_metric:
                    v = conf_metric['plddt_binder']
                    record['plddt_binder'] = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v)
                if 'plddt_design' in conf_metric:
                    v = conf_metric['plddt_design']
                    record['plddt_design'] = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v)
                elif 'plddt_r' in conf_metric and 'mask_design' in outputs:
                    plddt_r = conf_metric['plddt_r']
                    mask_design = outputs['mask_design']
                    if isinstance(plddt_r, torch.Tensor) and isinstance(mask_design, torch.Tensor):
                        design_mask = mask_design.to(torch.bool)
                        if design_mask.any():
                            plddt_vals = plddt_r[0] if plddt_r.dim() > 1 else plddt_r
                            record['plddt_design'] = plddt_vals[design_mask].mean().item()
                        else:
                            record['plddt_design'] = plddt_r.mean().item()
            ranking_records.append(record)

            # Release GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Write ranking CSV for this entry
    csv_path = os.path.join(output_dir, f'{name}_ranking_scores.csv')
    write_ranking_csv(csv_path, ranking_records)
    logging.info('Ranking scores saved to: %s', csv_path)

    return ranking_records, effective_task


def run_json_batch(designer, entries, args):
    """Run batch inference over JSON entries.

    Applies worker sharding by entry index, handles resume by complete entry,
    loops entries in input order, writes global batch_summary.csv.

    Args:
        designer: AbDesigner instance
        entries: list of JSON entry dicts
        args: normalized command-line arguments

    Returns:
        summary_records: list of summary dicts
    """
    # Worker sharding by entry index
    if args.num_workers > 1:
        entries = [e for i, e in enumerate(entries)
                   if i % args.num_workers == args.worker_id]
        logging.info('Worker %d/%d: assigned %d entries',
                     args.worker_id, args.num_workers, len(entries))

    resume = args.resume and not args.no_resume

    summary_records = []
    total = len(entries)
    completed = 0
    skipped = 0
    failed = 0
    progress_start = time.time()

    pbar = create_progress_bar(total)

    for entry_idx, entry in enumerate(entries):
        name = entry['name']
        seeds = entry.get('modelSeeds', [42])

        logging.info('=' * 60)
        logging.info('[%d/%d] Processing: %s (seeds=%s)', entry_idx + 1, total, name, seeds)

        # Resume check by complete entry
        output_dir = os.path.join(args.output, name)
        if resume and is_task_completed(output_dir, name, seeds, args.num_samples):
            logging.info('Already completed, skipping (use --no_resume to force rerun)')
            skipped += 1

            csv_path = os.path.join(output_dir, f'{name}_ranking_scores.csv')
            try:
                existing_records = read_ranking_csv(csv_path)
                chains, inferred_task = build_chains_from_json_entry(
                    entry, max_antigen_size=args.max_antigen_size
                )
                effective_task = infer_task_from_chains(chains, task_override=args.effective_task)
                summary_record = build_summary_record(
                    name, effective_task, seeds, existing_records, 0)
                summary_records.append(summary_record)
            except Exception:
                pass

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(ok=completed, skip=skipped, fail=failed)
            else:
                done = completed + skipped + failed
                log_progress_snapshot(done, total, progress_start, completed, skipped, failed)
            continue

        # Run inference for this entry
        entry_start = time.time()
        try:
            ranking_records, task = run_json_entry(designer, entry, args)
            entry_elapsed = time.time() - entry_start

            summary_record = build_summary_record(
                name, task, seeds, ranking_records, entry_elapsed)
            summary_records.append(summary_record)
            completed += 1

            logging.info('Completed %s: %.1f sec, task=%s', name, entry_elapsed, task)

        except Exception as e:
            logging.error('Failed to process %s: %s', name, e, exc_info=True)
            failed += 1

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(ok=completed, skip=skipped, fail=failed)
        else:
            done = completed + skipped + failed
            log_progress_snapshot(done, total, progress_start, completed, skipped, failed)

    if pbar is not None:
        pbar.close()

    # Write global summary CSV
    summary_csv_path = os.path.join(args.output, 'batch_summary.csv')
    write_batch_summary(summary_csv_path, summary_records)
    logging.info('Global summary saved to: %s', summary_csv_path)

    # Print final statistics
    logging.info('=' * 60)
    logging.info('Batch prediction complete')
    logging.info('  Total: %d', total)
    logging.info('  Completed: %d', completed)
    logging.info('  Skipped (already done): %d', skipped)
    logging.info('  Failed: %d', failed)
    logging.info('  Output directory: %s', args.output)
    logging.info('=' * 60)

    return summary_records


def _run_fasta_batch(designer, batches, args):
    """Run inference for FASTA-mode batches (original IgGM interface).

    Args:
        designer: AbDesigner instance
        batches: list of batch dicts from build_chains_from_fasta
        args: normalized command-line arguments
    """
    import torch

    if not batches:
        logging.warning('No batches to process, exiting')
        return

    chunk_size = args.chunk_size
    temperature = args.temperature
    logging.info('#inference samples: %d', len(batches))

    resume = args.resume and not args.no_resume

    summary_records = []
    total = len(batches)
    completed = 0
    skipped = 0
    failed = 0
    progress_start = time.time()

    pbar = create_progress_bar(total)

    for batch_idx, task_data in enumerate(batches):
        name = task_data["name"]
        chains = task_data["chains"]
        output_path = task_data["output"]
        task_type = task_data.get("task", args.effective_task)
        seeds = task_data.get("seeds", [42])

        logging.info('=' * 60)
        logging.info('[%d/%d] Processing: %s', batch_idx + 1, total, name)

        # Output directory
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)

        # Resume check
        if resume and is_task_completed(output_dir, name, seeds, args.num_samples):
            logging.info('Already completed, skipping (use --no_resume to force rerun)')
            skipped += 1

            csv_path = os.path.join(output_dir, f'{name}_ranking_scores.csv')
            try:
                existing_records = read_ranking_csv(csv_path)
                summary_record = build_summary_record(
                    name, task_type, seeds, existing_records, 0)
                summary_records.append(summary_record)
            except Exception:
                pass

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(ok=completed, skip=skipped, fail=failed)
            else:
                done = completed + skipped + failed
                log_progress_snapshot(done, total, progress_start, completed, skipped, failed)
            continue

        # Run inference
        entry_start = time.time()
        try:
            seed = task_data.get('seed', seeds[0])
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            for sample_idx in range(args.num_samples):
                _, outputs = designer.infer_pdb(
                    chains,
                    filename=output_path,
                    task=task_type,
                    chunk_size=chunk_size,
                    relax=args.relax,
                    temperature=temperature,
                    no_need_pdb=args.effective_no_pdb,
                    backbone_only=args.backbone_only,
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            entry_elapsed = time.time() - entry_start

            summary_record = build_summary_record(
                name, task_type, seeds, [], entry_elapsed)
            summary_records.append(summary_record)
            completed += 1

            logging.info('Completed %s: %.1f sec, task=%s', name, entry_elapsed, task_type)

        except Exception as e:
            logging.error('Failed to process %s: %s', name, e, exc_info=True)
            failed += 1

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(ok=completed, skip=skipped, fail=failed)
        else:
            done = completed + skipped + failed
            log_progress_snapshot(done, total, progress_start, completed, skipped, failed)

    if pbar is not None:
        pbar.close()

    # Write global summary CSV
    summary_csv_path = os.path.join(args.output, 'batch_summary.csv')
    write_batch_summary(summary_csv_path, summary_records)
    logging.info('Global summary saved to: %s', summary_csv_path)

    # Print final statistics
    logging.info('=' * 60)
    logging.info('Batch prediction complete')
    logging.info('  Total: %d', total)
    logging.info('  Completed: %d', completed)
    logging.info('  Skipped (already done): %d', skipped)
    logging.info('  Failed: %d', failed)
    logging.info('  Output directory: %s', args.output)
    logging.info('=' * 60)


def batch_predict(args):
    """Execute batch prediction.

    Unified entry point supporting both JSON and FASTA+PDB input modes.
    """
    from IgGM.utils import setup

    # Lazy init torch.load patch
    _setup_torch()

    # Setup logging etc.
    setup(True)

    if args.json:
        # JSON input mode
        entries = load_json_entries(args.json)
        if not entries:
            logging.warning('No entries in JSON file, exiting')
            return

        designer = _load_designer(args)
        run_json_batch(designer, entries, args)

    elif args.fasta and args.antigen:
        # FASTA + PDB input mode (original IgGM interface)
        batches = build_chains_from_fasta(args)
        if batches is None:
            return

        designer = _load_designer(args)
        _run_fasta_batch(designer, batches, args)

    else:
        logging.error('No input specified. Use --json or --fasta + --antigen')
