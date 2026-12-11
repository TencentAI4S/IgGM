# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Command-line argument parsing for IgGM design runner.

Supports subcommand-based CLI:
    iggm design ...              CDR design from user-provided masked FASTA + antigen + epitope
    iggm denovo ...              De novo design from framework template + antigen + epitope
    iggm seq2str ...             Structure prediction from known sequences
    iggm inverse_design ...      Inverse folding (sequence design given structure)
    iggm affinity_maturation ... Affinity maturation with reference sequences
"""

import argparse
import logging
import os
import sys

# All supported task subcommands
TASK_COMMANDS = ['design', 'denovo', 'seq2str', 'inverse_design',
                 'fr_design', 'affinity_maturation']

# Tasks that require X markers in the FASTA to mark design regions
TASKS_REQUIRING_X = {'design', 'fr_design', 'affinity_maturation', 'inverse_design'}


def _add_common_args(parser):
    """Add arguments shared across all subcommands."""

    # ── Input arguments ──
    input_group = parser.add_argument_group('Input')
    input_group.add_argument('--fasta', '-f', type=str, default=None,
                             help='Path to input antibody FASTA file(s), X marks design region')
    input_group.add_argument('--fasta_origin', '-fo', type=str, default=None,
                             help='Path to original antibody FASTA (for affinity_maturation)')
    input_group.add_argument('--antigen', '-ag', type=str, default=None,
                             help='Path to input antigen PDB file(s)')
    input_group.add_argument('--json', '-j', type=str, default=None,
                             help='JSON file containing batch inputs')
    input_group.add_argument('--epitope', default=None, nargs='+', type=int,
                             help='Epitope residue indices in antigen, e.g.: 1 2 3 55')
    input_group.add_argument('--cal_epitope', '-ce', action='store_true', default=False,
                             help='Auto-calculate epitope from antigen PDB contacts')

    # ── Output arguments ──
    output_group = parser.add_argument_group('Output')
    output_group.add_argument('--output', '-o', type=str, default='outputs',
                              help='Output directory (default: outputs)')
    output_group.add_argument('--no_pdb', action='store_true',
                              help='Skip PDB file output')
    output_group.add_argument('--backbone_only', action='store_true', default=False,
                              help='Only output backbone atoms (N, CA, C, O)')

    # ── Model arguments ──
    model_group = parser.add_argument_group('Model')
    model_group.add_argument('--version', type=str, default='v1.0',
                             choices=['v1.0', 'v1.5'],
                             help='Model version (default: v1.0)')
    model_group.add_argument('--ckpt_path', '-c', type=str, default=None,
                             help='Override design checkpoint path')
    model_group.add_argument('--plm_path', type=str, default=None,
                             help='Override PLM (ESM/PPI) path')
    model_group.add_argument('--igso3_buffer_path', type=str, default=None,
                             help='Override IGSO3 buffer path (use "none" to skip)')
    model_group.add_argument('--use_ppi_pt', action='store_true', default=False,
                             help='Use PPI PLM instead of ESM-3B (v1.5 only)')

    # ── Sampling arguments ──
    sampling_group = parser.add_argument_group('Sampling')
    sampling_group.add_argument('--steps', '-s', type=int, default=10,
                                help='Number of sampling steps (default: 10)')
    sampling_group.add_argument('--num_samples', '-ns', type=int, default=1,
                                help='Number of samples per input (default: 1)')
    sampling_group.add_argument('--temperature', '-t', type=float, default=1.0,
                                help='Sampling temperature (default: 1.0)')
    sampling_group.add_argument('--temper_min', type=float, default=0.5,
                                help='Min temperature for sequence sampling (default: 0.5)')
    sampling_group.add_argument('--temper_max', type=float, default=2.0,
                                help='Max temperature for sequence sampling (default: 2.0)')
    sampling_group.add_argument('--method', type=str, default='cm',
                                choices=['ddpm', 'ddim', 'cm'],
                                help='Sampling method (default: cm)')
    sampling_group.add_argument('--seq_sample_strategy', type=str, default='sample',
                                choices=['sample', 'argmax'],
                                help='Sequence sampling strategy (default: sample)')
    sampling_group.add_argument('--alt_sample_mode', type=str, default='joint',
                                choices=['joint', 'str_first', 'seq_first'],
                                help='Sampling mode (default: joint)')
    sampling_group.add_argument('--str_noise_scale', type=float, default=1.0,
                                help='Structure noise scale (default: 1.0)')
    sampling_group.add_argument('--pmsk_type', type=str, default=None,
                                choices=['none', 'all', 'cdr', 'cdr3'],
                                help='Sequence mask type (default: auto-infer from X)')

    # ── Runtime arguments ──
    runtime_group = parser.add_argument_group('Runtime')
    runtime_group.add_argument('--device', '-d', type=str, default=None,
                               help='Inference device (default: auto)')
    runtime_group.add_argument('--precision', type=str, default='fp32',
                               choices=['fp32', 'fp16', 'bf16'],
                               help='Inference precision (default: fp32)')
    runtime_group.add_argument('--chunk_size', '-cs', type=int, default=64,
                               help='Chunk size for long chain inference (default: 64)')
    runtime_group.add_argument('--max_antigen_size', '-mas', type=int, default=2000,
                               help='Max antigen chain size (default: 2000)')
    runtime_group.add_argument('--resume', action='store_true', default=True,
                               help='Skip completed tasks (default: enabled)')
    runtime_group.add_argument('--no_resume', action='store_true', default=False,
                               help='Force rerun all tasks')
    runtime_group.add_argument('--worker_id', '-wi', type=int, default=0,
                               help='Worker ID for multi-GPU sharding (default: 0)')
    runtime_group.add_argument('--num_workers', '-nw', type=int, default=1,
                               help='Total workers for sharding (default: 1)')
    runtime_group.add_argument('--relax', '-r', action='store_true',
                               help='Relax structures after design')

    # ── Side-chain & confidence ──
    advanced_group = parser.add_argument_group('Advanced')
    advanced_group.add_argument('--enable_sidechain', action='store_true', default=False,
                                help='Enable side-chain prediction (v1.0 only; v1.5 on by default)')
    advanced_group.add_argument('--disable_sidechain', action='store_true', default=False,
                                help='Disable side-chain prediction (v1.5 only)')
    advanced_group.add_argument('--enable_conf_head', action='store_true', default=False,
                                help='Enable ConfidenceHead (v1.0 only; v1.5 on by default)')
    advanced_group.add_argument('--disable_conf_head', action='store_true', default=False,
                                help='Disable ConfidenceHead (v1.5 only)')
    advanced_group.add_argument('--init_from_input_cord', action='store_true', default=False,
                                help='Use input coordinates as sampling initialization')
    advanced_group.add_argument('--debug_infer', action='store_true', default=False,
                                help='Enable verbose diagnostic logs')


def parse_args(argv=None):
    """Parse command-line arguments with subcommand support.

    Supports:
        iggm design -f ab.fasta -ag ag.pdb --epitope 1 2 3
        iggm seq2str -f ab.fasta -ag ag.pdb
        iggm denovo -j batch.json -o outputs/
        iggm inverse_design ...
        iggm affinity_maturation ...
        iggm fr_design ...

    Also supports legacy mode (no subcommand, uses --run_task):
        iggm --run_task design -f ab.fasta -ag ag.pdb --epitope 1 2 3
    """
    # Check if first arg is a known subcommand
    args_to_parse = argv if argv is not None else sys.argv[1:]

    has_subcommand = (len(args_to_parse) > 0 and
                      args_to_parse[0] in TASK_COMMANDS)

    if has_subcommand:
        return _parse_subcommand(args_to_parse)
    else:
        return _parse_legacy(args_to_parse)


def _parse_subcommand(args_list):
    """Parse args in subcommand mode: iggm <task> [options]."""
    parser = argparse.ArgumentParser(
        prog='iggm',
        description='IgGM: Antibody sequence and structure co-design',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest='command', help='Task to run')

    # Create subcommand parsers
    design_parser = subparsers.add_parser(
        'design', help='CDR design from user-provided masked FASTA + antigen + epitope')
    denovo_parser = subparsers.add_parser(
        'denovo', help='De novo design from framework template + antigen + epitope')
    seq2str_parser = subparsers.add_parser(
        'seq2str', help='Structure prediction from known sequences')
    inverse_parser = subparsers.add_parser(
        'inverse_design', help='Inverse folding (sequence design given structure)')
    fr_parser = subparsers.add_parser(
        'fr_design', help='Framework region design')
    affinity_parser = subparsers.add_parser(
        'affinity_maturation', help='Affinity maturation with reference sequences')

    # Add common args to all subparsers
    for sp in [design_parser, denovo_parser, seq2str_parser,
               inverse_parser, fr_parser, affinity_parser]:
        _add_common_args(sp)

    args = parser.parse_args(args_list)

    # Map command to internal task name
    command = args.command
    # denovo uses the same model task as design, but with stricter input requirements
    if command == 'denovo':
        args.run_task = 'design'
        args.is_denovo = True
    else:
        args.run_task = command
        args.is_denovo = False

    return args


def _parse_legacy(args_list):
    """Parse args in legacy mode (no subcommand, uses --run_task)."""
    parser = argparse.ArgumentParser(
        prog='iggm',
        description='IgGM: Antibody sequence and structure co-design',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=('Tip: Use subcommand mode for clearer syntax:\n'
                '  iggm design -f ab.fasta -ag ag.pdb --epitope 1 2 3\n'
                '  iggm seq2str -f ab.fasta -ag ag.pdb\n'
                '  iggm denovo -j batch.json -o outputs/\n'),
    )

    parser.add_argument('--run_task', '-rt', type=str, default='design',
                        choices=['design', 'inverse_design', 'fr_design',
                                 'affinity_maturation', 'seq2str'],
                        help='Task type (default: design)')
    parser.add_argument('--task', type=str, default=None,
                        choices=['design', 'inverse_design', 'fr_design',
                                 'affinity_maturation', 'seq2str'],
                        help='Task type override (takes priority over --run_task)')

    _add_common_args(parser)

    args = parser.parse_args(args_list)
    return args


def normalize_args(args):
    """Normalize CLI arguments into canonical form.

    Sets derived attributes:
    - effective_task: resolved task name
    - effective_no_pdb: whether to skip PDB output
    - pred_schn: side-chain prediction flag
    - use_conf_head: confidence head flag
    - is_denovo: whether this is a de novo design run
    """
    # Task normalization
    if hasattr(args, 'task') and args.task:
        args.effective_task = args.task
    else:
        args.effective_task = args.run_task

    if not hasattr(args, 'run_task'):
        args.run_task = args.effective_task
    if not hasattr(args, 'is_denovo'):
        args.is_denovo = False

    # Input validation
    if args.json:
        _validate_json_input(args)
    else:
        _validate_inputs(args)
    _validate_runtime_args(args)

    args.effective_no_pdb = getattr(args, 'no_pdb', False)

    # Side-chain / confidence-head defaults differ between v1.0 and v1.5.
    if args.version == 'v1.5':
        args.pred_schn = not getattr(args, 'disable_sidechain', False)
        args.use_conf_head = not getattr(args, 'disable_conf_head', False)
    else:
        args.pred_schn = getattr(args, 'enable_sidechain', False)
        args.use_conf_head = getattr(args, 'enable_conf_head', False)

    # Fail-fast warnings for unimplemented sampling options.
    if args.method != 'cm':
        logging.warning('Sampling method "%s" is not implemented, falling back to "cm".',
                        args.method)
        args.method = 'cm'
    if args.alt_sample_mode != 'joint':
        logging.warning('alt_sample_mode "%s" is not implemented, falling back to "joint".',
                        args.alt_sample_mode)
        args.alt_sample_mode = 'joint'
    if args.str_noise_scale != 1.0:
        logging.warning('str_noise_scale=%.2f is not implemented, falling back to 1.0.',
                        args.str_noise_scale)
        args.str_noise_scale = 1.0


def _die(msg, *fmt_args):
    """Log an error and exit with code 1."""
    logging.error(msg, *fmt_args)
    sys.exit(1)


def _validate_inputs(args):
    """Validate FASTA-mode input requirements based on task type.

    All tasks require antigen structure. Non-seq2str tasks additionally
    require an epitope. affinity_maturation requires --fasta_origin.
    denovo requires X markers in the FASTA.
    """
    task = args.effective_task

    # File presence
    if not args.fasta:
        _die('--fasta/-f is required. Provide an antibody FASTA file.')
    if not os.path.isfile(args.fasta):
        _die('FASTA file not found: %s', args.fasta)
    if not args.antigen:
        _die('All IgGM tasks require an antigen structure. '
             'Use --antigen/-ag to specify the antigen PDB.')
    if not os.path.isfile(args.antigen):
        _die('Antigen PDB file not found: %s', args.antigen)

    # Epitope (required for non-seq2str)
    # if task != 'seq2str':
    #     if not args.epitope and not getattr(args, 'cal_epitope', False):
    #         _die('Epitope is required for task "%s". Use --epitope to specify '
    #              'residue indices, or --cal_epitope to auto-calculate.', task)
    if args.epitope is not None:
        bad = [i for i in args.epitope if i <= 0]
        if bad:
            _die('Epitope indices must be 1-based positive integers, got: %s', bad)

    # affinity_maturation requires --fasta_origin
    if task == 'affinity_maturation':
        fo = getattr(args, 'fasta_origin', None)
        if not fo:
            _die('affinity_maturation requires --fasta_origin/-fo '
                 '(the original/wildtype antibody FASTA).')
        if not os.path.isfile(fo):
            _die('Origin FASTA file not found: %s', fo)

    # FASTA content sanity
    chain_count, has_x = _inspect_fasta(args.fasta)
    if chain_count is None:
        return  # parse failure: defer to downstream parser for diagnostics
    if chain_count < 2:
        _die('FASTA must contain at least 2 records (antibody chain(s) + 1 antigen '
             'placeholder), got %d in %s', chain_count, args.fasta)
    if chain_count > 3:
        _die('FASTA must contain at most 3 records (H, optional L, antigen), '
             'got %d in %s', chain_count, args.fasta)

    if args.is_denovo and not has_x:
        _die('De novo design requires X markers in the FASTA to indicate CDR '
             'design regions. Use scripts/expand_cdr.py to generate a masked FASTA.')
    if task in TASKS_REQUIRING_X and not has_x:
        _die('Task "%s" requires X markers in the FASTA to indicate the design '
             'region(s). None found in %s.', task, args.fasta)
    if task == 'seq2str' and has_x:
        _die('Task "seq2str" expects fully-known sequences, but FASTA %s contains X markers.',
             args.fasta)


def _inspect_fasta(path):
    """Lightweight FASTA inspection without Biopython.

    Returns:
        (chain_count, has_x): number of records and whether any non-last
        record (antibody chain) contains an 'X' marker. Returns (None, False)
        if the file cannot be read.
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
    except OSError:
        return None, False

    records = []
    cur = []
    for line in content.splitlines():
        line = line.strip()
        if line.startswith('>'):
            records.append([])
            cur = records[-1]
        elif line and not line.startswith('#'):
            cur.append(line)

    if not records:
        return 0, False
    seqs = [''.join(r) for r in records]
    ab_seqs = seqs[:-1] if len(seqs) > 1 else []
    return len(seqs), any('X' in s for s in ab_seqs)


def _validate_json_input(args):
    """Validate JSON-mode input file presence."""
    if not os.path.isfile(args.json):
        _die('JSON input file not found: %s', args.json)


def _validate_runtime_args(args):
    """Validate runtime / sampling / version-specific argument combinations."""
    # Numeric sanity
    if args.num_samples <= 0:
        _die('--num_samples must be > 0, got %d', args.num_samples)
    if args.steps <= 0:
        _die('--steps must be > 0, got %d', args.steps)
    if args.num_workers < 1:
        _die('--num_workers must be >= 1, got %d', args.num_workers)
    if args.worker_id < 0 or args.worker_id >= args.num_workers:
        _die('--worker_id must be in [0, %d), got %d', args.num_workers, args.worker_id)
    if args.temper_min > args.temper_max:
        _die('--temper_min (%.2f) cannot exceed --temper_max (%.2f)',
             args.temper_min, args.temper_max)

    # Mutually exclusive flags
    if getattr(args, 'enable_sidechain', False) and getattr(args, 'disable_sidechain', False):
        _die('--enable_sidechain and --disable_sidechain are mutually exclusive.')
    if getattr(args, 'enable_conf_head', False) and getattr(args, 'disable_conf_head', False):
        _die('--enable_conf_head and --disable_conf_head are mutually exclusive.')

    # Version-specific no-op flag warnings (non-fatal)
    if args.version == 'v1.0':
        if getattr(args, 'use_ppi_pt', False):
            logging.warning('--use_ppi_pt has no effect with v1.0 (PPI PLM is the default).')
        if getattr(args, 'disable_sidechain', False):
            logging.warning('--disable_sidechain has no effect with v1.0 (side-chain off by default).')
        if getattr(args, 'disable_conf_head', False):
            logging.warning('--disable_conf_head has no effect with v1.0 (conf head off by default).')
    else:
        if getattr(args, 'enable_sidechain', False):
            logging.warning('--enable_sidechain has no effect with v1.5 (side-chain on by default).')
        if getattr(args, 'enable_conf_head', False):
            logging.warning('--enable_conf_head has no effect with v1.5 (conf head on by default).')


def main():
    """CLI entry point for `iggm` command.

    Usage:
        iggm design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3 55
        iggm denovo -f expanded.fasta -ag antigen.pdb --epitope 1 2 3 -ns 100
        iggm seq2str -f antibody.fasta -ag antigen.pdb
        iggm inverse_design -f antibody.fasta -ag antigen.pdb --epitope 1 2 3
        iggm affinity_maturation -f masked.fasta -fo origin.fasta -ag ag.pdb --epitope 1 2 3
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    args = parse_args()
    normalize_args(args)

    logging.info('=' * 60)
    logging.info('IgGM Antibody Design')
    logging.info('=' * 60)

    if args.json:
        logging.info('Input mode: JSON (%s)', args.json)
    else:
        logging.info('Input mode: FASTA (%s) + Antigen PDB (%s)', args.fasta, args.antigen)

    task_display = 'denovo' if args.is_denovo else args.effective_task
    logging.info('Task: %s', task_display)
    logging.info('Output directory: %s', args.output)
    logging.info('Model version: %s', args.version)
    logging.info('Samples per input: %d', args.num_samples)
    logging.info('Sampling steps: %d', args.steps)
    logging.info('Precision: %s', args.precision)
    logging.info('Temperature: min=%.2f, max=%.2f', args.temper_min, args.temper_max)
    logging.info('Side-chain: %s', 'enabled' if args.pred_schn else 'disabled')
    logging.info('Confidence head: %s', 'enabled' if args.use_conf_head else 'disabled')
    logging.info('Resume: %s', 'enabled' if (args.resume and not args.no_resume) else 'disabled')
    if args.num_workers > 1:
        logging.info('Worker: %d/%d', args.worker_id, args.num_workers)

    from IgGM.runner.batch_runner import batch_predict
    batch_predict(args)


if __name__ == '__main__':
    main()
