#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Generate design FASTA files with CDR regions masked as X.

Reads antibody sequences from multi-chain FASTA files, uses ANARCI to
annotate CDR regions, replaces specified CDR residues with 'X' (design
positions), and outputs design-ready FASTA files.

Supported mask_region options:
  - cdrh1, cdrh2, cdrh3: heavy chain CDR1/CDR2/CDR3
  - cdrl1, cdrl2, cdrl3: light chain CDR1/CDR2/CDR3
  - cdrh: all heavy chain CDRs (cdrh1 + cdrh2 + cdrh3)
  - cdrl: all light chain CDRs (cdrl1 + cdrl2 + cdrl3)
  - cdr: all CDRs (cdrh + cdrl)
  - For nanobodies (only H chain), use cdr1/cdr2/cdr3 instead of cdrh1/cdrh2/cdrh3

Usage examples:
    # Generate design FASTA (mask CDRH3) from cluster file
    python scripts/gen_design_fasta.py \\
        --pid_fpath /data/IgGM/tests/SAbDab-23H2-Ab/prot_clsts.filter.txt \\
        --fas_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files \\
        --design_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files.design \\
        --mask_region cdrh3

    # Mask all CDR regions
    python scripts/gen_design_fasta.py \\
        --pid_fpath /data/IgGM/tests/SAbDab-23H2-Ab/prot_clsts.filter.txt \\
        --fas_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files \\
        --design_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files.design \\
        --mask_region cdr

    # Mask heavy chain CDR1 and CDR3
    python scripts/gen_design_fasta.py \\
        --pid_fpath /data/IgGM/tests/SAbDab-23H2-Ab/prot_clsts.filter.txt \\
        --fas_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files \\
        --design_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files.design \\
        --mask_region cdrh1 cdrh3
"""

import argparse
import logging
import os
import sys
from collections import OrderedDict

sys.path.append('.')

from anarci import anarci

# CDR region boundaries (Chothia numbering scheme)
CDR_BNDS_CHOTHIA = {
    'H': {'CDR1': (26, 32), 'CDR2': (52, 56), 'CDR3': (95, 102)},
    'L': {'CDR1': (24, 34), 'CDR2': (50, 56), 'CDR3': (89, 97)},
}

# mask_region to (chain_type, cdr_name) mapping
MASK_REGION_MAP = {
    'cdrh1': [('H', 'CDR1')],
    'cdrh2': [('H', 'CDR2')],
    'cdrh3': [('H', 'CDR3')],
    'cdrl1': [('L', 'CDR1')],
    'cdrl2': [('L', 'CDR2')],
    'cdrl3': [('L', 'CDR3')],
    'cdrh': [('H', 'CDR1'), ('H', 'CDR2'), ('H', 'CDR3')],
    'cdrl': [('L', 'CDR1'), ('L', 'CDR2'), ('L', 'CDR3')],
    'cdr': [('H', 'CDR1'), ('H', 'CDR2'), ('H', 'CDR3'),
            ('L', 'CDR1'), ('L', 'CDR2'), ('L', 'CDR3')],
    # Nanobody-specific (only H chain)
    'cdr1': [('H', 'CDR1')],
    'cdr2': [('H', 'CDR2')],
    'cdr3': [('H', 'CDR3')],
}

VALID_MASK_REGIONS = list(MASK_REGION_MAP.keys())


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate design FASTA files with CDR regions masked as X',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--pid_fpath', type=str, required=True,
        help='Protein ID list file path (prot_clsts.filter.txt format, one cluster per line, '
             'space-separated) or prot_ids.txt format (one prot_id per line)',
    )
    parser.add_argument(
        '--fas_dpath', type=str, required=True,
        help='Original FASTA file directory (multi-chain format: >H\\nseq\\n>L\\nseq\\n>A\\nseq)',
    )
    parser.add_argument(
        '--design_dpath', type=str, required=True,
        help='Output directory for design FASTA files',
    )
    parser.add_argument(
        '--mask_region', type=str, nargs='+', required=True,
        choices=VALID_MASK_REGIONS,
        help=f'CDR regions to mask (valid options: {", ".join(VALID_MASK_REGIONS)})',
    )
    parser.add_argument(
        '--scheme', type=str, default='chothia',
        choices=['chothia', 'imgt'],
        help='ANARCI numbering scheme (default: chothia)',
    )
    return parser.parse_args()


def parse_fasta_mult(fasta_path):
    """Parse multi-chain FASTA file, return OrderedDict {chain_id: sequence}."""
    from IgGM.protein.parser import parse_fasta
    sequences, ids, _ = parse_fasta(fasta_path)
    return OrderedDict(zip(ids, sequences))


def get_cdr_indices(aa_seq, scheme='chothia'):
    """Use ANARCI to annotate CDR regions in the sequence.

    Args:
        aa_seq: amino acid sequence
        scheme: numbering scheme ('chothia' or 'imgt')

    Returns:
        cdr_indices: dict, {cdr_name: [idx1, idx2, ...]}
        chain_type: 'H' or 'L'
    """
    numbering, details, _ = anarci([('query', aa_seq)], scheme=scheme, output=False)

    if numbering[0] is None or details[0] is None:
        return None, None

    chain_type = 'H' if details[0][0]['chain_type'] == 'H' else 'L'

    if scheme == 'chothia':
        cdr_bnds = CDR_BNDS_CHOTHIA[chain_type]
    elif scheme == 'imgt':
        cdr_bnds = {
            'CDR1': (27, 38), 'CDR2': (56, 65), 'CDR3': (105, 117),
        }
    else:
        raise ValueError(f'Unsupported numbering scheme: {scheme}')

    # Find ANARCI numbering sequence start position in original sequence
    aa_seq_sel = ''.join([x[1] for x in numbering[0][0][0] if x[1] != '-'])
    if aa_seq_sel not in aa_seq:
        logging.warning('ANARCI output sequence mismatch with original: %s', aa_seq[:30])
        return None, None

    n_resds_lp = aa_seq.index(aa_seq_sel)

    # Parse ANARCI output, annotate each residue's CDR region
    cdr_indices = {cdr_name: [] for cdr_name in cdr_bnds}
    idx_in_seq = n_resds_lp
    for (idx_resd, _), resd_name in numbering[0][0][0]:
        if resd_name == '-':
            continue
        for cdr_name, (idx_beg, idx_end) in cdr_bnds.items():
            if idx_beg <= idx_resd <= idx_end:
                cdr_indices[cdr_name].append(idx_in_seq)
                break
        idx_in_seq += 1

    return cdr_indices, chain_type


def mask_sequence(aa_seq, mask_indices):
    """Replace specified positions in sequence with 'X'.

    Args:
        aa_seq: original amino acid sequence
        mask_indices: list of residue indices to mask

    Returns:
        masked_seq: masked sequence
    """
    seq_list = list(aa_seq)
    for idx in mask_indices:
        if 0 <= idx < len(seq_list):
            seq_list[idx] = 'X'
    return ''.join(seq_list)


def get_prot_ids(pid_fpath):
    """Parse protein ID list from file.

    Supports two formats:
    1. prot_clsts.filter.txt: one cluster per line, space-separated prot_ids (takes first)
    2. prot_ids.txt: one prot_id per line

    Args:
        pid_fpath: protein ID file path

    Returns:
        prot_ids: list of prot_id strings
    """
    prot_ids = []
    with open(pid_fpath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            prot_ids.append(parts[0])

    return prot_ids


def gen_design_fasta(pid_fpath, fas_dpath, design_dpath, mask_regions, scheme='chothia'):
    """Batch generate design FASTA files.

    Args:
        pid_fpath: protein ID file path
        fas_dpath: original FASTA file directory
        design_dpath: output directory
        mask_regions: list of regions to mask (e.g. ['cdrh3'])
        scheme: ANARCI numbering scheme
    """
    os.makedirs(design_dpath, exist_ok=True)

    prot_ids = get_prot_ids(pid_fpath)
    logging.info('Protein ID count: %d', len(prot_ids))
    logging.info('Mask regions: %s', ', '.join(mask_regions))

    # Aggregate all (chain_type, cdr_name) pairs to mask
    mask_targets = []
    for region in mask_regions:
        mask_targets.extend(MASK_REGION_MAP[region])
    mask_targets = list(set(mask_targets))
    logging.info('Actual mask targets: %s', mask_targets)

    n_total = len(prot_ids)
    n_success = 0
    n_fail = 0
    n_skip_no_fasta = 0

    for idx, prot_id in enumerate(prot_ids):
        # Find FASTA file (try multiple naming formats)
        fas_fpath = None
        candidate = os.path.join(fas_dpath, f'{prot_id}.fasta')
        if os.path.exists(candidate):
            fas_fpath = candidate
        else:
            parts = prot_id.split('_')
            if len(parts) >= 5:
                prot_id_short = '_'.join(parts[:4])
                candidate = os.path.join(fas_dpath, f'{prot_id_short}.fasta')
                if os.path.exists(candidate):
                    fas_fpath = candidate

        if fas_fpath is None:
            logging.warning('[%d/%d] FASTA file not found, skipping: %s', idx + 1, n_total, prot_id)
            n_skip_no_fasta += 1
            n_fail += 1
            continue

        try:
            aa_seq_dict = parse_fasta_mult(fas_fpath)
            chain_ids = list(aa_seq_dict.keys())

            is_nanobody = 'H' in chain_ids and 'L' not in chain_ids

            masked_seq_dict = OrderedDict()
            mask_info = {}

            for chn_id, aa_seq in aa_seq_dict.items():
                if chn_id in ('H', 'L'):
                    cdr_indices, chain_type = get_cdr_indices(aa_seq, scheme=scheme)

                    if cdr_indices is None:
                        logging.warning('[%d/%d] ANARCI annotation failed, skipping chain %s: %s',
                                        idx + 1, n_total, chn_id, prot_id)
                        masked_seq_dict[chn_id] = aa_seq
                        continue

                    indices_to_mask = []
                    for target_chain, target_cdr in mask_targets:
                        if target_chain == chain_type and target_cdr in cdr_indices:
                            indices_to_mask.extend(cdr_indices[target_cdr])
                        if is_nanobody and target_chain == 'L':
                            continue

                    indices_to_mask = sorted(set(indices_to_mask))

                    if indices_to_mask:
                        masked_seq = mask_sequence(aa_seq, indices_to_mask)
                        mask_info[chn_id] = len(indices_to_mask)
                    else:
                        masked_seq = aa_seq
                        mask_info[chn_id] = 0

                    masked_seq_dict[chn_id] = masked_seq
                else:
                    masked_seq_dict[chn_id] = aa_seq

            # Write design FASTA
            design_fpath = os.path.join(design_dpath, os.path.basename(fas_fpath))
            with open(design_fpath, 'w', encoding='UTF-8') as o_file:
                for chn_id, seq in masked_seq_dict.items():
                    o_file.write(f'>{chn_id}\n{seq}\n')

            n_success += 1
            mask_summary = ', '.join([f'{k}: {v} positions' for k, v in mask_info.items()])
            if (idx + 1) % 50 == 0 or (idx + 1) == n_total:
                logging.info('[%d/%d] %s (%s%s)',
                             idx + 1, n_total, prot_id,
                             'nanobody, ' if is_nanobody else '',
                             mask_summary)

        except Exception as e:
            logging.error('[%d/%d] Failed to process %s: %s', idx + 1, n_total, prot_id, e)
            n_fail += 1

    logging.info('=' * 60)
    logging.info('Generation complete: total %d, success %d, failed %d (FASTA not found %d)',
                 n_total, n_success, n_fail, n_skip_no_fasta)
    logging.info('Output directory: %s', design_dpath)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    args = parse_args()
    gen_design_fasta(
        args.pid_fpath,
        args.fas_dpath,
        args.design_dpath,
        args.mask_region,
        args.scheme,
    )