#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Generate inter-chain feature (ic_feat) files.

Calculate chain-interaction features (epitope/ppi/contact) for each
antibody-antigen complex, output .pt files for inference use.

Usage examples:
    # Generate epitope ic_feat for a single FASTA file
    python scripts/gen_icf_feat.py \\
        --pid_fpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files/8fxc_H_L_E.fasta \\
        --fas_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files \\
        --pdb_dpath /data/IgGM/tests/SAbDab-23H2-Ab/pdb.files.native \\
        --icf_dpath /data/IgGM/tests/SAbDab-23H2-Ab/icf.files.epitope \\
        --icf_type epitope

    # Generate epitope ic_feat for batch prot_ids.txt
    python scripts/gen_icf_feat.py \\
        --pid_fpath /data/IgGM/tests/SAbDab-23H2-Ab/prot_ids.txt \\
        --fas_dpath /data/IgGM/tests/SAbDab-23H2-Ab/fasta.files \\
        --pdb_dpath /data/IgGM/tests/SAbDab-23H2-Ab/pdb.files.native \\
        --icf_dpath /data/IgGM/tests/SAbDab-23H2-Ab/icf.files.epitope \\
        --icf_type epitope

Output format:
    Each .pt file contains a (L_ligand + L_antigen,) int8 tensor:
    - epitope type: paratope (ligand part) set to 0, only epitope (antigen part) preserved
    - ppi type: both paratope and epitope sides preserved
"""

import argparse
import functools
import logging
import os
import sys
from collections import OrderedDict

sys.path.append('.')


def _setup_torch():
    """Lazy import torch and patch torch.load."""
    import torch
    _original_torch_load = torch.load

    @functools.wraps(_original_torch_load)
    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load
    return torch


# Default distance threshold (Angstrom) for PPI contact detection
DIST_THRES = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate inter-chain feature (ic_feat) files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--pid_fpath', type=str, required=True,
        help='Antibody ID list file path (.txt, one prot_id per line) or single .fasta file path',
    )
    parser.add_argument(
        '--fas_dpath', type=str, required=True,
        help='FASTA file directory',
    )
    parser.add_argument(
        '--pdb_dpath', type=str, required=True,
        help='PDB file directory',
    )
    parser.add_argument(
        '--icf_dpath', type=str, default='icf.files',
        help='Output ic_feat file directory (default: icf.files)',
    )
    parser.add_argument(
        '--icf_type', required=True,
        choices=['epitope', 'ppi'],
        help='ic_feat type: epitope (only antigen side) or ppi (both sides)',
    )
    parser.add_argument(
        '--dist_thres', type=float, default=DIST_THRES,
        help=f'PPI contact distance threshold in Angstrom (default: {DIST_THRES})',
    )
    return parser.parse_args()


def parse_fasta_simple(fasta_path):
    """Parse multi-chain FASTA file, return (sequences, chain_ids)."""
    from IgGM.protein.parser import parse_fasta
    sequences, ids, _ = parse_fasta(fasta_path)
    return sequences, ids


def calc_ppi_sites(prot_data, chn_ids, dist_thres=10.0):
    """Calculate PPI sites based on CA atom distances.

    Args:
        prot_data: dict, each key is chain ID, value contains 'seq', 'cord', 'cmsk'
        chn_ids: [ligand_id, receptor_id]
        dist_thres: distance threshold (Angstrom)

    Returns:
        ppi_data: dict, {chn_id: int8 tensor}, 1 for PPI site, 0 for non-PPI
    """
    import torch
    from IgGM.protein import ProtStruct
    from IgGM.utils import cdist

    assert len(chn_ids) == 2

    chn_data_pri = prot_data[chn_ids[0]]
    chn_data_sec = prot_data[chn_ids[1]]

    cord_mat_pri = ProtStruct.get_atoms(chn_data_pri['seq'], chn_data_pri['cord'], ['CA'])
    cmsk_vec_pri = ProtStruct.get_atoms(chn_data_pri['seq'], chn_data_pri['cmsk'], ['CA'])
    cord_mat_sec = ProtStruct.get_atoms(chn_data_sec['seq'], chn_data_sec['cord'], ['CA'])
    cmsk_vec_sec = ProtStruct.get_atoms(chn_data_sec['seq'], chn_data_sec['cmsk'], ['CA'])

    dist_mat = cdist(cord_mat_pri, cord_mat_sec)
    dist_max = torch.max(dist_mat)
    dist_mat += dist_max * (1 - torch.outer(cmsk_vec_pri, cmsk_vec_sec))

    dist_vec_pri = torch.min(dist_mat, dim=1)[0]  # ligand each residue closest to receptor
    dist_vec_sec = torch.min(dist_mat, dim=0)[0]  # receptor each residue closest to ligand

    ppi_data = {
        chn_ids[0]: torch.lt(dist_vec_pri, dist_thres).to(torch.int8),
        chn_ids[1]: torch.lt(dist_vec_sec, dist_thres).to(torch.int8),
    }
    return ppi_data


def gen_icf_feat(pid_fpath, fas_dpath, pdb_dpath, icf_dpath, icf_type, dist_thres=DIST_THRES):
    """Batch generate inter-chain feature files.

    Args:
        pid_fpath: prot_ids.txt path or single .fasta file path
        fas_dpath: FASTA file directory
        pdb_dpath: PDB file directory
        icf_dpath: output directory
        icf_type: 'epitope' or 'ppi'
        dist_thres: PPI distance threshold
    """
    import torch
    from IgGM.protein.parser import PdbParser

    # Patch torch.load
    _setup_torch()

    os.makedirs(icf_dpath, exist_ok=True)

    # Parse prot_ids
    if pid_fpath.endswith('.txt'):
        with open(pid_fpath, 'r') as f:
            prot_ids = [line.strip() for line in f if line.strip()]
    else:
        # Single fasta file
        prot_ids = [os.path.basename(pid_fpath).replace('.fasta', '')]

    n_total = len(prot_ids)
    n_success = 0
    n_fail = 0

    for idx, prot_id in enumerate(prot_ids):
        fas_fpath = os.path.join(fas_dpath, prot_id + '.fasta')
        pdb_fpath = os.path.join(pdb_dpath, prot_id + '.pdb')
        icf_fpath = os.path.join(icf_dpath, prot_id + '.pt')

        if not os.path.exists(fas_fpath):
            logging.warning('[%d/%d] FASTA file not found, skipping: %s', idx + 1, n_total, fas_fpath)
            n_fail += 1
            continue
        if not os.path.exists(pdb_fpath):
            logging.warning('[%d/%d] PDB file not found, skipping: %s', idx + 1, n_total, pdb_fpath)
            n_fail += 1
            continue

        try:
            sequences, chain_ids = parse_fasta_simple(fas_fpath)

            # Parse each chain's structure
            prot_data = OrderedDict()
            for cid, seq in zip(chain_ids, sequences):
                aa_seq, cord_tns, cmsk_mat, _, error_msg = PdbParser.load(
                    pdb_fpath, chain_id=cid, aa_seq=seq
                )
                if error_msg is not None:
                    raise RuntimeError(f'Failed to parse chain {cid}: {error_msg}')
                prot_data[cid] = {'seq': aa_seq, 'cord': cord_tns, 'cmsk': cmsk_mat}

            # Determine ligand and receptor
            if len(chain_ids) == 3:
                # H + L + A
                ligand_id = f'{chain_ids[0]}-{chain_ids[1]}'
                receptor_id = chain_ids[2]
                prot_data[ligand_id] = {
                    'seq': prot_data[chain_ids[0]]['seq'] + prot_data[chain_ids[1]]['seq'],
                    'cord': torch.cat([prot_data[chain_ids[0]]['cord'],
                                       prot_data[chain_ids[1]]['cord']], dim=0),
                    'cmsk': torch.cat([prot_data[chain_ids[0]]['cmsk'],
                                       prot_data[chain_ids[1]]['cmsk']], dim=0),
                }
            elif len(chain_ids) == 2:
                # H + A (nanobody)
                ligand_id = chain_ids[0]
                receptor_id = chain_ids[1]
            else:
                raise ValueError(f'Unsupported chain count: {len(chain_ids)}, need 2 or 3')

            # Calculate PPI sites
            ppi_data = calc_ppi_sites(prot_data, [ligand_id, receptor_id], dist_thres)

            # Concatenate into full vector: [ligand_ppi, receptor_ppi]
            ppi_vec = torch.cat([ppi_data[ligand_id], ppi_data[receptor_id]], dim=0)

            if icf_type == 'epitope':
                # epitope type: paratope (ligand part) set to 0, only epitope (antigen side) preserved
                ppi_vec[:len(prot_data[ligand_id]['seq'])] = 0

            torch.save(ppi_vec, icf_fpath)

            n_success += 1
            if (idx + 1) % 10 == 0 or (idx + 1) == n_total:
                logging.info('[%d/%d] Completed %s (epitope residues: %d)',
                             idx + 1, n_total, prot_id, ppi_vec.sum().item())

        except Exception as e:
            logging.error('[%d/%d] Failed to process %s: %s', idx + 1, n_total, prot_id, e)
            n_fail += 1

    logging.info('=' * 50)
    logging.info('Generation complete: total %d, success %d, failed %d', n_total, n_success, n_fail)
    logging.info('Output directory: %s', icf_dpath)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    args = parse_args()
    gen_icf_feat(
        args.pid_fpath,
        args.fas_dpath,
        args.pdb_dpath,
        args.icf_dpath,
        args.icf_type,
        args.dist_thres,
    )