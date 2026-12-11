# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Protein I/O, structure utilities, and shared helpers."""

import torch

from .atom_mapper import AtomMapper
from .data_transform import calc_ppi_sites
from .parser import PdbParser, export_fasta, parse_a3m, parse_fasta
from .pdb_fixer import PdbFixer
from .prot_converter import ProtConverter
from .prot_struct import ProtStruct


def cal_ppi(pdb_path, complex_ids, sequences):
    """Compute antigen-side PPI (epitope) sites for a complex PDB file.

    Args:
        pdb_path: path to the complex PDB file.
        complex_ids: chain IDs in order; the last entry is the receptor (antigen),
            preceding entries are ligand chains (antibody H / H+L).
        sequences: per-chain reference sequences (only the receptor sequence is used).

    Returns:
        A 1-D LongTensor over receptor residues with 1 at PPI contacts.
    """
    receptor_id = complex_ids[-1]
    ligand_id = ''.join(complex_ids[:-1])

    aa_seqs = ''
    atom_cords = []
    atom_cmsks = []
    for chn_id in complex_ids[:-1]:
        aa_seq, atom_cord, atom_cmsk, _, _ = PdbParser.load(pdb_path, chain_id=chn_id)
        aa_seqs += aa_seq
        atom_cords.append(atom_cord)
        atom_cmsks.append(atom_cmsk)

    prot_data = {
        ligand_id: {
            'seq': aa_seqs,
            'cord': torch.cat(atom_cords, dim=0),
            'cmsk': torch.cat(atom_cmsks, dim=0),
        },
    }

    aa_seq, atom_cord, atom_cmsk, _, _ = PdbParser.load(
        pdb_path, chain_id=receptor_id, aa_seq=sequences[-1])
    prot_data[receptor_id] = {'seq': aa_seq, 'cord': atom_cord, 'cmsk': atom_cmsk}

    ppi_data = calc_ppi_sites(prot_data, [receptor_id, ligand_id])
    return ppi_data[receptor_id]


def crop_sequence_with_epitope(sequence, coords, masks, epitope, contact=None, max_len=384):
    """Crop an oversize antigen chain to a window centered on the epitope.

    If the chain is already short enough, the inputs are returned unchanged.
    When no epitope residues are flagged (or epitope is None), a centered
    window is taken instead.

    Returns:
        Tuple of (sequence, coords, masks, epitope, contact) cropped to ``max_len``.
    """
    # Defensive: verify coords/masks/epitope lengths match the sequence before
    # slicing. A mismatch would silently produce tensors of different lengths
    # and later trigger an opaque CUDA device-side assert deep in the model.
    seq_len = len(sequence)
    if coords is not None and coords.shape[0] != seq_len:
        raise ValueError(
            f'crop_sequence_with_epitope: coords length {coords.shape[0]} '
            f'!= sequence length {seq_len}; refusing to crop misaligned inputs'
        )
    if masks is not None and masks.shape[0] != seq_len:
        raise ValueError(
            f'crop_sequence_with_epitope: masks length {masks.shape[0]} '
            f'!= sequence length {seq_len}; refusing to crop misaligned inputs'
        )
    if epitope is not None and len(epitope) != seq_len:
        raise ValueError(
            f'crop_sequence_with_epitope: epitope length {len(epitope)} '
            f'!= sequence length {seq_len}; refusing to crop misaligned inputs'
        )

    if seq_len <= max_len:
        return sequence, coords, masks, epitope, contact

    if epitope is not None:
        epitope_indices = torch.where(epitope == 1)[0]
    else:
        epitope_indices = torch.zeros(0, dtype=torch.long)

    if len(epitope_indices) == 0:
        start = (seq_len - max_len) // 2
    else:
        epitope_center = epitope_indices.float().mean().int()
        start = max(0, min(seq_len - max_len, epitope_center - max_len // 2))
    end = start + max_len

    sequence = sequence[start:end]
    coords = coords[start:end]
    masks = masks[start:end]
    if epitope is not None:
        epitope = epitope[start:end]
    if contact is not None:
        contact = contact[start:end, start:end]
    return sequence, coords, masks, epitope, contact
