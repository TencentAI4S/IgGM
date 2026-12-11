# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Atom format mapper between different per-residue atom representations."""

import torch

from .prot_constants import (
    RESD_MAP_1TO3,
    ATOM_NAMES_PER_RESD_N3,
    ATOM_NAMES_PER_RESD_N4,
    ATOM_NAMES_PER_RESD_N14_TF,
    ATOM_NAMES_PER_RESD_N14_AF,
    ATOM_NAMES_PER_RESD_N37,
)


class AtomMapper:
    """Map per-atom tensors between different atom-name formats.

    Supported formats:
        - 'n3':  3 atoms per residue (N / CA / C)
        - 'n4':  4 atoms per residue (N / CA / C / O)
        - 'n14-tf': 14 atoms per residue (IgGM convention)
        - 'n14-af': 14 atoms per residue (AlphaFold / OpenFold)
        - 'n37': 37 atoms per residue

    Warning:
        May have performance issues with CUDA tensors (forces CPU round-trip).
    """

    def __init__(self):
        self.atom_frmt_dict = {
            'n3': ATOM_NAMES_PER_RESD_N3,
            'n4': ATOM_NAMES_PER_RESD_N4,
            'n14-tf': ATOM_NAMES_PER_RESD_N14_TF,
            'n14-af': ATOM_NAMES_PER_RESD_N14_AF,
            'n37': ATOM_NAMES_PER_RESD_N37,
        }

        # Pre-compute atom index mappings between all format pairs
        self.aidx_map_dict = {}
        for frmt_src in self.atom_frmts:
            for frmt_dst in self.atom_frmts:
                if frmt_src == frmt_dst:
                    continue
                self.aidx_map_dict[(frmt_src, frmt_dst)] = \
                    self._build_residue_idx_map(frmt_src, frmt_dst)

    @property
    def atom_frmts(self):
        """All available atom formats."""
        return sorted(self.atom_frmt_dict.keys())

    def run(self, aa_seq, atom_tns_src, frmt_src=None, frmt_dst=None):
        """Convert a per-atom tensor from one format to another.

        Args:
            aa_seq: amino-acid sequence of length L.
            atom_tns_src: source tensor of size L x M_src (x *).
            frmt_src: source atom format name.
            frmt_dst: target atom format name.

        Returns:
            Tensor of size L x M_dst (x *).
        """
        # Force CPU for actual conversion
        if atom_tns_src.device != torch.device('cpu'):
            return self.run(
                aa_seq, atom_tns_src.cpu(), frmt_src, frmt_dst
            ).to(atom_tns_src.device)

        assert frmt_src is not None and frmt_dst is not None
        return self._run(aa_seq, atom_tns_src, frmt_src, frmt_dst)

    def run_batch(self, aa_seqs, atom_tns_src, frmt_src=None, frmt_dst=None):
        """Batch version of :meth:`run`.

        Args:
            aa_seqs: list of amino-acid sequences, each of length L.
            atom_tns_src: batched tensor of size N x L x M_src (x *).
            frmt_src: source atom format name.
            frmt_dst: target atom format name.

        Returns:
            Tensor of size N x L x M_dst (x *).
        """
        atom_tns_dst = self.run(
            ''.join(aa_seqs),
            atom_tns_src.view(-1, *atom_tns_src.shape[2:]),
            frmt_src=frmt_src,
            frmt_dst=frmt_dst,
        )
        return atom_tns_dst.view(*atom_tns_src.shape[:2], *atom_tns_dst.shape[1:])

    def remap(self, aa_seq_src, atom_tns_src, aa_seq_dst):
        """Re-map per-atom tensor when the amino-acid sequence changes.

        Strips side-chain atoms (via n3 round-trip) and rebuilds for the new
        sequence. Assumes 'n14-tf' format.

        Args:
            aa_seq_src: source amino-acid sequence of length L.
            atom_tns_src: source tensor in 'n14-tf' format, size L x 14 (x *).
            aa_seq_dst: target amino-acid sequence of length L.

        Returns:
            Tensor in 'n14-tf' format for the target sequence.
        """
        if atom_tns_src.device != torch.device('cpu'):
            return self.remap(
                aa_seq_src, atom_tns_src.cpu(), aa_seq_dst
            ).to(atom_tns_src.device)

        atom_tns_bb = self.run(aa_seq_src, atom_tns_src, frmt_src='n14-tf', frmt_dst='n3')
        return self.run(aa_seq_dst, atom_tns_bb, frmt_src='n3', frmt_dst='n14-tf')

    def _run(self, aa_seq, atom_tns_src, frmt_src, frmt_dst):
        """Core atom mapping logic."""
        n_resds = len(aa_seq)
        dtype = atom_tns_src.dtype
        device = atom_tns_src.device
        assert frmt_src in self.atom_frmt_dict, f'unrecognized source format: {frmt_src}'
        assert frmt_dst in self.atom_frmt_dict, f'unrecognized target format: {frmt_dst}'
        n_atoms_src = int(frmt_src.split('-')[0][1:])
        n_atoms_dst = int(frmt_dst.split('-')[0][1:])
        assert atom_tns_src.shape[0] == n_resds
        assert atom_tns_src.shape[1] == n_atoms_src

        atom_tns_src_2d = atom_tns_src.view(n_resds * n_atoms_src, -1)
        atom_tns_dst_2d = torch.zeros(
            [n_resds * n_atoms_dst, atom_tns_src_2d.shape[1]], dtype=dtype, device=device)

        # Gather source/destination atom indices
        aidx_map = self.aidx_map_dict[(frmt_src, frmt_dst)]
        idxs_atom_src = []
        idxs_atom_dst = []
        for idx_resd, resd_name_1c in enumerate(aa_seq):
            if resd_name_1c not in RESD_MAP_1TO3:
                continue
            idx_atom_base_src = idx_resd * n_atoms_src
            idx_atom_base_dst = idx_resd * n_atoms_dst
            idxs_atom_src.extend([idx_atom_base_src + x for x in aidx_map[resd_name_1c][0]])
            idxs_atom_dst.extend([idx_atom_base_dst + x for x in aidx_map[resd_name_1c][1]])

        atom_tns_dst_2d[idxs_atom_dst] = atom_tns_src_2d[idxs_atom_src]
        return atom_tns_dst_2d.view(n_resds, n_atoms_dst, *atom_tns_src.shape[2:])

    def _build_residue_idx_map(self, frmt_src, frmt_dst):
        """Build per-residue atom index mapping between two formats."""
        aidx_map = {}
        for resd_name_1c, resd_name_3c in RESD_MAP_1TO3.items():
            atom_names_src = self.atom_frmt_dict[frmt_src][resd_name_3c]
            atom_names_dst = self.atom_frmt_dict[frmt_dst][resd_name_3c]
            idxs_src = []
            idxs_dst = []
            for idx_dst, atom_name in enumerate(atom_names_dst):
                if atom_name in atom_names_src:
                    idxs_src.append(atom_names_src.index(atom_name))
                    idxs_dst.append(idx_dst)
            aidx_map[resd_name_1c] = (idxs_src, idxs_dst)
        return aidx_map
