# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Base designer providing shared utilities for antibody design."""

import logging
import random
import shutil
from collections import OrderedDict

import torch

from IgGM.model import BaseModel
from IgGM.protein import prot_constants as rc, ProtStruct, ProtConverter, export_fasta, PdbFixer
from IgGM.protein.data_transform import get_asym_ids
from IgGM.protein.parser import PdbParser
from IgGM.protein.prot_constants import RESD_NAMES_1C, N_ATOMS_PER_RESD
from IgGM.protein.utils import init_qta_params
from IgGM.utils import calc_trsl_vec, get_tmp_dpath, Rosetta_relax


class BaseDesigner(BaseModel):
    """Common building blocks shared across all designer subclasses."""

    def __init__(self):
        super().__init__()
        self.prot_struct = ProtStruct()
        self.prot_converter = ProtConverter()
        self.init_from_input = False
        # ANARCI numbering scheme for CDR annotation. Humanization uses
        # 'kabat'; override to 'imgt' or 'chothia' if needed.
        self.numbering_scheme = 'kabat'

    def _build_inputs(self, chains, task='design', pmsk_type=None):
        """Build an input dict for model inference.

        Mask priority:
            1. X positions in the sequence (highest priority)
            2. ``pmsk_type`` if no X positions are present
            3. seq2str always uses an all-zero design mask
        """
        assert len(chains) > 0
        chain_ids = [chain['id'] for chain in chains]
        inputs = {'base': {'chain_ids': chain_ids}}

        for chain in chains:
            chain_id = chain['id']
            sequence = chain['sequence']
            if 'cord' not in chain:
                cord = torch.zeros(len(sequence), N_ATOMS_PER_RESD, 3)
                cmsk = torch.ones(len(sequence), N_ATOMS_PER_RESD)
            else:
                cord = chain['cord']
                cmsk = chain['cmsk']
                trsl_vec = calc_trsl_vec(cord, cmsk_mat=cmsk)
                cord -= trsl_vec.view(1, 1, 3)
                cord *= cmsk.unsqueeze(dim=2)

            # Validate amino-acid alphabet (X markers are allowed as wildcards).
            if 'X' not in sequence:
                assert set(sequence).issubset(set(rc.RESD_NAMES_1C)), \
                    f'{chain_id} contains non-standard amino acids'
            inputs[chain_id] = {
                'base': {'seq': sequence, 'cord': cord, 'cmsk': cmsk},
                'feat': {},
            }

        # Build a complex-level entry (nanobody: H+A; antibody: H+L+A).
        if len(chains) > 1:
            complex_id = ':'.join(chain_ids)
            inputs['base']['complex_id'] = complex_id
            sequences = [chain['sequence'] for chain in chains]
            asym_id = len(chains) - get_asym_ids(sequences)
            sequences = ''.join(sequences)
            cord = torch.cat([
                chain['cord'] if 'cord' in chain
                else torch.zeros(len(chain['sequence']), N_ATOMS_PER_RESD, 3)
                for chain in chains
            ], dim=0)
            cmsk = torch.cat([
                chain['cmsk'] if 'cmsk' in chain
                else torch.ones(len(chain['sequence']), N_ATOMS_PER_RESD)
                for chain in chains
            ], dim=0)
            mask_ab = torch.zeros(len(sequences), dtype=torch.int8)
            if task != 'inverse_design':
                mask_ab[:-len(chains[-1]['sequence'])] = 1

            # Build mask_design according to mask priority rules.
            if 'X' in sequences:
                mask_design = torch.LongTensor([aa == 'X' for aa in sequences])
            elif task == 'seq2str':
                mask_design = torch.zeros(len(sequences), dtype=torch.int8)
            elif pmsk_type is not None:
                mask_design = self._build_pmsk_from_type(chains, sequences, pmsk_type)
            else:
                mask_design = torch.zeros(len(sequences), dtype=torch.int8)

            inputs[complex_id] = {
                'base': {'seq': sequences, 'cord': cord, 'cmsk': cmsk},
                'asym_id': asym_id.unsqueeze(dim=0),
                'mask_ab': mask_ab,
                'mask_design': mask_design,
                'a-cord': chains[-1]['cord'],
                'a-cmsk': chains[-1]['cmsk'],
                'epitope': chains[-1].get('epitope'),
                'contact': chains[-1].get('contact'),
                'feat': {},
            }

        return inputs

    def _build_pmsk_from_type(self, chains, sequences, pmsk_type):
        """Build a design mask from a ``pmsk_type`` string.

        Supported values: ``none``, ``all``, ``cdr``, ``cdr3``.
        """
        ligand_chains = chains[:-1]  # antibody chains
        total_len = len(sequences)

        if pmsk_type == 'none':
            return torch.zeros(total_len, dtype=torch.int8)

        if pmsk_type == 'all':
            mask = torch.zeros(total_len, dtype=torch.int8)
            for chain in ligand_chains:
                offset = self._chain_offset(chains, chain['id'])
                mask[offset:offset + len(chain['sequence'])] = 1
            return mask

        if pmsk_type in ('cdr', 'cdr3'):
            mask = torch.zeros(total_len, dtype=torch.int8)
            cdr_regions = self._get_cdr_regions(ligand_chains, pmsk_type)
            for chain_id, positions in cdr_regions.items():
                offset = self._chain_offset(chains, chain_id)
                for pos in positions:
                    mask[offset + pos] = 1
            return mask

        raise ValueError(
            f'Unsupported pmsk_type: {pmsk_type!r}. Supported: none, all, cdr, cdr3')

    @staticmethod
    def _chain_offset(chains, chain_id):
        """Return the residue offset of ``chain_id`` in the concatenated sequence."""
        offset = 0
        for c in chains:
            if c['id'] == chain_id:
                return offset
            offset += len(c['sequence'])
        raise KeyError(f'chain_id {chain_id!r} not found')

    def _get_cdr_regions(self, ligand_chains, pmsk_type):
        """Return per-chain CDR positions using ANARCI (with heuristic fallback).

        ``pmsk_type='cdr'`` selects CDR1+CDR2+CDR3; ``'cdr3'`` selects CDR3 only.
        Returns a dict ``chain_id -> sorted list of 0-indexed positions``.
        """
        try:
            from anarci import anarci
        except ImportError:
            logging.warning('ANARCI not available, using heuristic CDR detection')
            return self._heuristic_cdr_regions(ligand_chains, pmsk_type)

        cdr_regions = {}
        for chain in ligand_chains:
            chain_id = chain['id']
            sequence = chain['sequence']
            try:
                result = anarci([(sequence, chain_id)], scheme=self.numbering_scheme)
                if not result or not result[0] or result[0][0] is None:
                    logging.warning('ANARCI failed for chain %s, using heuristic', chain_id)
                    cdr_regions[chain_id] = self._heuristic_cdr_for_chain(
                        sequence, chain_id, pmsk_type)
                    continue

                numbering, details = result[0][0]
                positions = set()
                for cdr_name, (start, end) in details['cdr'].items():
                    if pmsk_type == 'cdr3' and cdr_name not in ('CDR3', 'H3', 'L3'):
                        continue
                    # ANARCI numbering may include insertions (27A, 27B, ...);
                    # iterate over the alignment to recover 0-indexed positions.
                    for i, (num, _ins) in enumerate(numbering):
                        if num is not None and start <= num <= end:
                            positions.add(i)
                cdr_regions[chain_id] = sorted(positions)
            except Exception as e:
                logging.warning('ANARCI error for chain %s: %s, using heuristic',
                                chain_id, e)
                cdr_regions[chain_id] = self._heuristic_cdr_for_chain(
                    sequence, chain_id, pmsk_type)

        return cdr_regions

    @staticmethod
    def _heuristic_cdr_regions(ligand_chains, pmsk_type):
        """Fallback CDR detection when ANARCI is unavailable."""
        return {
            chain['id']: BaseDesigner._heuristic_cdr_for_chain(
                chain['sequence'], chain['id'], pmsk_type)
            for chain in ligand_chains
        }

    @staticmethod
    def _heuristic_cdr_for_chain(sequence, chain_id, pmsk_type):
        """Approximate CDR positions for a single chain (Kabat-like)."""
        seq_len = len(sequence)

        if chain_id == 'H':
            cdr1 = range(26, 33)                       # H1: ~26-32
            cdr2 = range(52, 57)                       # H2: ~52-56
            cdr3 = range(95, min(seq_len - 10, 102))   # H3: ~95-101
        else:
            cdr1 = range(24, 35)                       # L1: ~24-34
            cdr2 = range(50, 57)                       # L2: ~50-56
            cdr3 = range(89, min(seq_len - 8, 98))     # L3: ~89-97

        if pmsk_type == 'cdr':
            regions = [cdr1, cdr2, cdr3]
        elif pmsk_type == 'cdr3':
            regions = [cdr3]
        else:
            regions = []

        positions = {pos for region in regions for pos in region
                     if 0 <= pos < seq_len}
        return sorted(positions)

    @classmethod
    def build_inputs_addi(cls, outputs):
        """Build additional inputs for the next sampling iteration."""
        return {
            'step': [0] * outputs['sfea'].shape[0],
            'sfea': outputs['sfea'].detach().clone(),
            'pfea': outputs['pfea'].detach().clone(),
            'logt': outputs['1d'].permute(0, 2, 1).detach().clone(),
            'cord': outputs['3d']['cord'][-1].detach().clone(),
        }

    def init_prot_data(self, inputs, complex_id):
        """Initialize sequence and structure for masked positions."""
        n_resds = len(inputs[complex_id]['base']['seq'])
        mask_ab = inputs[complex_id]['mask_ab']
        mask_design = inputs[complex_id]['mask_design']

        # Randomly initialize amino-acid identities at design positions.
        aa_seqs_init = ''.join(random.choices(RESD_NAMES_1C, k=n_resds))
        aa_seq_ref = inputs[complex_id]['base']['seq']
        aa_seq_flat = ''.join(
            aa_seqs_init[i] if mask_design[i] else aa_seq_ref[i]
            for i in range(n_resds)
        )

        # Randomly initialize per-atom 3D coordinates from QTA parameters.
        quat_tns, trsl_tns, angl_tns = init_qta_params(1, n_resds, mode='random')
        if getattr(self, 'scale_init', False):
            trsl_tns *= self.diffuser.cord_scale  # consistency with ProtDiffuser
        param_dict = {'quat': quat_tns, 'trsl': trsl_tns, 'angl': angl_tns}
        cord_tns = self.calc_cord_from_param([aa_seq_flat], param_dict)
        cmsk_tns = ProtStruct.get_cmsk_vld(
            aa_seq_flat, cord_tns.device).view(1, n_resds, N_ATOMS_PER_RESD)

        # When init_from_input_cord is set, retain original coords on antigen.
        if getattr(self, 'init_from_input', False):
            cord_tns[0] = torch.where(
                mask_ab.view(-1, 1, 1).to(torch.bool), cord_tns[0],
                inputs[complex_id]['base']['cord'])

        ab_mask3 = mask_ab.view(-1, 1, 1).to(torch.bool)
        ab_mask2 = mask_ab.view(-1, 1).to(torch.bool)
        inputs[complex_id]['seq'] = aa_seq_flat
        inputs[complex_id]['cord'] = torch.where(
            ab_mask3, cord_tns[0], inputs[complex_id]['base']['cord'])
        inputs[complex_id]['cmsk'] = torch.where(
            ab_mask2, cmsk_tns.view(-1, N_ATOMS_PER_RESD),
            inputs[complex_id]['base']['cmsk'])
        return inputs

    @classmethod
    def calc_coeffs(cls, alphas_bar, idx_step_curr, idx_step_next):
        """Compute alpha_bar and sigma coefficients for DDPM sampling."""
        alpha_bar_curr = alphas_bar[idx_step_curr]
        alpha_bar_next = alphas_bar[idx_step_next]
        alpha_curr = alpha_bar_curr / alpha_bar_next
        sigma = torch.sqrt(
            (1.0 - alpha_bar_next) / (1.0 - alpha_bar_curr) * (1.0 - alpha_curr))
        return alpha_bar_curr, alpha_bar_next, sigma

    @classmethod
    def sample_seqs_from_distr(cls, distr):
        """Sample amino-acid sequences from a categorical distribution."""
        ridx_mat = distr.sample()  # N x L
        return [
            ''.join(RESD_NAMES_1C[x] for x in ridx_mat[idx_smpl])
            for idx_smpl in range(ridx_mat.shape[0])
        ]

    @classmethod
    def calc_cord_from_param(cls, aa_seqs, param_dict):
        """Build full-atom 3D coordinates from QTA parameters."""
        n_smpls = len(aa_seqs)
        n_resds = len(aa_seqs[0])
        aa_seq_flat = ''.join(aa_seqs)
        param_dict_flat = {k: v.view(-1, *v.shape[2:]) for k, v in param_dict.items()}
        prot_struct = ProtStruct()
        prot_converter = ProtConverter()
        prot_struct.init_from_param(
            aa_seq_flat, param_dict_flat, prot_converter, atom_set='fa')
        return prot_struct.cord_tns.view(n_smpls, n_resds, N_ATOMS_PER_RESD, 3)

    def _get_idxs_step(self):
        """Generate the descending time-step schedule used during sampling.

        Implements the linear-v2 schedule: tau_i = round(alpha * i), with
        tau_0 = 0 and tau_K = T. Returned indices are sorted descending.
        """
        n_steps_full = 200
        n_steps_smpl = self.config.steps

        alpha = n_steps_full / n_steps_smpl
        idxs_step = [int(alpha * x + 0.5) for x in range(n_steps_smpl + 1)]
        idxs_step = [max(1, min(n_steps_full, x)) for x in idxs_step]
        idxs_step[0] = 0
        idxs_step[-1] = n_steps_full
        idxs_step.reverse()
        return idxs_step

    @staticmethod
    def _output_to_fasta(inputs, outputs, filename):
        """Export predicted sequences to a FASTA file."""
        complex_ids = inputs['base']['complex_id'].split(':')
        sequences, ids = [], []
        start = 0
        for chn_id in complex_ids:
            aa_seq = inputs[chn_id]['base']['seq']
            if 'X' in aa_seq:  # sequence recovery: use the predicted residues
                aa_seq = outputs['seq'][start:start + len(aa_seq)]
            sequences.append(aa_seq)
            ids.append(chn_id)
            start += len(aa_seq)
        export_fasta(sequences, ids=ids, output=filename)

    @staticmethod
    def _output_to_pdb(inputs, outputs, filename, relax=False, backbone_only=False):
        """Save predicted ligand structure (with antigen context) to a PDB file."""
        pred_info = 'REMARK 250 Structure predicted by IgGM\n'
        ligand_id = inputs['base']['ligand_id']
        receptor_id = inputs['base']['receptor_id']

        # Embed confidence metrics into PDB REMARK headers when available.
        if isinstance(outputs, dict) and 'conf_metric' in outputs:
            for key, value in outputs['conf_metric'].items():
                if isinstance(value, torch.Tensor):
                    val_str = (f'{value.item():.2f}' if value.numel() == 1
                               else str(value.tolist()))
                else:
                    val_str = str(value)
                pred_info += f'REMARK 250 {key}: {val_str}\n'

        tmp_path = get_tmp_dpath()
        prot_data = OrderedDict()
        pdb_fixer = PdbFixer()
        start = 0
        for chn_id in ligand_id.split(':'):
            seq_len = len(inputs[chn_id]['base']['seq'])
            aa_seq = outputs['seq'][start:start + seq_len]
            chain_cord = outputs['cord'][start:start + seq_len]
            chain_cmsk = outputs['cmsk'][start:start + seq_len]
            pred_info += f'REMARK 250 Predicted Sequence for chain {chn_id}: {aa_seq}\n'

            if backbone_only:
                chain_cmsk = chain_cmsk * _backbone_only_mask(aa_seq, chain_cmsk)

            chain_data = {'seq': aa_seq, 'cord': chain_cord, 'cmsk': chain_cmsk}
            if relax:
                # Pad missing atoms via PdbFixer before Rosetta relaxation.
                chain_save_path = f'{tmp_path}/{chn_id}.pdb'
                chain_add_path = f'{tmp_path}/{chn_id}_add.pdb'
                PdbParser.save_multimer({chn_id: chain_data},
                                        chain_save_path, pred_info=pred_info)
                pdb_fixer.add_atoms_api(chain_save_path, chain_add_path)
                fixed = PdbParser.load(chain_add_path, aa_seq=aa_seq)
                prot_data[chn_id] = {'seq': fixed[0], 'cord': fixed[1], 'cmsk': fixed[2]}
            else:
                prot_data[chn_id] = chain_data
            start += seq_len

        for chn_id in receptor_id.split(':'):
            prot_data[chn_id] = {
                'seq': inputs[chn_id]['base']['seq'],
                'cord': inputs[chn_id]['base']['cord'],
                'cmsk': inputs[chn_id]['base']['cmsk'],
            }

        PdbParser.save_multimer(prot_data, filename, pred_info=pred_info)
        shutil.rmtree(tmp_path)

        if relax:
            try:
                Rosetta_relax(filename)
            except Exception as e:
                logging.error('Rosetta relaxation failed: %s; skipping', e)

        logging.info('PDB file saved: %s', filename)

    def calc_cords_from_param(self, aa_seqs, param_dict):
        """Instance variant of :meth:`calc_cord_from_param` using cached helpers."""
        n_smpls = len(aa_seqs)
        n_resds = len(aa_seqs[0])
        aa_seq_flat = ''.join(aa_seqs)
        param_dict_flat = {k: v.view(-1, *v.shape[2:]) for k, v in param_dict.items()}
        self.prot_struct.init_from_param(
            aa_seq_flat, param_dict_flat, self.prot_converter, atom_set='fa')
        return self.prot_struct.cord_tns.view(n_smpls, n_resds, N_ATOMS_PER_RESD, 3)


def _backbone_only_mask(aa_seq, chain_cmsk):
    """Build a coordinate mask that retains only the N/CA/C/O backbone atoms."""
    bb_atom_names = ('N', 'CA', 'C', 'O')
    bb_cmsk = torch.zeros_like(chain_cmsk)
    for idx_r, resd_name_1c in enumerate(aa_seq):
        atom_names_all = rc.ATOM_NAMES_PER_RESD[rc.RESD_MAP_1TO3[resd_name_1c]]
        for atom_name in bb_atom_names:
            if atom_name in atom_names_all:
                bb_cmsk[idx_r, atom_names_all.index(atom_name)] = 1
    return bb_cmsk
