# -*- coding: utf-8 -*-
"""SDEdit-style sampler for IgGM v1.5 humanization.

Core idea:
- Standard DDPM sampling starts from t=T (pure noise)
- SDEdit sampling starts from t=t_start < T, where t_start is the
  noised version of the template (chimera) sequence/structure
- Larger t_start → more deviation from template (more exploration)
- Smaller t_start → closer to template (more conservative)
"""

import logging

import torch
from torch import nn
from torch.distributions import Categorical

from IgGM.protein import ProtStruct, ProtConverter
from IgGM.protein.prot_constants import RESD_NAMES_1C, N_ATOMS_PER_RESD
from IgGM.utils import replace_with_mask


class SDEditSampler(nn.Module):
    """SDEdit-style sampler: denoise from a noised template rather than pure noise."""

    def __init__(
        self,
        model,
        plm_featurizer,
        diffuser,
        noise_strength=0.3,
        temper_min=0.5,
        temper_max=1.5,
    ):
        super().__init__()
        self.model = model
        self.plm_featurizer = plm_featurizer
        self.diffuser = diffuser

        assert 0.0 <= noise_strength <= 1.0
        self.noise_strength = noise_strength
        self.t_start = max(1, round(noise_strength * diffuser.n_steps))
        self.temper_min = temper_min
        self.temper_max = temper_max

        self.prot_struct = ProtStruct()
        self.prot_converter = ProtConverter()

    def _get_temperature(self, idx_step, total_steps):
        base_T = 2
        min_T = 0.5
        return base_T - (base_T - min_T) * (1 - idx_step / max(total_steps, 1))

    def _build_sdedit_schedule(self, n_steps_smpl):
        """Build step schedule from t_start down to 0."""
        n_steps_full = self.t_start
        n_steps_smpl = min(n_steps_smpl, n_steps_full)

        if n_steps_smpl <= 0:
            return [0]

        alpha = n_steps_full / n_steps_smpl
        idxs_step = [int(alpha * x + 0.5) for x in range(n_steps_smpl + 1)]
        idxs_step = [max(1, min(n_steps_full, x)) for x in idxs_step]
        idxs_step[0] = 0
        idxs_step[-1] = n_steps_full
        idxs_step.reverse()

        return idxs_step

    @torch.no_grad()
    def sample(
        self,
        prot_data_orig,
        pmsk_vec=None,
        pmsk_vec_ligand=None,
        fr_diff_mask=None,
        n_steps=50,
        chunk_size=None,
    ):
        """Run SDEdit sampling from a template.

        Args:
            prot_data_orig: dict with 'seq', 'cord', 'cmsk', 'asym_id', 'a-cord',
                'a-cmsk', 'mask_ab', 'mask_design', 'epitope', 'contact'
            pmsk_vec: per-residue design mask (1=designable), length L
            pmsk_vec_ligand: per-residue ligand mask (1=ligand), length L
            fr_diff_mask: per-residue FR diff mask (1=allow drift), length L
            n_steps: number of sampling steps
            chunk_size: chunk size for model forward

        Returns:
            list of dicts with 'seq', 'cord', 'cmsk', '_sfea', '_pfea'
        """
        device = prot_data_orig['cord'].device
        n_resds = prot_data_orig['cord'].shape[0]
        aa_seq_template = prot_data_orig['seq']

        idxs_step = self._build_sdedit_schedule(n_steps)
        idxs_step_curr = idxs_step[:-1]  # skip tau_0=0
        idxs_step_next = idxs_step[1:]

        if pmsk_vec is None:
            pmsk_vec = torch.zeros(n_resds, dtype=torch.int8, device=device)
        if pmsk_vec_ligand is None:
            pmsk_vec_ligand = torch.ones(n_resds, dtype=torch.int8, device=device)

        logging.info(
            'SDEdit: t_start=%d/%d, n_steps=%d, template_len=%d, designable=%d',
            self.t_start, self.diffuser.n_steps, len(idxs_step_curr),
            n_resds, pmsk_vec.sum().item(),
        )

        # Step 1: Noise template to t_start
        prot_data_pert = self._noise_template(
            prot_data_orig, pmsk_vec, pmsk_vec_ligand, device,
        )

        # Build the working prot_data dict
        full_prot_data = {
            **prot_data_orig,
            'seq': prot_data_pert['seq-p'][0],
            'cord': prot_data_pert['cord-p'][0],
            'cmsk': prot_data_pert['cmsk-p'][0],
            'seq-p': prot_data_pert['seq-p'],
            'cord-p': prot_data_pert['cord-p'],
            'cmsk-p': prot_data_pert['cmsk-p'],
            'seq-o': prot_data_pert['seq-o'],
            'cord-o': prot_data_pert['cord-o'],
            'cmsk-o': prot_data_pert['cmsk-o'],
            'pmsk': prot_data_pert['pmsk'],
            'pmsk-ligand': prot_data_pert['pmsk-ligand'],
        }

        inputs_addi = None
        last_sfea = None
        last_pfea = None

        # Step 2: DDPM reverse from t_start to 0
        for idx_step_curr_val, idx_step_next_val in zip(idxs_step_curr, idxs_step_next):
            if idx_step_curr_val == idx_step_next_val:
                idx_step_curr_val = idx_step_next_val + 1

            is_last = (idx_step_next_val == idxs_step[-1])

            # Build perturbation for current step
            step_pert = self.diffuser.run(
                {
                    'seq': full_prot_data['seq'],
                    'cord': full_prot_data['cord'],
                    'cmsk': full_prot_data['cmsk'],
                    'mask_design': pmsk_vec,
                    'mask_ab': pmsk_vec_ligand,
                    'asym_id': full_prot_data['asym_id'],
                    'a-cord': full_prot_data['a-cord'],
                    'a-cmsk': full_prot_data['a-cmsk'],
                },
                idxs_step=idx_step_curr_val,
            )

            # Featurize
            inputs = self.model.featurize(self.plm_featurizer, step_pert)

            # IC features
            asym_id = full_prot_data['asym_id'][0].view(-1)
            ic_feat = full_prot_data.get('ic_feat')
            if ic_feat is None:
                ic_feat = torch.zeros_like(asym_id)
                epitope = full_prot_data.get('epitope')
                if epitope is not None:
                    ag_len = len(epitope)
                    ic_feat[-ag_len:] = epitope
            inputs['ic_feat'] = ic_feat.unsqueeze(-1).type_as(inputs['sfea-i'])

            # Model forward
            outputs = self.model(inputs, inputs_addi=inputs_addi, chunk_size=chunk_size)

            # Build inputs_addi for next iteration
            inputs_addi = {
                'step': [0] * outputs['sfea'].shape[0],
                'sfea': outputs['sfea'].detach().clone(),
                'pfea': outputs['pfea'].detach().clone(),
                'logt': outputs['1d'].permute(0, 2, 1).detach().clone(),
                'cord': outputs['3d']['cord'][-1].detach().clone(),
            }

            sfea = outputs.get('sfea')
            pfea = outputs.get('pfea')

            # Sample sequences
            temperature = self._get_temperature(idx_step_curr_val, idxs_step[0])
            prob_tns = nn.functional.softmax(
                outputs['1d'].permute(0, 2, 1) / temperature, dim=2,
            )
            # Cast to float32 for Categorical to satisfy simplex constraint
            # (bf16 may have insufficient precision for probability sum≈1)
            prob_tns_fp32 = prob_tns.float()
            distr = Categorical(probs=prob_tns_fp32)
            aa_seqs_pred = self._sample_seqs_from_distr(distr)

            # Apply pmsk_vec: keep template at non-designable positions
            aa_seqs_pred = [
                replace_with_mask(full_prot_data['seq-o'], seq, pmsk_vec)
                for seq in aa_seqs_pred
            ]

            # Apply fr_diff_mask: restrict FR positions to template
            if fr_diff_mask is not None:
                mask_keep = 1 - fr_diff_mask
                aa_seqs_pred = [
                    replace_with_mask(seq, aa_seq_template, mask_keep)
                    for seq in aa_seqs_pred
                ]

            # Build coordinates
            cord_tns_pred = self._calc_cords_from_param(
                aa_seqs_pred, outputs['3d']['param'][-1],
            )
            cord_tns_pred = torch.where(
                pmsk_vec_ligand.view(1, -1, 1, 1).to(torch.bool),
                cord_tns_pred,
                full_prot_data['cord-o'].unsqueeze(0),
            )

            # Update current state
            full_prot_data['seq'] = aa_seqs_pred[0]
            full_prot_data['cord'] = cord_tns_pred[0]
            full_prot_data['cmsk'] = ProtStruct.get_cmsk_vld(
                aa_seqs_pred[0], device,
                full_atom=self.model.pred_schn,
            )
            full_prot_data['seq-p'] = aa_seqs_pred
            full_prot_data['cord-p'] = cord_tns_pred
            full_prot_data['cmsk-p'] = torch.stack([
                ProtStruct.get_cmsk_vld(s, device, full_atom=self.model.pred_schn)
                for s in aa_seqs_pred
            ])

            # Save last-step features for confidence
            if is_last and sfea is not None and pfea is not None:
                last_sfea = sfea.detach()
                last_pfea = pfea.detach()

        result = {
            'seq': full_prot_data['seq'],
            'cord': full_prot_data['cord'],
            'cmsk': full_prot_data['cmsk'],
        }

        if last_sfea is not None:
            result['_sfea'] = last_sfea
        if last_pfea is not None:
            result['_pfea'] = last_pfea

        return [result]

    def _noise_template(self, prot_data_orig, pmsk_vec, pmsk_vec_ligand, device):
        """Add noise to template sequence/structure up to t_start."""
        proto = {
            'seq': prot_data_orig['seq'],
            'cord': prot_data_orig['cord'],
            'cmsk': prot_data_orig['cmsk'],
            'mask_design': pmsk_vec,
            'mask_ab': pmsk_vec_ligand,
            'asym_id': prot_data_orig['asym_id'],
            'a-cord': prot_data_orig['a-cord'],
            'a-cmsk': prot_data_orig['a-cmsk'],
        }
        return self.diffuser.run(proto, idxs_step=self.t_start)

    @staticmethod
    def _sample_seqs_from_distr(distr):
        ridx_mat = distr.sample()
        return [
            ''.join(RESD_NAMES_1C[x] for x in ridx_mat[i])
            for i in range(ridx_mat.shape[0])
        ]

    def _calc_cords_from_param(self, aa_seqs, param_dict):
        n_smpls = len(aa_seqs)
        n_resds = len(aa_seqs[0])
        aa_seq_flat = ''.join(aa_seqs)
        param_dict_flat = {
            k: v.view(-1, *v.shape[2:]) for k, v in param_dict.items()
        }
        self.prot_struct.init_from_param(
            aa_seq_flat, param_dict_flat, self.prot_converter, atom_set='fa',
        )
        return self.prot_struct.cord_tns.view(n_smpls, n_resds, N_ATOMS_PER_RESD, 3)
