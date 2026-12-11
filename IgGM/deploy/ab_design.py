# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Antibody-antigen complex designer with diffusion-based sampling."""

import logging
import time

import torch
from torch import nn
from torch.distributions import Categorical

from IgGM.model import DesignModel, PPIModel, ESMModel
from IgGM.protein import ProtStruct
from IgGM.protein.data_transform import get_asym_ids
from IgGM.utils import to_device, IGSO3Buffer, replace_with_mask
from .base_designer import BaseDesigner
from ..model.arch.core.diffuser import Diffuser


class AbDesigner(BaseDesigner):
    """Antibody-antigen complex designer with diffusion-based sampling."""

    def __init__(self, config, ppi_path=None, design_path=None, buffer_path=None,
                 plm_type='ppi', plm_path=None):
        super().__init__()

        # Load PLM featurizer
        if plm_type == 'esm' and plm_path is not None:
            logging.info('Loading ESM-3B PLM ...')
            self.plm_featurizer = ESMModel.restore(plm_path)
        elif ppi_path is not None:
            logging.info('Loading PPI PLM ...')
            self.plm_featurizer = PPIModel.restore(ppi_path)
        else:
            raise ValueError('Either ppi_path (for v1.0) or plm_path (for v1.5) must be provided')

        config.c_s = self.plm_featurizer.c_s
        config.c_p = self.plm_featurizer.c_z
        self.config = config

        # IGSO3 buffer for diffusion
        self.igso3_buffer = None
        if buffer_path is not None:
            self.igso3_buffer = IGSO3Buffer()
            self.igso3_buffer.load(buffer_path)
        else:
            logging.info('IGSO3 buffer disabled; sampling dynamically')
        self.diffuser = Diffuser(igso3_buffer=self.igso3_buffer)
        self.buffer_path = buffer_path

        # Design model
        logging.info('Loading design model ...')
        self.model = DesignModel.restore(design_path, config)
        self.idxs_step = self._get_idxs_step()

        # Side-chain safety check (DesignModel.restore auto-detects from ckpt)
        pred_schn = getattr(config, 'pred_schn', False)
        if pred_schn and not self.model.pred_schn:
            logging.warning('config.pred_schn=True but model lacks side-chain weights')
            self.model.net['af2_smod'].enable_sidechain()

        # ConfidenceHead
        self.conf_head = None
        if getattr(config, 'use_conf_head', False):
            self.conf_head = self._load_conf_head(design_path)
            if self.conf_head is not None:
                if 'conf_head' not in self.model.net:
                    self.model.net['conf_head'] = self.conf_head
                self.model.use_conf_head = True
                logging.info('ConfidenceHead enabled')
            else:
                logging.warning('ConfidenceHead requested but no weights found')

        self.eval()

    def _load_conf_head(self, design_path):
        """Load ConfidenceHead weights from checkpoint.

        v1.5 raises on missing weights; v1.0 returns None gracefully.
        """
        from IgGM.model.module.confidence import ConfidenceHead

        ckpt = torch.load(design_path, map_location='cpu', weights_only=False)
        n_dims_sfea = self.model.n_dims_sfea
        n_dims_pfea = self.model.n_dims_pfea
        is_v15 = getattr(self.config, 'version', 'v1.0') == 'v1.5'

        # Prefer top-level keys in checkpoint
        for top_key in ('conf_head_trgt_state_dict', 'conf_head_state_dict'):
            if top_key in ckpt and isinstance(ckpt[top_key], dict):
                conf_head = ConfidenceHead(
                    n_dims_sfea=n_dims_sfea,
                    n_dims_pfea=n_dims_pfea,
                )
                try:
                    conf_head.load_state_dict(ckpt[top_key], strict=True)
                    conf_head.eval()
                    logging.info('Loaded ConfidenceHead from %s (%d params)',
                                 top_key, sum(p.numel() for p in conf_head.parameters()))
                    return conf_head
                except Exception as e:
                    if is_v15:
                        raise RuntimeError(
                            f'v1.5 ConfidenceHead: failed to load {top_key} from checkpoint '
                            f'{design_path}: {e}'
                        ) from e
                    logging.warning('Failed to load ConfidenceHead from %s: %s', top_key, e)

        # Scan state_dict for conf_head or net.conf_head keys
        raw_state = ckpt.get('state_dict', {}) if isinstance(ckpt, dict) else {}
        if not raw_state and isinstance(ckpt, dict):
            raw_state = ckpt

        conf_head_keys = {}
        for k, v in raw_state.items():
            if k.startswith('net.conf_head.'):
                conf_head_keys[k[len('net.conf_head.'):]] = v
            elif k.startswith('conf_head.'):
                conf_head_keys[k[len('conf_head.'):]] = v

        if conf_head_keys:
            conf_head = ConfidenceHead(
                n_dims_sfea=n_dims_sfea,
                n_dims_pfea=n_dims_pfea,
            )
            try:
                conf_head.load_state_dict(conf_head_keys, strict=True)
                conf_head.eval()
                logging.info('Loaded ConfidenceHead from state_dict (%d params)',
                             sum(p.numel() for p in conf_head.parameters()))
                return conf_head
            except Exception as e:
                if is_v15:
                    raise RuntimeError(
                        f'v1.5 ConfidenceHead: failed to load state_dict keys from checkpoint '
                        f'{design_path}: {e}'
                    ) from e
                logging.warning('Failed to load ConfidenceHead from state_dict: %s', e)

        if is_v15:
            raise RuntimeError(
                f'v1.5 ConfidenceHead: --version v1.5 enables ConfidenceHead by default, '
                f'but no confidence weights (conf_head_state_dict) found in checkpoint: '
                f'{design_path}. Use --disable_conf_head to skip confidence prediction.'
            )

        logging.warning('No ConfidenceHead weights found in checkpoint, '
                       'confidence metrics will not be available')
        return None

    def _build_inputs(self, chains, task='design', pmsk_type=None):
        """Build input dict for model inference."""
        num_chains = len(chains)
        inputs = super()._build_inputs(chains, task, pmsk_type=pmsk_type)
        chain_ids = inputs['base']['chain_ids']

        if num_chains == 2:  # nanobody: H + A
            ligand_id = chain_ids[0]
        else:  # antibody: H + L + A
            ligand_id = ':'.join(chain_ids[:2])
            h_seq = inputs[chain_ids[0]]["base"]["seq"]
            l_seq = inputs[chain_ids[1]]["base"]["seq"]
            inputs[ligand_id] = {
                'base': {'seq': h_seq + l_seq},
                'asym_id': get_asym_ids([h_seq, l_seq]).unsqueeze(dim=0),
                'feat': {},
            }

        inputs["base"]["ligand_id"] = ligand_id
        inputs["base"]["receptor_id"] = chain_ids[-1]

        complex_id = ':'.join([ligand_id, chain_ids[-1]])
        prot_data = self.init_prot_data(inputs, complex_id)
        prot_data["base"]["complex_id"] = complex_id

        if prot_data[complex_id]['epitope'] is None:
            logging.info('No epitope provided; model will determine placement')

        return prot_data

    def forward(self, inputs, chunk_size=None, temperature=1.0):
        """Run iterative diffusion sampling over sequence and structure."""
        start = time.time()
        inputs = to_device(inputs, device=self.device)
        complex_id = inputs["base"]["complex_id"]
        idxs_step = self.idxs_step[:-1]  # skip tau_0 (fixed to 0)
        prot_data_curr = inputs[complex_id]

        inputs_addi = None
        last_sfea = None
        last_pfea = None

        for idx_step in idxs_step:
            aa_seqs_pred, cord_tns_pred, inputs_addi, sfea, pfea = \
                self.__sample_cm_ss2ss(prot_data_curr, idx_step, inputs_addi,
                                       chunk_size=chunk_size, temperature=temperature)

            prot_data_curr['seq'] = aa_seqs_pred
            prot_data_curr['cord'] = cord_tns_pred
            prot_data_curr['cmsk'] = ProtStruct.get_cmsk_vld(
                aa_seqs_pred, self.device, full_atom=self.model.pred_schn)

            if idx_step == idxs_step[-1] and sfea is not None and pfea is not None:
                last_sfea = sfea.detach()
                last_pfea = pfea.detach()

        # Attach features for downstream ConfidenceHead
        if last_sfea is not None:
            prot_data_curr['_sfea'] = last_sfea
        if last_pfea is not None:
            prot_data_curr['_pfea'] = last_pfea

        logging.info('Design sampling completed in %.2fs', time.time() - start)
        return prot_data_curr

    @torch.no_grad()
    def infer(self, chains, task='design', pmsk_type=None, n_samples=1,
              n_steps=None, chunk_size=None, init_from_input_cord=False,
              debug_infer=False, *args, **kwargs):
        """Run a single-sample inference pass.

        ``n_samples`` is accepted for API symmetry; this method always
        returns one sample. Call repeatedly to draw multiple samples.
        """
        assert len(chains) in (2, 3), 'FASTA must contain 2 or 3 chains'

        if debug_infer:
            logging.info('infer: task=%s, pmsk_type=%s, n_steps=%s, chunk_size=%s',
                         task, pmsk_type, n_steps, chunk_size)

        inputs = self._build_inputs(chains, task=task, pmsk_type=pmsk_type)

        # Override step schedule if requested.
        original_idxs_step = None
        if n_steps is not None and n_steps != self.config.steps:
            original_idxs_step = self.idxs_step
            self.config.steps = n_steps
            self.idxs_step = self._get_idxs_step()

        if init_from_input_cord:
            self.init_from_input = True

        outputs = self.forward(inputs, chunk_size=chunk_size, *args, **kwargs)

        if original_idxs_step is not None:
            self.idxs_step = original_idxs_step
            self.config.steps = len(original_idxs_step) - 1
        if init_from_input_cord:
            self.init_from_input = False

        return inputs, outputs

    def _compute_confidence(self, outputs):
        """Compute confidence metrics (pLDDT, ipTM, ranking) from final structure."""
        if self.conf_head is None:
            return None

        sfea = outputs.get('_sfea')
        pfea = outputs.get('_pfea')
        if sfea is None or pfea is None:
            logging.warning('No saved sfea/pfea for ConfidenceHead, skipping')
            return None

        device = sfea.device
        dtype = sfea.dtype

        # CA coordinates: cord shape L x M x 3, CA at index 1
        cord = outputs['cord'].to(device=device, dtype=dtype)
        cord_ca = cord[:, 1, :].unsqueeze(0)  # 1 x L x 3

        # Build binder mask from asym_id
        asym_id = outputs['asym_id'][0].view(-1).to(device)
        if asym_id.max() > 0:
            binder_mask = (asym_id != asym_id.max().item()).to(torch.int8)
        else:
            binder_mask = outputs.get('mask_ab', None)
            if binder_mask is not None:
                binder_mask = binder_mask.to(device)

        conf_logts, pde_logits, conf_metric = self.conf_head(
            sfea_tns=sfea, pfea_tns=pfea, cord_tns=cord_ca,
            asym_id=asym_id, binder_mask=binder_mask,
        )

        # pLDDT over design region
        mask_design = outputs.get('mask_design')
        if mask_design is not None and 'plddt_r' in conf_metric:
            pmsk_f = mask_design.float().to(device)
            if pmsk_f.sum() > 0:
                plddt_r = conf_metric['plddt_r']
                plddt_design = (plddt_r * pmsk_f.unsqueeze(0)).sum(dim=1) / pmsk_f.sum()
                conf_metric['plddt_design'] = plddt_design.detach()

        # Ranking confidence
        if 'iptm' in conf_metric:
            ptm_binder = conf_metric.get('ptm_binder', conf_metric['ptm'])
            if 'plddt_binder' in conf_metric:
                ranking_confidence = (
                    0.8 * conf_metric['iptm']
                    + 0.1 * ptm_binder
                    + 0.1 * conf_metric['plddt_binder']
                )
            else:
                ranking_confidence = 0.8 * conf_metric['iptm'] + 0.2 * ptm_binder
            conf_metric['ranking_confidence'] = ranking_confidence.detach()

        outputs.pop('_sfea', None)
        outputs.pop('_pfea', None)
        return conf_metric

    def infer_pdb(self, chains, filename, relax=False, task='design', pmsk_type=None,
                  n_steps=None, chunk_size=None, init_from_input_cord=False,
                  no_need_pdb=False, backbone_only=False, debug_infer=False,
                  *args, **kwargs):
        """Run inference and write PDB/FASTA/confidence outputs."""
        inputs, outputs = self.infer(
            chains, task, pmsk_type=pmsk_type, n_steps=n_steps,
            chunk_size=chunk_size, init_from_input_cord=init_from_input_cord,
            debug_infer=debug_infer, *args, **kwargs)

        conf_metric = self._compute_confidence(outputs)
        if conf_metric is not None:
            outputs['conf_metric'] = conf_metric

        if task == 'seq2str':
            if not no_need_pdb:
                self._output_to_pdb(inputs, outputs, filename + ".pdb",
                                    relax=relax, backbone_only=backbone_only)
        else:
            self._output_to_fasta(inputs, outputs, filename + ".fasta")
            if not no_need_pdb:
                self._output_to_pdb(inputs, outputs, filename + ".pdb",
                                    relax=relax, backbone_only=backbone_only)

        if conf_metric is not None:
            self._output_conf_metrics(conf_metric, filename)

        return inputs, outputs

    def output_batch_result(self, inputs, outputs, chains, output_path,
                            task='design', no_pdb=False, backbone_only=False):
        """Write PDB/FASTA outputs for a single batch sample."""
        conf_metric = self._compute_confidence(outputs)
        if conf_metric is not None:
            outputs['conf_metric'] = conf_metric

        if task == 'seq2str':
            if not no_pdb:
                self._output_to_pdb(inputs, outputs, output_path + ".pdb",
                                    backbone_only=backbone_only)
        else:
            self._output_to_fasta(inputs, outputs, output_path + ".fasta")
            if not no_pdb:
                self._output_to_pdb(inputs, outputs, output_path + ".pdb",
                                    backbone_only=backbone_only)

        if conf_metric is not None:
            self._output_conf_metrics(conf_metric, output_path)

        return outputs

    @staticmethod
    def _output_conf_metrics(conf_metric, filename):
        """Write confidence metrics to JSON."""
        import json
        metrics = {
            k: (v.item() if isinstance(v, torch.Tensor) and v.numel() == 1
                else v.tolist() if isinstance(v, torch.Tensor) else v)
            for k, v in conf_metric.items()
        }
        with open(filename + '_conf.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        logging.info('Confidence saved: %s_conf.json', filename)

    def __sample_cm_ss2ss(self, prot_data_curr, idx_step, inputs_addi,
                          chunk_size=None, temperature=1.0):
        """Run one consistency-model sampling step over sequence and structure."""
        inputs = self.__build_inputs_cm(prot_data_curr, idx_step)
        outputs = self.model(inputs, inputs_addi=inputs_addi, chunk_size=chunk_size)

        inputs_addi = self.build_inputs_addi(outputs)
        sfea = outputs.get('sfea')
        pfea = outputs.get('pfea')

        # NOTE: temperature is annealed by the schedule below; the value
        # passed in is currently ignored (kept for API compatibility).
        temperature = _annealed_temperature(idx_step)

        # Compute the softmax in fp32: under bf16 / fp16 the 20-way probability
        # row sum can drift far enough from 1.0 to violate Categorical's
        # internal Simplex(tol=1e-6) check ("found invalid values ...
        # constraint Simplex()"). The discrete sampling step is not on the hot
        # path, so the extra fp32 cast has no measurable cost.
        logits_fp32 = outputs['1d'].permute(0, 2, 1).float() / temperature
        prob_tns = nn.functional.softmax(logits_fp32, dim=2)
        distr = Categorical(probs=prob_tns)
        aa_seqs_pred = self.sample_seqs_from_distr(distr)
        pmsk_vec = inputs['pmsk']
        aa_seqs_pred = [
            replace_with_mask(inputs['seq-o'], s, pmsk_vec) for s in aa_seqs_pred
        ]
        cord_tns_pred = self.calc_cords_from_param(
            aa_seqs_pred, outputs['3d']['param'][-1])
        pmsk_vec_ligand = inputs['pmsk-ligand']
        cord_tns_pred = torch.where(
            pmsk_vec_ligand.view(1, -1, 1, 1).to(torch.bool),
            cord_tns_pred, inputs['cord-o'])

        return aa_seqs_pred[0], cord_tns_pred[0], inputs_addi, sfea, pfea

    def __build_inputs_cm(self, prot_data_curr, idx_step):
        """Build featurized inputs for one CM sampling step."""
        prot_data_pert = self.diffuser.run(prot_data_curr, idx_step)
        inputs = self.model.featurize(self.plm_featurizer, prot_data_pert)

        if prot_data_curr['contact'] is None:
            ic_feat = torch.zeros_like(prot_data_curr['asym_id'])
            epitope = prot_data_curr.get('epitope')
            if epitope is not None:
                ic_feat[:, -len(epitope):] = epitope
            inputs['ic_feat'] = ic_feat.unsqueeze(-1).type_as(inputs['sfea-i'])
        else:
            bs, length = prot_data_curr['asym_id'].shape
            ic_feat = torch.zeros(
                bs, length, length, device=prot_data_curr['asym_id'].device)
            ic_feat[:, ...] = prot_data_curr['contact']
            inputs['ic_feat'] = ic_feat.unsqueeze(-1).type_as(inputs['sfea-i'])

        return inputs


def _annealed_temperature(idx_step, n_steps_full=200, base_t=2.0, min_t=0.5):
    """Linearly anneal sequence-sampling temperature from ``base_t`` to ``min_t``."""
    return base_t - (base_t - min_t) * (1 - idx_step / n_steps_full)
