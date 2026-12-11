# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
import logging

import torch
from torch import nn
import torch.nn.functional as F

from IgGM.model.layer import PPIEmbedding, ContactEmebedding, ChainRelativePositionEmbedding
from IgGM.model.layer.embedding import SinusoidalPositionEmbedding, RelativePositionEmbedding, StructEncoder, \
    RcEmbedNet
from IgGM.model.module.evoformer import EvoformerStackSS
from IgGM.model.module.evoformer import PairformerStack
from IgGM.protein.data_transform import get_entity_ids
from IgGM.protein.prot_constants import RESD_NAMES_1C
from ..base_model import BaseModel
from ..core.module import PairPredictor, StructureModule
from ...build import MODEL_REGISTRY


class IgGMRelPosiEncoder(nn.Module):
    """IgGM-style relative positional encoder used by IgGM v1.5."""

    def __init__(self, n_dims, ridx_max=32):
        super().__init__()
        self.n_dims = n_dims
        self.ridx_max = ridx_max
        self.embed = nn.Embedding(2 * self.ridx_max + 1, n_dims)

    def forward(self, aa_seq):
        device = self.embed.weight.device
        idxs_vec = torch.arange(len(aa_seq), device=device)
        ridx_mat = idxs_vec.unsqueeze(1) - idxs_vec.unsqueeze(0)
        ridx_mat = torch.clamp(
            ridx_mat, min=-self.ridx_max, max=self.ridx_max) + self.ridx_max
        return self.embed(ridx_mat)


class IgGMStructEncoder(nn.Module):
    """IgGM v1.5 structure encoder: 64 distance bins plus Gaussian RBF."""

    def __init__(self, n_dims):
        super().__init__()
        self.n_dims = n_dims
        self.n_bins = 64
        self.dist_min = 2.0
        self.dist_max = 22.0
        self.bin_wid = (self.dist_max - self.dist_min) / self.n_bins
        self.embed = nn.Embedding(self.n_bins, self.n_dims)
        self.n_rbf = 64
        self.register_buffer('rbf_centers', torch.linspace(self.dist_min, self.dist_max, self.n_rbf))
        self.rbf_sigma = (self.dist_max - self.dist_min) / self.n_rbf
        self.proj = nn.Linear(self.n_dims + self.n_rbf, self.n_dims)

    def forward(self, cord_tns, cmsk_tns):
        if cord_tns.dim() == 3:
            cord_tns = cord_tns.unsqueeze(0)
            cmsk_tns = cmsk_tns.unsqueeze(0)
        ca_cord = cord_tns[:, :, 1, :]
        ca_cmsk = cmsk_tns[:, :, 1]
        dist_tns = torch.cdist(ca_cord.float(), ca_cord.float())
        dmsk_tns = ca_cmsk.float().unsqueeze(2) * ca_cmsk.float().unsqueeze(1)
        idxs_tns = torch.clamp(
            ((dist_tns - self.dist_min) / self.bin_wid).long(),
            min=0, max=self.n_bins - 1,
        )
        bin_encd = self.embed(idxs_tns)
        rbf_centers = self.rbf_centers.to(device=dist_tns.device, dtype=dist_tns.dtype)
        rbf_encd = torch.exp(
            -((dist_tns.unsqueeze(-1) - rbf_centers) ** 2) / (2 * self.rbf_sigma ** 2)
        )
        combined = torch.cat([bin_encd, rbf_encd.to(bin_encd.dtype)], dim=-1)
        encd_tns = self.proj(combined)
        return dmsk_tns.unsqueeze(-1).to(encd_tns.dtype) * encd_tns


class IgGMRcEmbedNet(nn.Module):
    """IgGM v1.5 recycling embedding network."""

    def __init__(self, n_dims_mfea=384, n_dims_pfea=256):
        super().__init__()
        from IgGM.protein.prot_constants import N_ATOMS_PER_RESD
        self.n_dims_mfea = n_dims_mfea
        self.n_dims_pfea = n_dims_pfea
        self.n_atoms = N_ATOMS_PER_RESD
        self.n_bins = 64
        self.dist_min = 2.0
        self.dist_max = 22.0
        self.bin_wid = (self.dist_max - self.dist_min) / self.n_bins
        self.n_rbf = 64
        self.register_buffer('rbf_centers', torch.linspace(self.dist_min, self.dist_max, self.n_rbf))
        self.rbf_sigma = (self.dist_max - self.dist_min) / self.n_rbf
        self.norm_m = nn.LayerNorm(self.n_dims_mfea)
        self.norm_p = nn.LayerNorm(self.n_dims_pfea)
        self.embed = nn.Embedding(self.n_bins, self.n_dims_pfea)
        self.dist_proj = nn.Linear(self.n_dims_pfea + self.n_rbf, self.n_dims_pfea)
        nn.init.constant_(self.norm_m.weight, 1e-4)
        nn.init.zeros_(self.norm_m.bias)
        nn.init.constant_(self.norm_p.weight, 1e-4)
        nn.init.zeros_(self.norm_p.bias)
        nn.init.zeros_(self.embed.weight)
        nn.init.zeros_(self.dist_proj.weight)
        nn.init.zeros_(self.dist_proj.bias)

    def forward(self, mfea_tns, pfea_tns, rc_inputs=None):
        n_smpls, _, n_resds, _ = mfea_tns.shape
        dtype = mfea_tns.dtype
        device = mfea_tns.device
        if rc_inputs is None:
            rc_inputs = {
                'sfea': torch.zeros_like(mfea_tns[:, 0]),
                'pfea': torch.zeros_like(pfea_tns),
                'cord': torch.zeros((n_smpls, n_resds, self.n_atoms, 3), device=device),
            }
        ca_cord = rc_inputs['cord'][:, :, 1, :]
        dist_tns = torch.cdist(ca_cord.float(), ca_cord.float()).to(dtype)
        sfea_tns_rc = self.norm_m(rc_inputs['sfea'])
        idxs_tns = torch.clamp(
            ((dist_tns.float() - self.dist_min) / self.bin_wid).long(),
            min=0, max=self.n_bins - 1,
        )
        bin_encd = self.embed(idxs_tns)
        rbf_centers = self.rbf_centers.to(device=device, dtype=dist_tns.dtype)
        rbf_encd = torch.exp(
            -((dist_tns.unsqueeze(-1) - rbf_centers) ** 2) / (2 * self.rbf_sigma ** 2)
        )
        dist_encd = self.dist_proj(torch.cat([bin_encd, rbf_encd.to(bin_encd.dtype)], dim=-1))
        pfea_tns_rc = self.norm_p(rc_inputs['pfea']) + dist_encd
        mfea_tns = torch.cat(
            [(mfea_tns[:, 0] + sfea_tns_rc).unsqueeze(1), mfea_tns[:, 1:]], dim=1)
        return mfea_tns, pfea_tns + pfea_tns_rc


class IgGMPPIEmbedding(nn.Module):
    """IgGM v1.5 PPI feature embedding."""

    def __init__(self, n_dims_sfea):
        super().__init__()
        self.emb_init = nn.Linear(1, n_dims_sfea)
        self.proj_ppi_fea = nn.Linear(n_dims_sfea, n_dims_sfea)
        nn.init.zeros_(self.emb_init.bias)
        nn.init.zeros_(self.proj_ppi_fea.bias)

    def forward(self, ligand_feat, receptor_feat, ppi_data):
        from IgGM.model.layer.embedding.utils import contact_to_ppi
        ppi_feat = ppi_data if ppi_data.dim() == 3 else contact_to_ppi(
            ligand_feat, receptor_feat, ppi_data).to(ppi_data.device).to(ppi_data.dtype)
        return self.proj_ppi_fea(F.silu(self.emb_init(ppi_feat.to(self.emb_init.weight.dtype))))


class IgGMContactEmbedding(nn.Module):
    """IgGM v1.5 contact-map embedding."""

    def __init__(self, n_dims_pfea):
        super().__init__()
        self.emb_init = nn.Linear(1, n_dims_pfea)
        self.proj_contact_fea = nn.Linear(n_dims_pfea, n_dims_pfea)
        nn.init.zeros_(self.emb_init.bias)
        nn.init.zeros_(self.proj_contact_fea.bias)

    def forward(self, ligand_feat, receptor_feat, contact_data, pfea_tns=None):
        from IgGM.model.layer.embedding.utils import gen_contact, ppi_to_contact
        if contact_data.dim() == 3:
            contact_feat = ppi_to_contact(ligand_feat, receptor_feat, contact_data).to(contact_data.device)
            contact_feat = contact_feat.to(contact_data.dtype)
        else:
            contact_feat = gen_contact(ligand_feat, receptor_feat, contact_data)
        return self.proj_contact_fea(
            F.silu(self.emb_init(contact_feat.to(self.emb_init.weight.dtype))))


class SeqStrGate(nn.Module):
    """IgGM v1.5 sequence-structure gate."""

    def __init__(self, n_dims, init_bias=5.0):
        super().__init__()
        self.gate_linear = nn.Linear(2 * n_dims, n_dims)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, init_bias)

    def forward(self, sfea_tns, sfea_tns_seq):
        gate_input = torch.cat([sfea_tns, sfea_tns_seq], dim=-1)
        gate = torch.sigmoid(self.gate_linear(gate_input))
        return sfea_tns * gate + sfea_tns_seq * (1 - gate)


class IgGMPairPredictor(nn.Module):
    """IgGM v1.5 pair geometry predictor with checkpoint-compatible names."""

    class FeedForwardNetwork(nn.Module):
        def __init__(self, n_dims_in, n_dims_out=None):
            super().__init__()
            n_dims_out = n_dims_out if n_dims_out is not None else n_dims_in
            self.linear_in = nn.Linear(n_dims_in, 4 * n_dims_in)
            self.linear_out = nn.Linear(4 * n_dims_in, n_dims_out)

        def forward(self, x):
            return self.linear_out(F.relu(self.linear_in(x)) ** 2)

    def __init__(self, n_dims_pfea=256, n_bins_list=None):
        super().__init__()
        self.n_dims_pfea = n_dims_pfea
        self.n_bins_list = n_bins_list if n_bins_list is not None else [37, 25, 25, 25]
        self.norm = nn.LayerNorm(self.n_dims_pfea)
        self.linear = nn.Linear(self.n_dims_pfea, self.n_dims_pfea)
        self.ffn_cb = self.FeedForwardNetwork(self.n_dims_pfea, self.n_bins_list[0])
        self.ffn_om = self.FeedForwardNetwork(self.n_dims_pfea, self.n_bins_list[1])
        self.ffn_th = self.FeedForwardNetwork(self.n_dims_pfea, self.n_bins_list[2])
        self.ffn_ph = self.FeedForwardNetwork(self.n_dims_pfea, self.n_bins_list[3])

    def forward(self, pfea_tns):
        pfea_tns = self.linear(self.norm(pfea_tns))
        logt_tns_cb = self.ffn_cb(pfea_tns)
        logt_tns_om = self.ffn_om(pfea_tns)
        logt_tns_th = self.ffn_th(pfea_tns)
        logt_tns_ph = self.ffn_ph(pfea_tns)
        logt_tns_cb = (logt_tns_cb + logt_tns_cb.permute(0, 2, 1, 3)) / 2.0
        logt_tns_om = (logt_tns_om + logt_tns_om.permute(0, 2, 1, 3)) / 2.0
        return (
            logt_tns_cb.permute(0, 3, 1, 2),
            logt_tns_om.permute(0, 3, 1, 2),
            logt_tns_th.permute(0, 3, 1, 2),
            logt_tns_ph.permute(0, 3, 1, 2),
        )


def _load_checkpoint(path):
    """Load a checkpoint file with safe defaults."""
    return torch.load(path, map_location='cpu', weights_only=False)


def _checkpoint_has_sidechain(state_dict):
    """Detect whether a state_dict contains side-chain angle weights."""
    for key in state_dict:
        if 'af2_smod' in key and ('angl_net' in key or 'schn' in key or 'sidechain' in key or 'chi' in key):
            return True
    return False


def _checkpoint_has_confidence(ckpt):
    """Detect whether a checkpoint contains confidence head weights."""
    if isinstance(ckpt, dict):
        for top_key in ('conf_head_trgt_state_dict', 'conf_head_state_dict'):
            if top_key in ckpt and isinstance(ckpt[top_key], dict):
                return True
        raw_state = ckpt.get('state_dict', ckpt)
        if isinstance(raw_state, dict):
            for key in raw_state:
                if key.startswith('conf_head.') or key.startswith('net.conf_head.'):
                    return True
    return False


def _extract_design_state_dict(ckpt, model_version='v1.0'):
    """Extract design model state dict from a checkpoint.

    Handles wrapped checkpoints (with 'state_dict' key), plain state dicts,
    and various key prefixes (model_base., denoiser., model.).

    Returns:
        dict: cleaned state dict ready for DesignModel.load_state_dict()
    """
    raw_state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(raw_state, dict):
        raise ValueError(f'Cannot extract state dict from checkpoint of type {type(ckpt)}')

    # Detect the prefix used in this checkpoint
    prefix = ''
    for key in raw_state:
        if key.startswith('model_base.'):
            prefix = 'model_base.'
            break
        elif key.startswith('denoiser.'):
            prefix = 'denoiser.'
            break
        elif key.startswith('model.'):
            prefix = 'model.'
            break

    # Non-design keys to drop
    drop_prefixes = ('plm_model.', 'conf_head.', 'net.conf_head.',
                     'optimizer', 'scheduler', 'callback', 'loss.')

    state = {}
    for key, value in raw_state.items():
        # Drop non-design keys
        if any(key.startswith(p) for p in drop_prefixes):
            continue

        if model_version == 'v1.5':
            if prefix and key.startswith(prefix):
                state[key[len(prefix):]] = value
            elif not prefix:
                state[key] = value
        else:
            # v1.0: handle key name conversions (hyphens to underscores)
            new_key = key
            if prefix and key.startswith(prefix):
                new_key = key[len(prefix):]
            new_key = new_key.replace('fram_net.net.linear-q.', 'fram_net.net.linear_q.')
            new_key = new_key.replace('fram_net.net.linear-t.', 'fram_net.net.linear_t.')
            new_key = new_key.replace('.net.linear-s.', '.net.linear_s.')
            new_key = new_key.replace('.net.linear-i.', '.net.linear_i.')
            new_key = new_key.replace('.net.mlp-1.', '.net.mlp_1.')
            new_key = new_key.replace('.net.mlp-2.', '.net.mlp_2.')
            new_key = new_key.replace('.net.mlp-3.', '.net.mlp_3.')
            state[new_key] = value

    if model_version == 'v1.5' and not state:
        raise ValueError(f'No usable weights found in v1.5 checkpoint: checked prefix="{prefix}"')

    logging.info('Extracted %d design keys from checkpoint (raw=%d, prefix="%s")',
                 len(state), len(raw_state), prefix)
    return state


def _extract_model_kwargs_from_checkpoint(ckpt, config):
    """Extract model constructor kwargs from checkpoint hyper_parameters.

    Falls back to defaults when the checkpoint does not provide a value.
    Always uses config.c_s / config.c_p for input dims from the PLM.
    """
    hp = ckpt.get('hyper_parameters', {}) if isinstance(ckpt, dict) else {}

    def _hp(key, default):
        return hp.get(key, default)

    # Detect model version: config first, then infer from checkpoint structure
    model_version = getattr(config, 'version', None) if config is not None else None
    if model_version is None:
        raw_state = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else {}
        if isinstance(raw_state, dict):
            for key in raw_state:
                if key.startswith('model_base.'):
                    model_version = 'v1.5'
                    break
            else:
                model_version = 'v1.0'
        else:
            model_version = 'v1.0'

    n_steps = 200  # always use 200-step clock

    return dict(
        n_dims_sfea_init=config.c_s,
        n_dims_pfea_init=config.c_p,
        n_steps=n_steps,
        n_dims_sfea=_hp('n_dims_sfea', 192),
        n_dims_pfea=_hp('n_dims_pfea', 128),
        n_dims_penc=_hp('n_dims_penc', 64),
        n_lyrs_2d=_hp('n_lyrs_2d', 16),
        n_lyrs_3d=_hp('n_lyrs_3d', 8),
        pred_oxyg=_hp('pred_oxyg', False),
        pred_schn=_hp('pred_schn', False),
        use_conf_head=False,  # conf head loaded separately by AbDesigner
        use_icf=_hp('use_icf', True),
        feat_type=_hp('feat_type', 'mix-4'),
        model_version=model_version,
    )


@MODEL_REGISTRY.register()
class DesignModel(BaseModel):
    """The antibody design model."""

    def __init__(
            self,
            n_dims_sfea_init=-1,
            n_dims_pfea_init=-1,
            n_steps=200,
            n_dims_sfea=192,
            n_dims_pfea=128,
            n_dims_penc=64,
            n_lyrs_2d=16,
            n_lyrs_3d=8,
            pred_oxyg=True,
            pred_schn=False,
            use_conf_head=False,
            use_icf=True,
            feat_type='mix-4',
            model_version='v1.0',
            use_checkpoint=True,
    ):
        """Constructor function."""

        super().__init__()

        # setup configurations
        self.n_dims_sfea_init = n_dims_sfea_init
        self.n_dims_pfea_init = n_dims_pfea_init
        self.n_steps = n_steps
        self.n_dims_sfea = n_dims_sfea
        self.n_dims_pfea = n_dims_pfea
        self.n_dims_penc = n_dims_penc
        self.n_lyrs_2d = n_lyrs_2d
        self.n_lyrs_3d = n_lyrs_3d
        self.pred_oxyg = pred_oxyg
        self.pred_schn = pred_schn
        self.use_conf_head = use_conf_head
        self.model_version = model_version
        self.v15_style = model_version == 'v1.5'
        self.use_checkpoint = use_checkpoint

        # additional configurations
        self.n_bins = 18
        self.dist_min = 3.375
        self.dist_max = 21.375
        self.bin_wid = (self.dist_max - self.dist_min) / self.n_bins

        # build various positional encoders
        self.ts_encoder = SinusoidalPositionEmbedding(self.n_dims_penc, max_len=n_steps)
        if self.v15_style:
            self.sq_encoder = None
            self.rp_encoder = IgGMRelPosiEncoder(self.n_dims_pfea)
            self.st_encoder = IgGMStructEncoder(self.n_dims_pfea)
        else:
            self.sq_encoder = SinusoidalPositionEmbedding(self.n_dims_penc, max_len=1024)  # max. 1024 residues
            self.rp_encoder = IgGMRelPosiEncoder(self.n_dims_pfea)
            self.st_encoder = StructEncoder(self.n_dims_pfea)

        # chain relative positional encoder
        self.crpe_encoder = ChainRelativePositionEmbedding(self.n_dims_pfea)
        if self.v15_style:
            self.entity_embed = nn.Embedding(2, self.n_dims_pfea)

        self.use_icf = use_icf
        self.feat_type = feat_type
        if self.use_icf:
            if self.v15_style:
                self.icf_embed_sfea = IgGMPPIEmbedding(self.n_dims_sfea)
                self.icf_embed_pfea = IgGMContactEmbedding(self.n_dims_pfea)
            else:
                self.icf_embed_sfea = PPIEmbedding(self.n_dims_sfea)
                # if self.feat_type == 'mix-3' or self.feat_type == 'mix-4':
                self.icf_embed_pfea = ContactEmebedding(self.n_dims_pfea)
        # build the model
        self.net = self.__build_model()

    @classmethod
    def restore(cls, path, config=None):
        """Restore a pre-trained model from checkpoint.

        Supports:
        - v1.0: plain state dict (.pth) with optional key name conversions
        - v1.5: wrapped checkpoint (.ckpt) with model_base.* prefix stripping

        Side-chain detection: if the checkpoint contains side-chain keys,
        pred_schn is set True and the model is built with side-chain modules
        before loading weights.
        """
        ckpt = _load_checkpoint(path)
        model_version = getattr(config, 'version', 'v1.0') if config is not None else 'v1.0'
        pred_schn = getattr(config, 'pred_schn', False) if config is not None else False

        # Extract design state dict
        state = _extract_design_state_dict(ckpt, model_version=model_version)

        # Detect side-chain from checkpoint keys (overrides config if present)
        if _checkpoint_has_sidechain(state):
            pred_schn = True
            logging.info('Side-chain weights detected in checkpoint, enabling pred_schn')

        # Extract model kwargs from checkpoint (falls back to defaults)
        kwargs = _extract_model_kwargs_from_checkpoint(ckpt, config)
        kwargs['pred_schn'] = pred_schn

        model = cls(**kwargs)

        # Load weights
        missing, unexpected = model.load_state_dict(state, strict=False)

        # Report
        if missing:
            # Filter out expected-missing keys for cleaner logging
            expected_missing = {'net.conf_head.', 'conf_head.'}
            unexpected_missing = [k for k in missing
                                  if not any(k.startswith(p) for p in expected_missing)]
            if unexpected_missing:
                logging.warning('DesignModel missing weights (%d): %s',
                               len(unexpected_missing), unexpected_missing[:20])
        if unexpected:
            logging.warning('DesignModel unexpected weights (%d): %s',
                           len(unexpected), unexpected[:20])

        # Validate that meaningful keys loaded
        loaded_count = len(state) - len(unexpected)
        if loaded_count == 0:
            raise RuntimeError(
                f'Zero weights loaded from checkpoint: {path}. '
                f'Extracted {len(state)} keys but all were unexpected.')
        if loaded_count < 10:
            logging.warning('Very few weights loaded (%d), model may be mostly random', loaded_count)

        logging.info('Restored DesignModel (%s) from %s: %d/%d keys loaded',
                     model_version, path, loaded_count, len(state))
        return model

    @property
    def n_params(self):
        """Get the number of model parameters."""

        return sum(x.numel() for x in self.parameters())

    @classmethod
    def featurize(cls, plm_featurizer, prot_data, ag_plm_cache=None):
        """Build input features for protein data.

        Args:
        * plm_featurizer: PLM featurizer (PPIModel or ESMModel)
        * prot_data: dict of protein data (as returned by <ProtDiffuser>)
        * ag_plm_cache: (optional) cached antigen PLM features to avoid redundant computation

        Returns:
        * inputs: dict of input tensors
        """
        from IgGM.model.arch.esm_model import ESMModel

        asym_id = prot_data['asym-id'][0].view(-1)
        aa_len = len(asym_id)
        seqs = prot_data['seq-p']

        # ESMModel: simpler path - concatenate all chains into one joint sequence
        if isinstance(plm_featurizer, ESMModel):
            ordered_chain_ids = []
            for idx in range(aa_len):
                chain_id = asym_id[idx].item()
                if chain_id not in ordered_chain_ids:
                    ordered_chain_ids.append(chain_id)

            chain_masks = {chain_id: (asym_id == chain_id) for chain_id in ordered_chain_ids}

            def _build_chain_seqs(seq):
                return [
                    ''.join(seq[i] for i in range(aa_len) if chain_masks[chain_id][i])
                    for chain_id in ordered_chain_ids
                ]

            all_identical = len(seqs) > 1 and all(seq == seqs[0] for seq in seqs[1:])
            with torch.no_grad():
                if all_identical:
                    plm_out = plm_featurizer.run(_build_chain_seqs(seqs[0]))
                    sfea_mat = plm_out['sfea'].expand(len(seqs), -1, -1).contiguous()
                    pfea_tns = plm_out['pfea'].expand(len(seqs), -1, -1, -1).contiguous()
                else:
                    sfea_mat_list = []
                    pfea_tns_list = []
                    for seq in seqs:
                        plm_out = plm_featurizer.run(_build_chain_seqs(seq))
                        sfea_mat_list.append(plm_out['sfea'])
                        pfea_tns_list.append(plm_out['pfea'])
                    sfea_mat = torch.cat(sfea_mat_list, dim=0)
                    pfea_tns = torch.cat(pfea_tns_list, dim=0)

            inputs = {
                **prot_data,
                'sfea-i': sfea_mat,  # N x L x D_s
                'pfea-i': pfea_tns,  # N x L x L x D_p
            }
            torch.cuda.empty_cache()
            return inputs

        # PPIModel: split antibody/antigen chains for cross-chain featurization

        if asym_id.max() == 1:
            h_seqs = [''.join(seq[i] for i in range(aa_len) if asym_id[i] == 1) for seq in seqs]
            a_seqs = [''.join(seq[i] for i in range(aa_len) if asym_id[i] == 0) for seq in seqs]
            plm_outs = []
            for h_seq, a_seq in zip(h_seqs, a_seqs):
                aa_seq_ab = [h_seq]
                aa_seq_ag = [a_seq]
                with torch.no_grad():
                    plm_out_ab = plm_featurizer(aa_seq_ab)
                    if ag_plm_cache is not None:
                        plm_out_ag = ag_plm_cache
                    else:
                        plm_out_ag = plm_featurizer(aa_seq_ag)
                plm_outs.append((plm_out_ab, plm_out_ag))
            ab_sfea_mat_list = [x[0]['sfea'] for x in plm_outs]
            ab_pfea_tns_list = [x[0]['pfea'] for x in plm_outs]
            ag_sfea_mat_list = [x[1]['sfea'] for x in plm_outs]
            ag_pfea_tns_list = [x[1]['pfea'] for x in plm_outs]
            ab_sfea_mat, ab_pfea_tns = torch.cat(ab_sfea_mat_list, dim=0), torch.cat(ab_pfea_tns_list, dim=0)
            ag_sfea_mat, ag_pfea_tns = torch.cat(ag_sfea_mat_list, dim=0), torch.cat(ag_pfea_tns_list, dim=0)
            sfea_mat = torch.cat([ab_sfea_mat, ag_sfea_mat], dim=1)  # N x L x D_s
            pfea_tns = torch.zeros(ag_pfea_tns.shape[0], aa_len, aa_len, ag_pfea_tns.shape[-1]).type_as(ag_pfea_tns)
            pfea_tns[:, :ab_pfea_tns.shape[1], :ab_pfea_tns.shape[1], :] = ab_pfea_tns
            pfea_tns[:, -ag_pfea_tns.shape[1]:, -ag_pfea_tns.shape[1]:, :] = ag_pfea_tns
            del ab_sfea_mat_list, ab_pfea_tns_list, ag_sfea_mat_list, ag_pfea_tns_list
            inputs = {
                **prot_data,
                'sfea-i': sfea_mat,  # N x L x D_s
                'pfea-i': pfea_tns,  # N x L x L x D_p
            }
        elif asym_id.max() == 2:
            h_seqs = [''.join(seq[i] for i in range(aa_len) if asym_id[i] == 2) for seq in seqs]
            l_seqs = [''.join(seq[i] for i in range(aa_len) if asym_id[i] == 1) for seq in seqs]
            a_seqs = [''.join(seq[i] for i in range(aa_len) if asym_id[i] == 0) for seq in seqs]
            plm_outs = []
            for h_seq, l_seq, a_seq in zip(h_seqs, l_seqs, a_seqs):
                aa_seq_ab = [h_seq, l_seq]
                aa_seq_ag = [a_seq]
                with torch.no_grad():
                    plm_out_ab = plm_featurizer(aa_seq_ab)
                    if ag_plm_cache is not None:
                        plm_out_ag = ag_plm_cache
                    else:
                        plm_out_ag = plm_featurizer(aa_seq_ag)
                plm_outs.append((plm_out_ab, plm_out_ag))
            ab_sfea_mat_list = [x[0]['sfea'] for x in plm_outs]
            ab_pfea_tns_list = [x[0]['pfea'] for x in plm_outs]
            ag_sfea_mat_list = [x[1]['sfea'] for x in plm_outs]
            ag_pfea_tns_list = [x[1]['pfea'] for x in plm_outs]
            ab_sfea_mat, ab_pfea_tns = torch.cat(ab_sfea_mat_list, dim=0), torch.cat(ab_pfea_tns_list, dim=0)
            ag_sfea_mat, ag_pfea_tns = torch.cat(ag_sfea_mat_list, dim=0), torch.cat(ag_pfea_tns_list, dim=0)

            sfea_mat = torch.cat([ab_sfea_mat, ag_sfea_mat], dim=1)  # N x L x D_s
            pfea_tns = torch.zeros(ag_pfea_tns.shape[0], aa_len, aa_len, ag_pfea_tns.shape[-1]).type_as(ag_pfea_tns)
            pfea_tns[:, :ab_pfea_tns.shape[1], :ab_pfea_tns.shape[1], :] = ab_pfea_tns
            pfea_tns[:, -ag_pfea_tns.shape[1]:, -ag_pfea_tns.shape[1]:, :] = ag_pfea_tns
            del ab_sfea_mat_list, ab_pfea_tns_list, ag_sfea_mat_list, ag_pfea_tns_list
            inputs = {
                **prot_data,
                'sfea-i': sfea_mat,  # L x D_s
                'pfea-i': pfea_tns,  # L x L x D_p
            }
        else:
            raise ValueError('Invalid asym-id')
        torch.cuda.empty_cache()
        return inputs

    def forward(self, inputs, inputs_addi=None, chunk_size=None):
        r"""Perform the forward pass.

        Args:
        * inputs: dict of perturbed protein data ($x_{t}$)
        * inputs_addi: (optional) dict of additional protein data ($x_{t + 1}$ / $xhat_{0}$)

        Returns:
        * outputs: dict of output tensors

        Notes:
        * The input dict of perturbed protein data should contain following entries:
          > step: list of time-step indices
          > pmsk: per-residue perturbed-or-not masks of size L
          > seq-p: list of perturbed amino-acid sequences, each of length L
          > cord-p: batched perturbed per-atom 3D coordinates of size N x L x M x 3
          > cmsk-p: batched perturbed per-atom 3D coordinates' validness masks of size N x L x M
          > sfea-i: initial single features of size N x L x D_si
          > pfea-i: initial pair features of size N x L x L x D_pi
        * Additional protein data can be either $x_{t + 1}$ (in this case, $x_{t}$ should be an
            interpolation between original protein data $x_{0}$ and $x_{t + 1}$) or previous
            estimation of original protein data, denoted as $\hat{x}_{0}$.
        * If the input dict of additional protein data corresponds to $x_{t + 1}$, then it should
            follow the same layout as $x_{t}$. Otherwise, it should contain following entries:
          > step: list of time-step indices (all-zeros)
          > sfea-i: initial single features of size N x L x D_si (for $x_{t + 1}$)
          > pfea-i: initial pair features of size N x L x L x D_pi (for $x_{t + 1}$)
          > sfea-u: updated single features of size N x L x D_s (for $\hat{x}_{0}$)
          > pfea-u: updated pair features of size N x L x L x D_p (for $\hat{x}_{0}$)
          > logt: residue type classification logits of size N x C x L (for $\hat{x}_{0}$)
          > cord: per-atom 3D coordinates of size N x L x M x 3 (for $\hat{x}_{0}$)
        """

        if inputs_addi is None:  # no additional inputs
            self.net['evoformer'].requires_grad_(self.training)
            outputs = self.__forward_impl(inputs, chunk_size=chunk_size)
        else:
            # build self-conditioning inputs
            if all(x == 0 for x in inputs_addi['step']):  # $\hat{x}_{0}$
                inputs_sc = {k: v.detach() for k, v in inputs_addi.items() if k != 'step'}
            elif all(x + 1 == y for x, y in zip(inputs['step'], inputs_addi['step'])):  # $x_{t + 1}$
                with torch.no_grad():

                    self.net['evoformer'].requires_grad_(False)  # no gradient computation
                    outputs = self.__forward_impl(inputs_addi)
                inputs_sc = {
                    'sfea': outputs['sfea'].detach(),
                    'pfea': outputs['pfea'].detach(),
                    'logt': outputs['1d'].permute(0, 2, 1).detach(),  # N x L x C
                    'cord': outputs['3d']['cord'][-1].detach(),
                }
            else:
                raise ValueError(f'mismatched time-steps: {inputs["step"]} / {inputs_addi["step"]}')

            # perform the forward pass w/ self-conditioning inputs
            self.net['evoformer'].requires_grad_(self.training)
            outputs = self.__forward_impl(inputs, inputs_sc=inputs_sc, chunk_size=chunk_size)

        return outputs

    def __forward_impl(self, inputs, inputs_sc=None, chunk_size=None):
        """Perform the forward pass - core implementation."""
        if self.v15_style:
            return self.__forward_impl_v15(inputs, inputs_sc=inputs_sc, chunk_size=chunk_size)

        # build per-residue motif-or-not masks
        rmsk_vec_motf = None
        if torch.min(inputs['pmsk-ligand']) == 0:  # some residues are not perturbed
            rmsk_vec_motf = 1 - inputs['pmsk-ligand']

        # calculate various encodings
        penc_tns_ts = self.__calc_penc_tns_ts(inputs)  # positional encodings for time-steps
        penc_tns_sq = self.__calc_penc_tns_sq(inputs)  # positional encodings for sequences
        pfea_tns_rp = self.__calc_pfea_tns_rp(inputs)  # relative positional encodings
        pfea_tns_st = self.__calc_pfea_tns_st(inputs)  # structure encodings

        # initial mapping for single & pair features
        penc_tns = self.net['linear-ts'](penc_tns_ts) + self.net['linear-sq'](penc_tns_sq)
        sfea_tns_init = torch.cat([inputs['sfea-i'], penc_tns], dim=2)
        sfea_tns = self.net['linear-si'](sfea_tns_init)
        pfea_tns = self.net['linear-pi'](inputs['pfea-i'])
        pfea_tns += pfea_tns_rp + pfea_tns_st  # cooperate additional encodings

        # add ppi features
        asym_id = inputs['asym-id'][0].view(-1)
        # featurize
        if asym_id.max() == 1:
            h_len = (asym_id == 1).sum()
            a_len = (asym_id == 0).sum()
            ab_len = h_len
            chn_infos = [('H', h_len), ('L', a_len)]
        elif asym_id.max() == 2:
            h_len = (asym_id == 2).sum()
            l_len = (asym_id == 1).sum()
            ab_len = h_len + l_len
            a_len = (asym_id == 0).sum()
            chn_infos = [('H', h_len), ('L', l_len), ('A', a_len)]
        else:
            raise ValueError('Invalid asym-id')

        # Defensive: ensure the antigen length inferred from asym_id matches
        # the actual a-cord length. A mismatch (e.g. a-cord not cropped in
        # sync with the sequence) would make `pfea_tns[:, -a_len:, -a_len:, :]`
        # overflow and trigger an opaque CUDA device-side assert.
        a_cord_len = inputs['a-cord'].shape[-3]
        if a_cord_len != a_len:
            raise ValueError(
                f'Antigen length mismatch: asym_id inferred a_len={a_len} '
                f'but a-cord len={a_cord_len}. The antigen coordinates were '
                f'not cropped in sync with the sequence. Check '
                f'max_antigen_size and the crop path.'
            )

        pfea_tns += self.crpe_encoder(chn_infos, asym_id)

        ic_feat = inputs['ic_feat'] if inputs['ic_feat'] is not None else None

        ligand_feat = {
            'seq': inputs['seq-p'][0][:ab_len],
            'cord': inputs['cord-p'][0][:ab_len, ...],
        }
        receptor_feat = {
            'seq': inputs['seq-p'][0][-a_len:],
            'cord': inputs['cord-p'][0][-a_len:, ...],
        }
        if self.use_icf and ic_feat is not None:
            # update single and pair features with inter-chain feature
            sfea_tns += self.icf_embed_sfea(ligand_feat, receptor_feat, ic_feat)
            # if self.feat_type == 'mix-3' or self.feat_type == 'mix-4':
            pfea_tns += self.icf_embed_pfea(ligand_feat, receptor_feat, ic_feat)

        pfea_tns[:, -a_len:, -a_len:, :] += self.net['struct_encoder'](inputs['a-cord'], inputs['a-cmsk'])
        # update single & pair features w/ self-conditioning inputs
        if inputs_sc is not None:
            rc_inputs = {
                'sfea': inputs_sc['sfea'] + self.net['linear-lt-sd'](inputs_sc['logt']),
                'pfea': inputs_sc['pfea'],
                'cord': inputs_sc['cord'],
            }
            mfea_tns, pfea_tns = self.net['rc_embed-sd'](
                sfea_tns.unsqueeze(dim=1), pfea_tns, rc_inputs=rc_inputs)
            sfea_tns = mfea_tns[:, 0]

        # Evoformer
        sfea_tns, pfea_tns = self.net['evoformer'](sfea_tns, pfea_tns, chunk_size=chunk_size)

        # AF2SMod
        sfea_tns_st, cord_list, param_list, _, _ = self.net['af2_smod'](
            inputs['seq-p'], sfea_tns, pfea_tns, penc_tns,
            cord_tns_init=inputs['cord-p'],
            cmsk_tns_init=inputs['cmsk-p'],
            rmsk_vec_motf=rmsk_vec_motf,
        )

        # ConfidenceHead (optional)
        conf_logts, pde_logits, conf_metric = None, None, None
        if self.use_conf_head and 'conf_head' in self.net:
            cord_tns = cord_list[-1][:, :, 0]  # CA atoms: N x L x 3
            asym_id_conf = inputs['asym-id'][0].view(-1)
            binder_mask = inputs['pmsk-ligand'].to(torch.bool) if 'pmsk-ligand' in inputs else None
            conf_logts, pde_logits, conf_metric = self.net['conf_head'](
                sfea_tns, pfea_tns, cord_tns,
                asym_id=asym_id_conf,
                binder_mask=binder_mask,
            )

        # predict denoised amino-acid sequences
        sfea_tns_st = self.net['norm_aa'](sfea_tns_st)
        logt_tns_aa = self.net['aa_pred'](sfea_tns_st)
        logt_tns_aa = logt_tns_aa.permute(0, 2, 1)  # move classification logits to the 2nd dim.

        # predict inter-residue geometries
        logt_tns_cb, logt_tns_om, logt_tns_th, logt_tns_ph = self.net['da_pred'](pfea_tns)

        masked = inputs['pmsk'].to(torch.bool)
        cord_masked = inputs['pmsk-ligand'].to(torch.bool)

        # pack output tensors into a dict
        outputs = {
            'sfea': sfea_tns,
            'mask': inputs['pmsk'],
            'pfea': pfea_tns,
            '1d': logt_tns_aa,
            '2d': {'cb': logt_tns_cb, 'om': logt_tns_om, 'th': logt_tns_th, 'ph': logt_tns_ph},
            '3d': {'cord': cord_list, 'param': param_list},
        }
        if conf_logts is not None:
            outputs['conf_logts'] = conf_logts
            outputs['pde_logits'] = pde_logits
            outputs['conf_metric'] = conf_metric
        return outputs

    def __forward_impl_v15(self, inputs, inputs_sc=None, chunk_size=None):
        """IgGM-aligned forward path for IgGM v1.5 checkpoints."""

        rmsk_vec_motf = None
        if torch.min(inputs['pmsk-ligand']) == 0:
            rmsk_vec_motf = 1 - inputs['pmsk-ligand']

        penc_tns_ts = self.__calc_penc_tns_ts(inputs)
        pfea_tns_st = self.__calc_pfea_tns_st(inputs)
        pfea_tns_rp = self.__calc_pfea_tns_rp(inputs)

        penc_tns = self.net['linear_ts'](penc_tns_ts)
        sfea_tns_init = torch.cat([inputs['sfea-i'], penc_tns], dim=2)
        sfea_tns = self.net['linear_si'](sfea_tns_init)
        pfea_tns = self.net['linear_pi'](inputs['pfea-i'])
        pfea_tns = pfea_tns + pfea_tns_rp + pfea_tns_st

        pfea_tns_ts = self.net['linear_ts_pair'](penc_tns_ts)
        pfea_tns = pfea_tns + pfea_tns_ts.unsqueeze(2) + pfea_tns_ts.unsqueeze(1)

        asym_id = inputs['asym-id'][0].view(-1)
        chn_lens = self._chain_lengths_from_asym(asym_id)
        target_len = inputs['a-cord'].shape[-3]
        binder_len = len(asym_id) - target_len
        # Defensive: if the antigen coordinates (a-cord) were not cropped in
        # sync with the sequence/asym_id, target_len can exceed len(asym_id),
        # making the downstream `pfea_tns[:, -target_len:, -target_len:, :]`
        # slice overflow and trigger an opaque CUDA device-side assert. Raise
        # a clear error instead so the mismatch is diagnosable.
        if target_len > len(asym_id) or binder_len < 0:
            raise ValueError(
                f'Antigen/receptor length mismatch after crop: '
                f'asym_id len={len(asym_id)}, a-cord len={target_len}, '
                f'binder_len={binder_len}. The antigen coordinates were not '
                f'cropped in sync with the sequence. Check max_antigen_size '
                f'and the crop path in build_chains_from_json_entry.'
            )
        pfea_tns = pfea_tns + self.crpe_encoder(chn_lens, asym_id)

        entity_mat = inputs.get('entity_mat')
        if entity_mat is None:
            aa_seqs_by_chain = []
            offset = 0
            for chain_len in chn_lens:
                aa_seqs_by_chain.append(inputs['seq-p'][0][offset:offset + chain_len])
                offset += chain_len
            enty_ids = get_entity_ids(aa_seqs_by_chain).to(asym_id.device)
            entity_mat = (enty_ids.unsqueeze(1) == enty_ids.unsqueeze(0)).long()
        pfea_tns = pfea_tns + self.entity_embed(entity_mat).unsqueeze(0)

        ic_feat = inputs.get('ic_feat')
        if ic_feat is not None:
            if ic_feat.dim() == 2:
                ic_feat = ic_feat.unsqueeze(0)
            elif ic_feat.dim() == 3 and ic_feat.shape[0] == ic_feat.shape[1]:
                batch_size = inputs['sfea-i'].shape[0]
                if ic_feat.shape[0] != batch_size:
                    ic_feat = ic_feat.unsqueeze(0)

        if self.use_icf and ic_feat is not None and target_len > 0:
            ligand_feat = {
                'seq': inputs['seq-p'][0][:binder_len],
                'cord': inputs['cord-p'][0][:binder_len],
            }
            receptor_feat = {
                'seq': inputs['seq-p'][0][-target_len:],
                'cord': inputs['cord-p'][0][-target_len:],
            }
            sfea_tns = sfea_tns + self.icf_embed_sfea(ligand_feat, receptor_feat, ic_feat)
            pfea_tns = pfea_tns + self.icf_embed_pfea(ligand_feat, receptor_feat, ic_feat, pfea_tns)

        if target_len > 0:
            a_cord = inputs['a-cord']
            a_cmsk = inputs['a-cmsk']
            if a_cord.dim() == 3:
                a_cord = a_cord.unsqueeze(0)
                a_cmsk = a_cmsk.unsqueeze(0)
            if a_cord.shape[1] != target_len:
                a_cord = a_cord[:, -target_len:]
                a_cmsk = a_cmsk[:, -target_len:]
            n_smpls_cur = inputs['sfea-i'].shape[0]
            if a_cord.shape[0] == 1 and n_smpls_cur > 1:
                struct_encd = self.net['struct_encoder'](a_cord, a_cmsk).expand(
                    n_smpls_cur, -1, -1, -1).contiguous()
            else:
                struct_encd = self.net['struct_encoder'](a_cord, a_cmsk)
            pfea_tns[:, -target_len:, -target_len:, :] += struct_encd

        if inputs_sc is not None:
            rc_inputs = {
                'sfea': inputs_sc['sfea'] + self.net['linear_lt_sd'](inputs_sc['logt']),
                'pfea': inputs_sc['pfea'],
                'cord': inputs_sc['cord'],
            }
            mfea_tns, pfea_tns = self.net['rc_embed_sd'](
                sfea_tns.unsqueeze(dim=1), pfea_tns, rc_inputs=rc_inputs)
            sfea_tns = mfea_tns[:, 0]

        sfea_tns, pfea_tns = self.net['evoformer'](sfea_tns, pfea_tns, chunk_size=chunk_size)

        sfea_tns_seq = sfea_tns + self.net['seq_branch'](sfea_tns)
        sfea_tns_seq = self.net['norm_aa'](sfea_tns_seq)
        logt_tns_aa = self.net['aa_pred'](sfea_tns_seq).permute(0, 2, 1)

        sfea_tns_gated = self.net['seq_str_gate'](sfea_tns, sfea_tns_seq.detach())
        sfea_tns_st, cord_list, param_list, _, fram_tns_sc = self.net['af2_smod'](
            inputs['seq-p'], sfea_tns_gated, pfea_tns, penc_tns,
            cord_tns_init=inputs['cord-p'],
            cmsk_tns_init=inputs['cmsk-p'],
            rmsk_vec_motf=rmsk_vec_motf,
        )

        logt_tns_cb, logt_tns_om, logt_tns_th, logt_tns_ph = self.net['da_pred'](pfea_tns)

        return {
            'sfea': sfea_tns,
            'mask': inputs['pmsk'],
            'pfea': pfea_tns,
            '1d': logt_tns_aa,
            '1d_mask': inputs['pmsk'].to(torch.bool),
            '3d_mask': inputs['pmsk-ligand'].to(torch.bool),
            '2d': {'cb': logt_tns_cb, 'om': logt_tns_om, 'th': logt_tns_th, 'ph': logt_tns_ph},
            '3d': {
                'cord': cord_list,
                'param': param_list,
                'fram_tns_sc': fram_tns_sc,
            },
        }

    @staticmethod
    def _chain_lengths_from_asym(asym_id):
        """Return contiguous chain lengths in sequence order."""
        chn_lens = []
        last = None
        count = 0
        for value in asym_id.tolist():
            if last is None or value == last:
                count += 1
            else:
                chn_lens.append(count)
                count = 1
            last = value
        if count:
            chn_lens.append(count)
        return chn_lens

    def __build_model(self):
        """Build the antibody structure prediction model."""

        # initialization
        net = nn.ModuleDict()

        if self.v15_style:
            net['linear_ts'] = nn.Linear(self.n_dims_penc, self.n_dims_penc)
            net['linear_si'] = nn.Linear(self.n_dims_sfea_init + self.n_dims_penc, self.n_dims_sfea)
            net['linear_pi'] = nn.Linear(self.n_dims_pfea_init, self.n_dims_pfea)
            net['linear_ts_pair'] = nn.Linear(self.n_dims_penc, self.n_dims_pfea)
            net['struct_encoder'] = IgGMStructEncoder(self.n_dims_pfea)
            net['evoformer'] = PairformerStack(
                n_lyrs=self.n_lyrs_2d,
                n_dims_sfea=self.n_dims_sfea,
                n_dims_pfea=self.n_dims_pfea,
                use_checkpoint=self.use_checkpoint,
            )
            net['af2_smod'] = StructureModule(
                n_lyrs=self.n_lyrs_3d,
                n_dims_sfea=self.n_dims_sfea,
                n_dims_pfea=self.n_dims_pfea,
                n_dims_encd=self.n_dims_penc,
                pred_oxyg=self.pred_oxyg,
                pred_schn=self.pred_schn,
            )
            net['seq_branch'] = nn.Sequential(
                nn.LayerNorm(self.n_dims_sfea),
                nn.Linear(self.n_dims_sfea, self.n_dims_sfea),
                nn.GELU(),
                nn.Linear(self.n_dims_sfea, self.n_dims_sfea),
            )
            nn.init.zeros_(net['seq_branch'][3].weight)
            nn.init.zeros_(net['seq_branch'][3].bias)
            net['norm_aa'] = nn.LayerNorm(self.n_dims_sfea)
            net['aa_pred'] = nn.Linear(self.n_dims_sfea, len(RESD_NAMES_1C))
            net['seq_str_gate'] = SeqStrGate(self.n_dims_sfea, init_bias=5.0)
            net['da_pred'] = IgGMPairPredictor(
                n_dims_pfea=self.n_dims_pfea,
                n_bins_list=[37, 25, 25, 25],
            )
            net['linear_lt_sd'] = nn.Linear(len(RESD_NAMES_1C), self.n_dims_sfea)
            net['rc_embed_sd'] = IgGMRcEmbedNet(
                n_dims_mfea=self.n_dims_sfea,
                n_dims_pfea=self.n_dims_pfea,
            )
            return net

        # initial projection
        net['linear-ts'] = nn.Linear(self.n_dims_penc, self.n_dims_penc)
        net['linear-sq'] = nn.Linear(self.n_dims_penc, self.n_dims_penc)
        net['linear-si'] = nn.Linear(self.n_dims_sfea_init + self.n_dims_penc, self.n_dims_sfea)
        net['linear-pi'] = nn.Linear(self.n_dims_pfea_init, self.n_dims_pfea)

        net['struct_encoder'] = StructEncoder(self.n_dims_pfea)

        # Evoformer
        net['evoformer'] = EvoformerStackSS(
            num_layers=self.n_lyrs_2d,
            c_s=self.n_dims_sfea,
            c_z=self.n_dims_pfea,
        )

        # AF2SMod
        net['af2_smod'] = StructureModule(
            n_lyrs=self.n_lyrs_3d,
            n_dims_sfea=self.n_dims_sfea,
            n_dims_pfea=self.n_dims_pfea,
            n_dims_encd=self.n_dims_penc,
            pred_oxyg=self.pred_oxyg,
            pred_schn=self.pred_schn,
        )

        # ConfidenceHead (optional, for pLDDT/ipTM/pTM/PAE metrics)
        if self.use_conf_head:
            from IgGM.model.module.confidence import ConfidenceHead
            net['conf_head'] = ConfidenceHead(
                n_dims_sfea=self.n_dims_sfea,
                n_dims_pfea=self.n_dims_pfea,
            )

        # residue type predictor
        net['norm_aa'] = nn.LayerNorm(self.n_dims_sfea)
        net['aa_pred'] = nn.Linear(self.n_dims_sfea, len(RESD_NAMES_1C))

        # PairPredictor (auxiliary predictions for inter-residue geometries)
        net['da_pred'] = IgGMPairPredictor(
            n_dims_pfea=self.n_dims_pfea,
            n_bins_list=[37, 25, 25, 25],
        )

        # RcEmbedNet (for self-conditioning inputs)
        net['linear-lt-sd'] = nn.Linear(len(RESD_NAMES_1C), self.n_dims_sfea)
        net['rc_embed-sd'] = RcEmbedNet(
            n_dims_mfea=self.n_dims_sfea,
            n_dims_pfea=self.n_dims_pfea,
        )

        return net

    def __calc_penc_tns_ts(self, inputs):
        """Calculate sinusoidal positional encodings for time-steps."""

        # initialization
        n_resds = len(inputs['seq-p'][0])
        linear_key = 'linear_si' if self.v15_style else 'linear-si'
        weight = self.net[linear_key].weight
        device = weight.device
        target_dtype = weight.dtype

        # calculate sinusoidal positional encodings for time-steps
        idxs_vec = torch.tensor(inputs['step'], device=device)  # N
        penc_mat = self.ts_encoder(idxs_vec)  # N x D
        penc_tns = penc_mat.unsqueeze(dim=1).repeat(1, n_resds, 1)  # N x L x D

        # Match the dtype expected by downstream nn.Linear (linear_si /
        # linear_ts share the same module precision); without this, bf16 / fp16
        # inference triggers "mat1 and mat2 must have the same dtype".
        if penc_tns.dtype != target_dtype:
            penc_tns = penc_tns.to(target_dtype)

        return penc_tns

    def __calc_penc_tns_sq(self, inputs):
        """Calculate sinusoidal positional encodings for sequences.

        Notes:
        * All the perturbed sequences are in the same length, and sinusoidal positional encodings
            only depend on the sequence length (rather the sequence itself).
        """

        # initialization
        n_smpls = len(inputs['seq-p'])
        n_resds = len(inputs['seq-p'][0])
        linear_key = 'linear_si' if self.v15_style else 'linear-si'
        weight = self.net[linear_key].weight
        device = weight.device
        target_dtype = weight.dtype

        # calculate sinusoidal positional encodings for sequences
        idxs_vec = torch.arange(n_resds, device=device)  # L
        penc_mat = self.sq_encoder(idxs_vec)  # L x D
        penc_tns = penc_mat.unsqueeze(dim=0).repeat(n_smpls, 1, 1)  # N x L x D

        # Same precision alignment as __calc_penc_tns_ts: keep encoding dtype
        # in sync with downstream nn.Linear weight dtype under bf16 / fp16.
        if penc_tns.dtype != target_dtype:
            penc_tns = penc_tns.to(target_dtype)

        return penc_tns

    def __calc_pfea_tns_rp(self, inputs):
        """Calculate relative positional encodings.

        Notes:
        * All the perturbed sequences are in the same length, and relative positional encodings
            only depend on the sequence length (rather the sequence itself).
        """

        # initialization
        n_smpls = len(inputs['seq-p'])

        # calculate relative positional encodings
        pfea_tns = self.rp_encoder(inputs['seq-p'][0])  # L x L x D
        pfea_tns = pfea_tns.unsqueeze(dim=0).repeat(n_smpls, 1, 1, 1) if n_smpls > 1 else pfea_tns  # N x L x L x D

        return pfea_tns

    def __calc_pfea_tns_st(self, inputs):
        """Calculate structure encodings."""

        pfea_tns = self.st_encoder(inputs['cord-p'], inputs['cmsk-p'])

        return pfea_tns
