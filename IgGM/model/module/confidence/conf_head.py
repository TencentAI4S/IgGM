# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""The network for predicting TM-score."""

import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange

from IgGM.model.module.confidence.metrics import compute_ptmscore, compute_chain_pairwise_ptm
from IgGM.model.module.evoformer.pairformer import PairformerStack


class ConfidenceHead(nn.Module):
    """The network for predicting pLDDT, pTM, ipTM, PAE, and PDE."""

    DEFAULT_N_BINS_DIST = 18
    DEFAULT_DIST_MIN = 3.375
    DEFAULT_DIST_MAX = 21.375
    DEFAULT_N_BINS_LDDT = 50
    DEFAULT_N_BINS_PDE = 64
    DEFAULT_N_BINS_PAE = 64
    DEFAULT_N_LYRS_EVO = 4

    def __init__(
        self,
        n_dims_sfea=192,
        n_dims_pfea=128,
        n_bins_dist=DEFAULT_N_BINS_DIST,
        dist_min=DEFAULT_DIST_MIN,
        dist_max=DEFAULT_DIST_MAX,
        n_bins_lddt=DEFAULT_N_BINS_LDDT,
        n_bins_pde=DEFAULT_N_BINS_PDE,
        n_bins_pae=DEFAULT_N_BINS_PAE,
        n_lyrs_evo=DEFAULT_N_LYRS_EVO,
    ):
        super().__init__()

        self.n_bins_dist = n_bins_dist
        self.dist_min = dist_min
        self.dist_max = dist_max
        self.bin_wid = (self.dist_max - self.dist_min) / self.n_bins_dist

        self.n_bins_lddt = n_bins_lddt
        self.bin_vals_lddt = (torch.arange(self.n_bins_lddt) + 0.5) / self.n_bins_lddt

        self.n_bins_pde = n_bins_pde
        self.n_bins_pae = n_bins_pae

        self.dist_bin_pairwise_embed = nn.Embedding(self.n_bins_dist, n_dims_pfea)

        self.evoformer_stack = PairformerStack(
            n_lyrs=n_lyrs_evo,
            n_dims_sfea=n_dims_sfea,
            n_dims_pfea=n_dims_pfea,
        )

        self.to_pae_logits = nn.Linear(n_dims_pfea, self.n_bins_pae, bias=False)
        self.to_pde_logits = nn.Linear(n_dims_pfea, self.n_bins_pde, bias=False)
        self.to_plddt_logits = nn.Linear(n_dims_sfea, self.n_bins_lddt, bias=False)

    def forward(self, sfea_tns, pfea_tns, cord_tns, asym_id=None, binder_mask=None):
        """Perform the forward pass.

        Args:
            sfea_tns: single features of size N x L x D_s
            pfea_tns: pair features of size N x L x L x D_p
            cord_tns: CA atom coordinates of size N x L x 3
            asym_id: (optional) asymmetric unit ID of size L
            binder_mask: (optional) binder residue mask of size (L,)

        Returns:
            conf_logts: dict of confidence logits (plddt, pae)
            pde_logits: PDE logits (for training loss)
            conf_metric: dict of confidence metrics
        """
        device = sfea_tns.device
        dtype = sfea_tns.dtype
        conf_logts = {}

        # inter-residue distances
        dist_mat = torch.cdist(cord_tns, cord_tns, p=2)
        idxs_mat = torch.clip(torch.floor(
            (dist_mat - self.dist_min) / self.bin_wid).to(torch.int64), 0, self.n_bins_dist - 1)
        pfea_tns = pfea_tns + self.dist_bin_pairwise_embed(idxs_mat).to(dtype)

        # evoformer stack
        sfea_tns_updt, pfea_tns_updt = self.evoformer_stack(sfea_tns, pfea_tns)
        sfea_tns = sfea_tns + sfea_tns_updt
        pfea_tns = pfea_tns + pfea_tns_updt

        # pLDDT
        bin_vals_lddt = self.bin_vals_lddt.to(dtype).to(device).clone()
        plddt_logits = self.to_plddt_logits(sfea_tns)
        conf_logts['plddt'] = plddt_logits
        plddt_res = torch.sum(bin_vals_lddt.view(1, 1, -1) * F.softmax(plddt_logits, dim=-1), dim=2)

        # Binder pLDDT
        plddt_binder = None
        if binder_mask is not None:
            binder_mask_f = binder_mask.float().to(device)
            binder_count = binder_mask_f.sum()
            if binder_count > 0:
                plddt_binder = (plddt_res * binder_mask_f.unsqueeze(0)).sum(dim=1) / binder_count

        # PAE, pTM, ipTM
        tmsc_dict = {}
        pae_logits = self.to_pae_logits(pfea_tns)
        conf_logts['pae'] = pae_logits

        ptm = torch.stack(
            [compute_ptmscore(pae_logits[i]) for i in range(pae_logits.shape[0])])
        tmsc_dict['ptm'] = ptm.detach()

        # chain_pairwise_ptm
        if asym_id is not None and binder_mask is not None:
            max_asym = asym_id.max().item()
            unique_chains = torch.unique(asym_id)
            binder_chain_indices = [i for i, c in enumerate(unique_chains) if c.item() != max_asym]
            if len(binder_chain_indices) > 0:
                chain_pair_ptm = torch.stack(
                    [compute_chain_pairwise_ptm(pae_logits[i], asym_id)
                     for i in range(pae_logits.shape[0])])
                tmsc_dict['chain_pair_ptm'] = chain_pair_ptm.detach()
                chain_ptm_diag = chain_pair_ptm.diagonal(dim1=-2, dim2=-1)
                binder_chain_ptm = chain_ptm_diag[:, binder_chain_indices].mean(dim=-1)
                tmsc_dict['ptm_binder'] = binder_chain_ptm.detach()

        # ipTM
        if asym_id is not None and torch.count_nonzero(asym_id) > 0:
            iptm = torch.stack(
                [compute_ptmscore(pae_logits[i], asym_id=asym_id, interface=True)
                 for i in range(pae_logits.shape[0])])
            tmsc_dict['iptm'] = iptm.detach()

        # PDE (only for training loss)
        symmetric_pairwise_repr = pfea_tns + rearrange(pfea_tns, 'b i j d -> b j i d')
        pde_logits = self.to_pde_logits(symmetric_pairwise_repr)

        # pack metrics
        conf_metric = {
            'plddt_r': plddt_res.detach(),
            **tmsc_dict,
        }
        if plddt_binder is not None:
            conf_metric['plddt_binder'] = plddt_binder.detach()

        return conf_logts, pde_logits, conf_metric