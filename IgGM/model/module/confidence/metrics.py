# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Confidence-related evaluation metric computation functions."""

import torch


def calc_bin_centers(boundaries: torch.Tensor):
    """Gets the bin centers from the bin edges.

    Args:
        boundaries: [num_bins - 1] the error bin edges.

    Returns:
        bin_centers: [num_bins] the error bin centers.
    """
    step = boundaries[1] - boundaries[0]
    bin_centers = boundaries + step / 2
    bin_centers = torch.cat(
        [bin_centers, (bin_centers[-1] + step).unsqueeze(-1)], dim=0
    )
    return bin_centers


def compute_ptmscore(logits, max_bin=31, no_bins=64, residue_weights=None, asym_id=None,
                     interface=False, pairwise=False, d0_num_res=None):
    """Compute predicted TMscore or predicted interface TMscore.

    Args:
        logits: the logits output from ptm_net: [L, L, n_bins]
        max_bin: the max distance of error bins
        no_bins: the number of error bins
        residue_weights: the per residue weight to use for the expectation: [L]
        asym_id: the asymmetric unit ID - the chain ID. Only needed for ipTM calculation.
        interface: If true, interface predicted TMscore is computed
        pairwise: If true, only two chains will be considered
        d0_num_res: (optional) number of residues for d0 calculation

    Returns:
        ptm_score: The predicted TMscore (ptm) or interface TMscore (iptm)
    """
    L = logits.shape[-2]
    if residue_weights is None:
        residue_weights = torch.ones((L), device=logits.device)

    boundaries = torch.linspace(0, max_bin, steps=(no_bins - 1), device=logits.device)
    bin_centers = calc_bin_centers(boundaries)

    if d0_num_res is not None:
        num_res = torch.tensor(d0_num_res, dtype=logits.dtype, device=logits.device)
    else:
        num_res = torch.sum(residue_weights)
    clipped_n = max(num_res, 19)

    d0 = 1.24 * (clipped_n - 15) ** (1.0 / 3) - 1.8

    probs = torch.nn.functional.softmax(logits, dim=-1)

    tm_per_bin = 1.0 / (1 + (bin_centers ** 2) / (d0 ** 2))
    predicted_tm_term = torch.sum(probs * tm_per_bin, dim=-1)
    pair_mask = torch.ones((L, L), device=logits.device)

    if interface and asym_id is not None:
        if pairwise:
            last_chn_id = torch.max(asym_id)
            pair_mask = (asym_id != last_chn_id)[:, None] == (asym_id == last_chn_id)[None, :]
        else:
            pair_mask *= asym_id[:, None] != asym_id[None, :]

    predicted_tm_term *= pair_mask
    pair_residue_weights = pair_mask * (residue_weights[None, :] * residue_weights[:, None])

    normed_residue_mask = pair_residue_weights / (1e-8 + torch.sum(pair_residue_weights, dim=-1, keepdim=True))

    per_alignment = torch.sum(predicted_tm_term * normed_residue_mask, dim=-1)

    weighted = per_alignment * residue_weights
    argmax = (weighted == torch.max(weighted)).nonzero()[0]

    return per_alignment[tuple(argmax)]


def compute_chain_pairwise_ptm(logits, asym_id, max_bin=31, no_bins=64):
    """Compute chain_pairwise_predicted_tm_scores (following AlphaFold 3).

    Diagonal [i, i] is chain i's own chain_ptm.
    Off-diagonal [i, j] is the ipTM between chain i and chain j.

    Args:
        logits: PAE logits, [L, L, n_bins]
        asym_id: chain ID, [L] (integer tensor)
        max_bin: max distance bin boundary
        no_bins: number of bins

    Returns:
        chain_pair_ptm: [num_chains, num_chains] tensor
    """
    unique_chains = torch.unique(asym_id)
    num_chains = len(unique_chains)
    device = logits.device

    boundaries = torch.linspace(0, max_bin, steps=(no_bins - 1), device=device)
    bin_centers = calc_bin_centers(boundaries)
    probs = torch.nn.functional.softmax(logits, dim=-1)

    chain_pair_ptm = torch.zeros((num_chains, num_chains), device=device)

    for i, chain_i in enumerate(unique_chains):
        chain_i_mask = (asym_id == chain_i)
        for j in range(i, num_chains):
            chain_j = unique_chains[j]
            chain_j_mask = (asym_id == chain_j)

            subset_mask = chain_i_mask | chain_j_mask
            indices = torch.where(subset_mask)[0]

            sub_probs = probs[indices][:, indices]
            sub_asym_id = asym_id[indices]
            L_sub = len(indices)

            is_interface = (chain_i != chain_j)

            clipped_n = max(L_sub, 19)
            d0 = 1.24 * (clipped_n - 15) ** (1.0 / 3) - 1.8

            tm_per_bin = 1.0 / (1 + (bin_centers ** 2) / (d0 ** 2))
            predicted_tm_term = torch.sum(sub_probs * tm_per_bin, dim=-1)

            pair_mask = torch.ones((L_sub, L_sub), device=device)
            if is_interface:
                pair_mask = (sub_asym_id[:, None] != sub_asym_id[None, :]).float()

            predicted_tm_term = predicted_tm_term * pair_mask

            normed_mask = pair_mask / (1e-8 + torch.sum(pair_mask, dim=-1, keepdim=True))
            per_alignment = torch.sum(predicted_tm_term * normed_mask, dim=-1)

            if pair_mask.sum() == 0:
                score = torch.tensor(float('nan'), device=device)
            else:
                score = per_alignment.max()

            chain_pair_ptm[i, j] = score
            chain_pair_ptm[j, i] = score

    return chain_pair_ptm