# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Pairformer stack for pair and single feature refinement."""

import typing as T

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from IgGM.model.layer.dropout import DropoutRowwise, DropoutColumnwise

from IgGM.model.module.attention.triangular_multiplicative_update import (
    TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming)
from IgGM.model.module.attention.triangular_attention import (
    TriangleAttentionStartingNode, TriangleAttentionEndingNode)
from IgGM.model.module.attention.attention_pair_bias import AttentionPairBias
from IgGM.model.module.attention.transition import Transition


class PairformerBlock(nn.Module):
    """Single pairformer block: triangle ops on pair, attention+MLP on single."""

    def __init__(self,
                 c_s: int = 384,
                 c_z: int = 256,
                 num_heads_pair: int = 4,
                 num_heads_seq: int = 16,
                 sliding_window_size: int = None,
                 seq_dropout: float = 0.0,
                 pair_dropout: float = 0.25):
        super(PairformerBlock, self).__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.tri_mul_out = TriangleMultiplicationOutgoing(self.c_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(self.c_z)
        self.tri_att_start = TriangleAttentionStartingNode(self.c_z,
                                                           num_heads=num_heads_pair)
        self.tri_att_end = TriangleAttentionEndingNode(self.c_z,
                                                       num_heads=num_heads_pair)
        self.mlp_pair = Transition(self.c_z)

        self.attn_seq = AttentionPairBias(self.c_s,
                                          c_beta=self.c_z,
                                          num_heads=num_heads_seq,
                                          sliding_window_size=sliding_window_size)
        self.mlp_seq = Transition(self.c_s)

        self.seq_dropout = nn.Dropout(seq_dropout)
        self.row_dropout = DropoutRowwise(pair_dropout)
        self.col_dropout = DropoutColumnwise(pair_dropout)

    def forward(self,
                s: torch.Tensor,
                z: torch.Tensor,
                mask: T.Optional[torch.Tensor] = None,
                chunk_size: T.Optional[int] = None):
        """
        Args:
            s: [*, seq_len, c_s], seq feature
            z: [*, seq_len, seq_len, c_z], pair feature
            mask: [*, seq_len], sequence mask

        Returns:
            s: updated seq feature
            z: updated pair feature
        """
        if mask is not None:
            assert len(mask.shape) == 2
            pair_mask = mask[:, :, None] * mask[:, None, :]
        else:
            pair_mask = None

        z = z + self.row_dropout(self.tri_mul_out(z, mask=pair_mask))
        z = z + self.row_dropout(self.tri_mul_in(z, mask=pair_mask))
        z = z + self.row_dropout(self.tri_att_start(z, mask=pair_mask, chunk_size=chunk_size))
        z = z + self.col_dropout(self.tri_att_end(z, mask=pair_mask, chunk_size=chunk_size))
        z = z + self.mlp_pair(z)

        s = s + self.seq_dropout(self.attn_seq(s, beta=z, mask=mask))
        s = s + self.mlp_seq(s)

        return s, z


class PairformerStack(nn.Module):
    """Stacked PairformerBlock layers."""

    def __init__(
            self,
            n_lyrs: int = 48,
            n_dims_sfea: int = 384,
            n_dims_pfea: int = 256,
            num_heads_pair: int = 4,
            num_heads_seq: int = 16,
            sliding_window_size: int = None,
            seq_dropout: float = 0.0,
            pair_dropout: float = 0.25,
            use_checkpoint: bool = True,
    ):
        super().__init__()

        self.n_lyrs = n_lyrs
        self.n_dims_sfea = n_dims_sfea
        self.n_dims_pfea = n_dims_pfea
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList()
        for _ in range(self.n_lyrs):
            block = PairformerBlock(
                self.n_dims_sfea,
                self.n_dims_pfea,
                num_heads_pair=num_heads_pair,
                num_heads_seq=num_heads_seq,
                sliding_window_size=sliding_window_size,
                seq_dropout=seq_dropout,
                pair_dropout=pair_dropout,
            )
            self.blocks.append(block)

    def forward(self, sfea_tns, pfea_tns, mask=None, n_recys=1, chunk_size=None):
        """
        Args:
            sfea_tns: single features of size N x L x c_s
            pfea_tns: pair features of size N x L x L x c_z
            mask: sequence mask of size N x L
            n_recys: number of recycling iterations
            chunk_size: chunk size for memory-efficient attention

        Returns:
            sfea_tns: updated single features
            pfea_tns: updated pair features
        """
        requires_grad = next(iter(self.parameters())).requires_grad
        for _ in range(n_recys):
            for block in self.blocks:
                if not (self.training and self.use_checkpoint and requires_grad):
                    sfea_tns, pfea_tns = block(sfea_tns, pfea_tns, mask, chunk_size)
                else:
                    sfea_tns, pfea_tns = checkpoint(
                        block, sfea_tns, pfea_tns, mask, chunk_size,
                        use_reentrant=False
                    )

        return sfea_tns, pfea_tns