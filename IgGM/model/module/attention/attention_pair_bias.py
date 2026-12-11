# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Attention with pair bias conditioning."""

import torch.nn as nn

from IgGM.utils.tensor import permute_final_dims

from IgGM.model.layer.layer_norm import AdaptiveLayerNorm, LayerNorm
from IgGM.model.layer.linear import Linear
from .window_attention import WindowAttention


class AttentionPairBias(nn.Module):
    """Window attention with single and pair condition.

    Args:
        c_s: dim of single feature
        num_heads: number of attention heads
        c_alpha: dim of single condition
        c_beta: dim of pair condition
        sliding_window_size: window size of local attention
    """

    def __init__(self,
                 c_s,
                 num_heads,
                 c_alpha=None,
                 c_beta=None,
                 sliding_window_size=None):
        super(AttentionPairBias, self).__init__()
        self.c_s = c_s
        self.mha = WindowAttention(self.c_s,
                                   num_heads=num_heads,
                                   window_size=sliding_window_size)
        self.num_heads = num_heads
        self.c_alpha = c_alpha
        if self.c_alpha is not None:
            self.ada_norm = AdaptiveLayerNorm(self.c_s, self.c_alpha)
            self.ada_linear = Linear(self.c_alpha, self.c_s)
            nn.init.constant_(self.ada_linear.bias, -2.0)
        else:
            self.norm = LayerNorm(self.c_s)

        self.c_beta = c_beta
        if self.c_beta is not None:
            self.c_beta = c_beta
            self.proj_beta = nn.Sequential(
                LayerNorm(self.c_beta),
                Linear(self.c_beta, self.num_heads, init="zeros")
            )

    def forward(self, s, alpha=None, beta=None, mask=None, bias=None):
        """
        Args:
            s: [*, seq_len, c_s], single token feature
            alpha: [*, seq_len, c_a], input single condition
            beta: [*, seq_len, seq_len, c_b], input pair condition
            mask: [*, seq_len], input mask
            bias: [*, seq_len, seq_len], attention bias

        Returns:
            s: [*, seq_len, c_s], output single feature
        """
        if alpha is not None:
            s = self.ada_norm(s, alpha)
        else:
            s = self.norm(s)

        if beta is not None:
            beta = self.proj_beta(beta)
            beta = permute_final_dims(beta, (2, 0, 1))
            if bias is not None:
                bias = bias + beta
            else:
                bias = beta

        if mask is not None:
            mask = (mask[..., None] * mask[..., None, :])[..., None, :, :]

        s = self.mha(s, attn_mask=mask, attn_bias=bias)
        if alpha is not None:
            s = s * self.ada_linear(alpha).sigmoid()

        return s