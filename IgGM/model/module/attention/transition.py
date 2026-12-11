# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Transition module: simple MLP with optional adaptive layer norm."""

import torch
import torch.nn as nn

from IgGM.model.layer.layer_norm import AdaptiveLayerNorm, LayerNorm
from IgGM.model.layer.linear import Linear


class Transition(nn.Module):
    """Two-layer MLP transition block with optional adaptive conditioning."""

    def __init__(self, c_in, c_hidden=None, c_alpha=None):
        super(Transition, self).__init__()
        self.c_in = c_in

        c_hidden = c_hidden if c_hidden is not None else 4 * self.c_in
        self.mlp = nn.Sequential(
            Linear(self.c_in, c_hidden),
            nn.SiLU(),
            Linear(c_hidden, self.c_in),
        )
        if c_alpha is None:
            self.norm = LayerNorm(self.c_in)
        else:
            self.c_alpha = c_alpha
            self.ada_norm = AdaptiveLayerNorm(self.c_in, c_alpha=self.c_alpha)
            self.ada_linear = Linear(self.c_alpha, self.c_in)
            nn.init.constant_(self.ada_linear.bias, -2.0)

    def _transition(self, x, alpha=None):
        if alpha is not None:
            x = self.ada_norm(x, alpha)
        else:
            x = self.norm(x)

        x = self.mlp(x)
        if alpha is not None:
            x = x * self.ada_linear(alpha).sigmoid()

        return x

    def forward(self, x, alpha=None):
        """
        Args:
            x: [*, seq_len, dim], single token feature
            alpha: [*, seq_len, c_alpha], input single condition

        Returns:
            [*, seq_len, dim], output single feature
        """
        return self._transition(x, alpha=alpha)