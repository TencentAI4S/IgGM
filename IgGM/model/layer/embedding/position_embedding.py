# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
import torch
import torch.nn as nn


class SinusoidalPositionEmbedding(nn.Module):
    """Positional encoder."""

    def __init__(self, dim=32, max_len=1024):
        super().__init__()
        assert dim % 2 == 0, 'number of dimensions in positional encodings must be even'
        self.n_dims = dim
        self.max_len = max_len
        self.n_freqs = self.n_dims // 2
        # Register as a buffer so freq_vec follows module.to(device=..., dtype=...);
        # required for bf16 / fp16 inference to avoid fp32 encoding vs bf16 weight
        # dtype mismatch in downstream nn.Linear.
        freq_vec = torch.pow(
            self.max_len,
            torch.arange(self.n_freqs) / (self.n_freqs - 1),
        )
        self.register_buffer('freq_vec', freq_vec, persistent=False)

    def forward(self, idxs_vec):
        """Run the positional encoder.

        Args:
            idxs_vec: residue indices of size N

        Returns:
            encd_mat: positional encodings of size N x D
        """

        # freq_vec is a buffer and already lives on the right device / dtype;
        # align idxs_vec to it so sin/cos output matches the module precision.
        target_dtype = self.freq_vec.dtype
        idxs = idxs_vec.to(device=self.freq_vec.device, dtype=target_dtype)

        encd_mat = torch.cat([
            torch.sin(idxs.view(-1, 1) / self.freq_vec.view(1, -1)),
            torch.cos(idxs.view(-1, 1) / self.freq_vec.view(1, -1)),
        ], dim=1)

        # Some PyTorch versions internally promote bf16 inputs of sin/cos to fp32,
        # which would break downstream bf16 nn.Linear with a mat1/mat2 dtype mismatch.
        # Cast the result back to the buffer dtype to keep the output type stable.
        if encd_mat.dtype != target_dtype:
            encd_mat = encd_mat.to(target_dtype)

        return encd_mat
