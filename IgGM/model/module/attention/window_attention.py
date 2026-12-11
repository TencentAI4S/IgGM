# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Window attention module supporting both full and local (sliding window) attention."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from IgGM.model.layer.linear import Linear
from IgGM.utils.tensor import permute_final_dims, flatten_final_dims


def _repeat_kv(x: torch.Tensor, repeats: int, dim=-2) -> torch.Tensor:
    if repeats == 1:
        return x
    return torch.repeat_interleave(x, dim=dim, repeats=repeats)


def _padding_same(seq_len, kernel, stride):
    if seq_len % stride == 0:
        pad = max(kernel - stride, 0)
    else:
        pad = max(kernel - (seq_len % stride), 0)
    return pad


def _pad_at_dim(t, pad, dim=-1, value=0):
    """Pad a tensor at a specific dimension."""
    from_dim = -1 - dim
    pad_tuple = (0, 0) * (from_dim) + pad + (0, 0) * (t.ndim - from_dim - 1)
    return F.pad(t, pad_tuple, value=value)


class WindowAttention(nn.Module):
    """Multi-head attention with optional sliding window (local) attention."""

    def __init__(self,
                 c_q: int,
                 *,
                 c_k: int = None,
                 c_v: int = None,
                 dim: int = None,
                 window_size=None,
                 num_heads,
                 num_kv_heads=None,
                 bias=False,
                 dropout=0.0,
                 pack_qkv=True,
                 gating=False):
        super(WindowAttention, self).__init__()
        dim = dim or c_q
        assert dim % num_heads == 0, f"dim({dim}) must be divisible by num_heads({num_heads})"
        self.dim = dim
        self.c_q = c_q
        self.c_k = c_k or c_q
        self.c_v = c_v or c_q
        self.num_heads = num_heads
        self.head_dim = self.dim // num_heads
        self.bias = bias
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.repeats = self.dim // self.kv_dim
        self.attn_dropout = dropout
        self.pack_qkv = pack_qkv

        if self.pack_qkv:
            self.linear_qkv = Linear(self.dim, self.dim + 2 * self.kv_dim, bias=self.bias)
        else:
            self.linear_q = Linear(self.dim, self.dim, bias=self.bias)
            self.linear_k = Linear(self.dim, self.kv_dim, bias=self.bias)
            self.linear_v = Linear(self.dim, self.kv_dim, bias=self.bias)

        self.linear_o = Linear(self.dim, self.dim, bias=self.bias, init="final")
        self.gating = gating
        if self.gating:
            self.linear_g = Linear(self.dim, self.dim, bias=self.bias, init="gating")
        self.window = (window_size, window_size) if isinstance(window_size, int) else window_size

    def _project_qkv(self, q, k=None, v=None):
        k = q if k is None else k
        v = k if v is None else v
        if self.pack_qkv:
            q, k, v = self.linear_qkv(q).split([self.dim, self.kv_dim, self.kv_dim], dim=-1)
        else:
            q = self.linear_q(q)
            k = self.linear_k(k)
            v = self.linear_v(v)

        q = q.view(q.shape[:-1] + (-1, self.head_dim))
        k = k.view(k.shape[:-1] + (-1, self.head_dim))
        v = v.view(v.shape[:-1] + (-1, self.head_dim))

        k = _repeat_kv(k, self.repeats)
        v = _repeat_kv(v, self.repeats)

        return q, k, v

    def _diag_block_scan(self, attn_mask, window_size):
        local_q_len, local_kv_len = window_size
        q_len, kv_len = attn_mask.shape[-2:]
        num_boxes = q_len // local_q_len
        masks = []
        for i in range(num_boxes):
            offset = i * local_q_len
            masks.append(
                attn_mask[..., offset: offset + local_q_len, offset:offset + local_kv_len]
            )
        return torch.stack(masks, dim=-4)

    def _local_scaled_dot_product_attention(self,
                                             query, key, value,
                                             window_size,
                                             attn_mask=None,
                                             dropout_p=0.0):
        *batch_dims, seq_len, num_heads, head_dim = query.shape
        local_q_len, local_kv_len = window_size
        pad_q_len = _padding_same(seq_len, kernel=local_q_len, stride=local_q_len)
        pad_kv_len = _padding_same(seq_len, kernel=local_kv_len, stride=local_q_len)

        if pad_q_len > 0:
            query = _pad_at_dim(query, (0, pad_q_len), dim=-3)
        if pad_kv_len > 0:
            key = _pad_at_dim(key, (0, pad_kv_len), dim=-3)
            value = _pad_at_dim(value, (0, pad_kv_len), dim=-3)

        if attn_mask is not None:
            if pad_q_len > 0 or pad_kv_len > 0:
                attn_mask = F.pad(attn_mask, (0, pad_kv_len, 0, pad_q_len), value=0)
            attn_mask = self._diag_block_scan(attn_mask, window_size)

        q = query.unfold(dimension=-3, size=local_q_len, step=local_q_len).transpose(-1, -2)
        k = key.unfold(dimension=-3, size=local_kv_len, step=local_q_len).transpose(-1, -2)
        v = value.unfold(dimension=-3, size=local_kv_len, step=local_q_len).transpose(-1, -2)

        if attn_mask is not None and attn_mask.shape[0] != q.shape[0]:
            n = q.shape[0] // attn_mask.shape[0]
            attn_mask = attn_mask.repeat_interleave(n, dim=0)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        y = y.transpose(-2, -3)
        return y.reshape(*batch_dims, -1, num_heads * head_dim)[..., :seq_len, :]

    def _scaled_dot_product_attention(self, q, k, v, attn_mask=None, dropout_p=0.0):
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        y = y.transpose(-2, -3)
        return flatten_final_dims(y, 2)

    def forward(self,
                query: torch.Tensor,
                key: torch.Tensor = None,
                value: torch.Tensor = None,
                attn_mask: Optional[torch.Tensor] = None,
                attn_bias: Optional[torch.Tensor] = None):
        q, k, v = self._project_qkv(query, key, value)

        if attn_mask is not None:
            attn_mask = attn_mask.bool()

        if attn_bias is not None:
            if isinstance(attn_bias, (list, tuple)):
                attn_bias = sum(attn_bias)
            if attn_mask is not None:
                if attn_mask.shape != attn_bias.shape:
                    attn_mask = attn_mask.expand_as(attn_bias)
                attn_bias.masked_fill_(~attn_mask, torch.finfo(attn_bias.dtype).min)
            attn_mask = attn_bias.to(query.dtype)

        dropout_p = self.attn_dropout if self.training else 0.0
        seq_len = query.shape[-2]

        if self.window is None or seq_len <= max(self.window):
            y = self._scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        else:
            if len(query.shape) > 3:
                q, k, v = [xs.reshape(-1, *xs.shape[-3:]) for xs in [q, k, v]]
                attn_mask = attn_mask.reshape(-1, *attn_mask.shape[-3:])
            y = self._local_scaled_dot_product_attention(q, k, v,
                                                          window_size=self.window,
                                                          attn_mask=attn_mask,
                                                          dropout_p=dropout_p)
            if len(query.shape) > 3:
                batch_dims = query.shape[:-2]
                y = y.reshape(*batch_dims, *y.shape[-2:])

        if self.gating:
            y = y * self.linear_g(query).sigmoid()

        y = self.linear_o(y)
        return y