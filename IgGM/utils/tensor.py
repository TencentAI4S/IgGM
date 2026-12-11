# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
"""Tensor / nested-container utilities used across IgGM."""

from functools import partial
from typing import List, Tuple, Union

import numpy as np
import torch


def to(tensor, device=None, dtype=None, non_blocking=False):
    """Recursively move a tensor / list / tuple / dict to `device` and `dtype`."""
    if isinstance(tensor, (list, tuple)):
        return [to(t, device=device, dtype=dtype, non_blocking=non_blocking)
                for t in tensor]
    if isinstance(tensor, dict):
        return {k: to(v, device=device, dtype=dtype, non_blocking=non_blocking)
                for k, v in tensor.items()}
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device=device, dtype=dtype, non_blocking=non_blocking)
    if isinstance(tensor, np.ndarray):
        return torch.tensor(tensor, dtype=dtype, device=device)
    return tensor


def to_tensor(data, dtype=None, device=None):
    return to(data, dtype=dtype, device=device)


def to_device(tensor, device, non_blocking=False):
    return to(tensor, device, non_blocking=non_blocking)


def clone(data):
    """Recursively detach-and-clone a tensor / list / dict."""
    if isinstance(data, list):
        return [clone(x) for x in data]
    if isinstance(data, dict):
        return {k: clone(v) for k, v in data.items()}
    if isinstance(data, torch.Tensor):
        return data.detach().clone()
    return data


def permute_final_dims(tensor: torch.Tensor, inds: Union[List, Tuple]):
    """Permute the trailing `len(inds)` dims of `tensor` according to `inds`."""
    zero_index = -len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


def flatten_final_dims(t: torch.Tensor, num_dims: int):
    """Flatten the last `num_dims` dims of `t` into a single dim."""
    return t.reshape(t.shape[:-num_dims] + (-1,))


def dict_map(fn, dic, leaf_type):
    return {k: (dict_map(fn, v, leaf_type) if isinstance(v, dict)
                else tree_map(fn, v, leaf_type))
            for k, v in dic.items()}


tensor_dict_map = partial(dict_map, leaf_type=torch.Tensor)


def tree_map(fn, tree, leaf_type):
    if isinstance(tree, dict):
        return dict_map(fn, tree, leaf_type)
    if isinstance(tree, list):
        return [tree_map(fn, x, leaf_type) for x in tree]
    if isinstance(tree, tuple):
        return tuple(tree_map(fn, x, leaf_type) for x in tree)
    if isinstance(tree, leaf_type):
        return fn(tree)
    raise ValueError(f'Unsupported tree node type: {type(tree)}')


tensor_tree_map = partial(tree_map, leaf_type=torch.Tensor)


def cdist(x1, x2=None):
    """Pairwise distance matrix between rows of `x1` and `x2`.

    Args:
        x1: tensor of shape (N, D) or (B, N, D).
        x2: optional tensor of shape (M, D) or (B, M, D); defaults to `x1`.

    Returns:
        Distance tensor of shape (N, M) or (B, N, M).

    The matrix-multiplication shortcut is disabled to avoid numerical issues.
    """
    x2 = x1 if x2 is None else x2
    if x1.ndim == 2 and x2.ndim == 2:
        return cdist(x1.unsqueeze(0), x2.unsqueeze(0))[0]

    assert x1.ndim == 3 and x2.ndim == 3
    assert x1.shape[0] == x2.shape[0] and x1.shape[2] == x2.shape[2]
    return torch.cdist(x1, x2, compute_mode='donot_use_mm_for_euclid_dist')


def _kernel_make_viewless_tensor(inp, requires_grad):
    """Create a viewless tensor sharing storage with `inp`.

    Avoids retaining a reference to the originally-viewed tensor that would
    otherwise persist via the `_base` field.
    """
    out = torch.empty((1,), dtype=inp.dtype, device=inp.device,
                      requires_grad=requires_grad)
    out.data = inp.data
    return out


class MakeViewlessTensor(torch.autograd.Function):
    """Autograd-aware viewless tensor constructor (used when keep_graph=True)."""

    @staticmethod
    def forward(ctx, inp, requires_grad):
        return _kernel_make_viewless_tensor(inp, requires_grad)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def make_viewless_tensor(inp, requires_grad, keep_graph):
    """Return a viewless tensor sharing data with `inp`.

    Pass `keep_graph=True` if the autograd graph must be preserved.
    """
    if inp._base is None:
        return inp
    if keep_graph:
        return MakeViewlessTensor.apply(inp, requires_grad)
    return _kernel_make_viewless_tensor(inp, requires_grad)
