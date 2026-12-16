"""Custom PyTorch attention rollout implementation for Vision Transformers.

Implemented directly with PyTorch tensor operations (no Grad-CAM, Captum, or
external interpretability packages).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


def compute_attention_rollout(
    attentions: Sequence[torch.Tensor],
    head_fusion: str = "mean",
) -> np.ndarray:
    """Compute CLS-to-patch attention rollout grid from per-layer attention tensors.

    Args:
        attentions: Sequence of L tensors, each with shape [batch, heads, tokens, tokens].
        head_fusion: How to aggregate attention heads per layer ('mean' or 'max').

    Returns:
        2D NumPy float32 array of shape (grid_h, grid_w), e.g. (14, 14) for 224x224 / 16.
    """
    if not attentions:
        raise ValueError("attentions sequence cannot be empty.")

    first = attentions[0]
    if first.ndim != 4:
        raise ValueError(f"Expected 4D attention tensor [B, H, T, T], got shape {tuple(first.shape)}")

    num_tokens = int(first.shape[-1])
    if int(first.shape[-2]) != num_tokens:
        raise ValueError(f"Attention matrix must be square, got shape {tuple(first.shape)}")
    if num_tokens < 2:
        raise ValueError(f"Expected at least 2 tokens (CLS + patches), got {num_tokens}")

    device = first.device
    dtype = torch.float32
    rollout = torch.eye(num_tokens, device=device, dtype=dtype)
    eye = torch.eye(num_tokens, device=device, dtype=dtype)

    for layer_idx, attn in enumerate(attentions):
        if attn.ndim != 4 or attn.shape[-2:] != (num_tokens, num_tokens):
            raise ValueError(
                f"Layer {layer_idx} attention shape mismatch: expected [B, H, {num_tokens}, {num_tokens}], "
                f"got {tuple(attn.shape)}"
            )
        attn_single = attn[0].to(dtype=dtype)
        if head_fusion == "mean":
            A = attn_single.mean(dim=0)
        elif head_fusion == "max":
            A = attn_single.max(dim=0).values
        else:
            raise ValueError(f"Unsupported head_fusion='{head_fusion}'. Use 'mean' or 'max'.")

        # Add identity matrix to model residual connections and row-normalize.
        A = A + eye
        A = A / A.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        rollout = A @ rollout

    # Extract CLS token's attention flow to all image patch tokens (excluding CLS itself).
    patch_scores = rollout[0, 1:]
    num_patches = int(patch_scores.numel())
    grid_side = int(math.isqrt(num_patches))
    if grid_side * grid_side != num_patches:
        raise ValueError(
            f"Patch token count {num_patches} is not a perfect square; cannot reshape to 2D grid."
        )

    grid = patch_scores.reshape(grid_side, grid_side).detach().cpu().numpy().astype(np.float32)
    return grid


def compute_last_layer_cls_attention(attentions: Sequence[torch.Tensor]) -> np.ndarray:
    """Extract last-layer head-averaged CLS-to-patch attention grid as a sanity check."""
    if not attentions:
        raise ValueError("attentions sequence cannot be empty.")
    last = attentions[-1][0].to(dtype=torch.float32).mean(dim=0)
    patch_scores = last[0, 1:]
    grid_side = int(math.isqrt(int(patch_scores.numel())))
    if grid_side * grid_side != int(patch_scores.numel()):
        raise ValueError("Patch count is not a perfect square.")
    return patch_scores.reshape(grid_side, grid_side).detach().cpu().numpy().astype(np.float32)
