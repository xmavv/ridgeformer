"""Deterministic Gabor quality weights for Stage-2 token pooling.

Quality is computed on the same 224x224 image that goes into ViT.
Each 16x16 patch gets a ridge-response score; CLS gets the mean patch score.
Weights are L1-normalized over the 197 tokens.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


PATCH = 16
GRID = 14
N_PATCHES = GRID * GRID  # 196
N_TOKENS = 1 + N_PATCHES  # CLS + patches


def _gabor_kernels(ksize=15, sigma=4.0, lambd=8.0, gamma=0.5, n_orient=8):
    kernels = []
    for i in range(n_orient):
        theta = i * np.pi / n_orient
        kern = cv2.getGaborKernel(
            (ksize, ksize), sigma, theta, lambd, gamma, psi=0, ktype=cv2.CV_32F
        )
        kern = kern - kern.mean()
        kernels.append(kern)
    return kernels


_KERNELS = _gabor_kernels()


def _image_to_gray_u8(img) -> np.ndarray:
    """Accept CHW/HWC tensor or ndarray; return HxW uint8."""
    if torch.is_tensor(img):
        x = img.detach().cpu().float()
        if x.ndim == 3 and x.shape[0] in (1, 3):
            x = x.mean(dim=0)
        x = x.numpy()
    else:
        x = np.asarray(img)
        if x.ndim == 3:
            x = x.mean(axis=-1 if x.shape[-1] in (1, 3) else 0)
    x = x.astype(np.float32)
    if x.max() <= 1.5:
        x = x * 255.0
    x = np.clip(x, 0, 255).astype(np.uint8)
    if x.shape != (224, 224):
        x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)
    return x


def patch_quality_map(img) -> np.ndarray:
    """Return 14x14 Gabor quality in [0, 1] (relative within the image)."""
    gray = _image_to_gray_u8(img)
    responses = []
    for kern in _KERNELS:
        resp = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kern)
        responses.append(np.abs(resp))
    energy = np.max(np.stack(responses, axis=0), axis=0)

    q = np.zeros((GRID, GRID), dtype=np.float32)
    for r in range(GRID):
        for c in range(GRID):
            block = energy[r * PATCH : (r + 1) * PATCH, c * PATCH : (c + 1) * PATCH]
            q[r, c] = float(block.mean())

    q_min, q_max = float(q.min()), float(q.max())
    if q_max - q_min < 1e-8:
        return np.ones_like(q) / N_PATCHES
    q = (q - q_min) / (q_max - q_min)
    # keep a floor so a weak patch is not fully zeroed
    q = 0.05 + 0.95 * q
    return q


def token_weights_from_image(img) -> torch.Tensor:
    """Weights for [CLS + 196 patches], shape [197], sum to 1."""
    q = patch_quality_map(img).reshape(-1)
    cls = float(q.mean())
    w = np.concatenate([[cls], q]).astype(np.float32)
    w = w / max(float(w.sum()), 1e-8)
    return torch.from_numpy(w)


def batch_token_weights(images: torch.Tensor) -> torch.Tensor:
    """images: [B, C, H, W] -> weights [B, 197]."""
    if images.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(images.shape)}")
    weights = [token_weights_from_image(images[i]) for i in range(images.shape[0])]
    return torch.stack(weights, dim=0)


def weighted_pool(tokens: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """tokens [B, T, D], weights [B, T] -> [B, D]."""
    if weights.ndim == 2:
        weights = weights.unsqueeze(-1)
    w = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return (tokens * w).sum(dim=1)
