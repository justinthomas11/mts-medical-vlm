"""
Grad-CAM over the frozen vision encoder's layer -2 patch tokens (DR-016).

The target layer is the patch-token output that LLaVA-Med feeds to its projector. Because the
encoder is frozen, Grad-CAM needs gradients only through the classification head:
    weights_k = mean_t d(logit_c) / d(A_{t,k})
    CAM_t     = ReLU( sum_k weights_k * A_{t,k} )
reshaped to the 24x24 patch grid.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(head: torch.nn.Module, tokens: torch.Tensor, class_idx: int, layer: str = "tokens") -> np.ndarray:
    """tokens: (T, D) patch tokens for one image (T = 576 for CLIP, 1369 for RAD-DINO). Returns a square
    (sqrt(T), sqrt(T)) CAM scaled to [0, 1].

    layer="tokens": target layer is the frozen encoder's patch tokens (DR-016, v1).
    layer="hidden": target layer is the head's per-token hidden activations (after LayerNorm-Linear-GELU,
    before mean-pooling). Because pooling is followed by a linear classifier, Grad-CAM there equals
    the class activation map of Zhou et al. (DR-029)."""
    head.eval()
    device = next(head.parameters()).device
    x = tokens.detach().to(device, torch.float32).unsqueeze(0)
    if layer == "tokens":
        a = x.requires_grad_(True)
        logit = head(a)[0, class_idx]
    elif layer == "hidden":
        a = head.token_mlp(x).detach().requires_grad_(True)
        logit = head.classifier(head.dropout(a.mean(dim=1)))[0, class_idx]
    else:
        raise ValueError(f"unknown Grad-CAM layer {layer!r}")
    (grad,) = torch.autograd.grad(logit, a)
    weights = grad[0].mean(dim=0)                      # (D,)
    cam = F.relu((a[0] * weights).sum(dim=1)).detach()  # (576,)
    grid = math.isqrt(cam.numel())
    if grid * grid != cam.numel():
        raise ValueError(f"{cam.numel()} tokens do not form a square grid")
    cam = cam.reshape(grid, grid).cpu().numpy()
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    """Bilinear upsample of a square CAM to (size, size)."""
    t = torch.as_tensor(cam, dtype=torch.float32)[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
