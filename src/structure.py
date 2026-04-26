# src/structure.py
# Phase 3: Structure Preservation Module
# Three mechanisms to prevent background drift during editing

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
import sys

sys.stdout.reconfigure(line_buffering=True)

# ── MECHANISM A: Attention Feature Injection ──────────────────────────────────
# Saves K,V attention maps during DDIM inversion
# Injects them back during inference to preserve spatial layout

saved_attentions = {}

def make_save_hook(name):
    def hook(module, inp, out):
        saved_attentions[name] = out.detach().clone()
    return hook

def make_inject_hook(name):
    def hook(module, inp, out):
        if name in saved_attentions:
            return saved_attentions[name]
        return out
    return hook

def register_save_hooks(unet):
    handles = []
    for name, mod in unet.named_modules():
        if "attn1" in name and hasattr(mod, "to_v"):
            h = mod.register_forward_hook(make_save_hook(name))
            handles.append(h)
    sys.stdout.write(f"  Registered {len(handles)} save hooks\n")
    sys.stdout.flush()
    return handles

def register_inject_hooks(unet):
    handles = []
    for name, mod in unet.named_modules():
        if "attn1" in name and hasattr(mod, "to_v"):
            h = mod.register_forward_hook(make_inject_hook(name))
            handles.append(h)
    sys.stdout.write(f"  Registered {len(handles)} inject hooks\n")
    sys.stdout.flush()
    return handles

def clear_hooks(handles):
    for h in handles:
        h.remove()
    saved_attentions.clear()

# ── MECHANISM B: Masked LPIPS/SSIM Loss ──────────────────────────────────────
# Penalizes background drift using perceptual loss on non-edit region

def get_background_mask(mask_str, size=512):
    """
    Convert PIE-Bench run-length encoded mask string to background mask tensor.
    Background mask = 1 where we want to PRESERVE (non-edit region)
    Edit mask = 1 where editing should happen
    Returns background mask as float tensor [1, 1, H, W]
    """
    if mask_str is None or (isinstance(mask_str, float) and np.isnan(mask_str)):
        # No mask available — use full image as background (no masking)
        return torch.ones(1, 1, size, size)

    try:
        # PIE-Bench mask is run-length encoded: "start length start length ..."
        mask_str = str(mask_str).strip()
        values   = list(map(int, mask_str.split()))
        mask_flat = np.zeros(size * size, dtype=np.float32)

        for i in range(0, len(values), 2):
            start  = values[i]
            length = values[i + 1]
            mask_flat[start:start + length] = 1.0

        # edit_mask = 1 where editing happens
        edit_mask = mask_flat.reshape(size, size)
        # background_mask = inverse of edit mask
        bg_mask   = 1.0 - edit_mask
        return torch.tensor(bg_mask).unsqueeze(0).unsqueeze(0).float()

    except Exception:
        # If parsing fails, return full background mask
        return torch.ones(1, 1, size, size)


def masked_structure_loss(x_pred, x_source, bg_mask):
    """
    Compute perceptual structure loss on background region only.
    x_pred, x_source: tensors [1, 3, H, W] in range [0, 1]
    bg_mask: tensor [1, 1, H, W] with 1=background, 0=edit region
    Returns scalar loss
    """
    mask  = bg_mask.to(x_pred.device)
    pred_bg = x_pred  * mask
    src_bg  = x_source * mask

    # L1 loss on background — simple and effective
    L_bg = torch.nn.functional.l1_loss(pred_bg, src_bg)

    return L_bg


# ── MECHANISM C: Cosine Schedules ─────────────────────────────────────────────
# Controls CLIP guidance strength and structure constraint over timesteps

import math

def cosine_schedule(step, n_steps, val_min, val_max):
    """
    Cosine schedule from val_min to val_max over n_steps.
    step=0 → val_min, step=n_steps → val_max
    """
    if n_steps <= 1:
        return val_max
    progress = step / (n_steps - 1)
    return val_min + (val_max - val_min) * (1 - math.cos(math.pi * progress)) / 2


def structure_schedule(step, n_steps, lam_max=0.8, lam_min=0.05):
    """
    Structure constraint weight — HIGH early (preserve layout), LOW late (allow editing)
    Opposite of cosine_schedule direction
    """
    if n_steps <= 1:
        return lam_min
    progress = step / (n_steps - 1)
    return lam_max - (lam_max - lam_min) * (1 - math.cos(math.pi * progress)) / 2