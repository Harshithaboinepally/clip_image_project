# src/inference.py
# Phase 3: CLIP-Guided Inference with Structure Preservation
# Runs on 200 PIE-Bench test images using fine-tuned LoRA model
# Run: python -u src/inference.py

import os
import sys
import time
import math
import pandas as pd
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from diffusers import DDIMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from peft import PeftModel
import open_clip

sys.stdout.reconfigure(line_buffering=True)

# Import structure module
from structure import (
    register_save_hooks,
    register_inject_hooks,
    clear_hooks,
    get_background_mask,
    masked_structure_loss,
    cosine_schedule,
    structure_schedule
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_ID   = "runwayml/stable-diffusion-v1-5"
LORA_CKPT  = "checkpoints/lora_best"
CSV_PATH   = "data/metadata.csv"
OUT_DIR    = "results/ours"
STEPS      = 50           # DDIM denoising steps
T_START    = 0.6          # noise strength (0=no edit, 1=full regenerate)
ETA_MAX    = 0.3          # max CLIP guidance weight
LAM_MAX    = 0.8          # max structure constraint weight
LAM_MIN    = 0.05         # min structure constraint weight
USE_ATTN   = True         # Mechanism A: attention injection
USE_STRUCT = True         # Mechanism B: masked structure loss
STRUCT_W   = 0.5          # weight of structure loss in gradient update

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("results/sanity", exist_ok=True)

sys.stdout.write("="*55 + "\n")
sys.stdout.write("  Phase 3: CLIP-Guided Inference\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.write(f"  LoRA checkpoint : {LORA_CKPT}\n")
sys.stdout.write(f"  DDIM steps      : {STEPS}\n")
sys.stdout.write(f"  t_start         : {T_START}\n")
sys.stdout.write(f"  eta_max (CLIP)  : {ETA_MAX}\n")
sys.stdout.write(f"  lambda (struct) : {LAM_MAX} → {LAM_MIN}\n")
sys.stdout.write(f"  Attn injection  : {USE_ATTN}\n")
sys.stdout.write(f"  Struct loss     : {USE_STRUCT}\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

# ── LOAD CSV ──────────────────────────────────────────────────────────────────
df   = pd.read_csv(CSV_PATH)
test = df[df["split"] == "test"].reset_index(drop=True)
sys.stdout.write(f"Test images: {len(test)}\n\n")
sys.stdout.flush()

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
sys.stdout.write("Loading models...\n"); sys.stdout.flush()

vae       = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae").cuda().half()
tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
text_enc  = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").cuda().half()

# Load base UNet then attach LoRA
base_unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet")
unet      = PeftModel.from_pretrained(base_unet, LORA_CKPT)
unet      = unet.cuda().half()
unet.eval()

# DDIM scheduler
scheduler = DDIMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
scheduler.set_timesteps(STEPS)

# CLIP
clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-L-14")
clip_tok   = open_clip.get_tokenizer("ViT-L-14")
clip_model = clip_model.cuda().eval()

vae.eval()
text_enc.eval()
sys.stdout.write("  All models loaded\n\n"); sys.stdout.flush()

# ── HELPER: encode prompt ─────────────────────────────────────────────────────
def encode_prompt(prompt_text):
    toks = tokenizer(
        prompt_text,
        padding        = "max_length",
        max_length     = 77,
        truncation     = True,
        return_tensors = "pt"
    ).to("cuda")
    with torch.no_grad():
        enc = text_enc(**toks).last_hidden_state
    return enc

def encode_null():
    return encode_prompt("")

# ── MAIN INFERENCE FUNCTION ───────────────────────────────────────────────────
to_tensor = T.Compose([
    T.Resize((512, 512)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def run_inference(source_path, target_prompt, save_path, mask_str=None):
    """
    Run CLIP-guided inference on one image.
    Steps 1-6 of the guided denoising loop.
    """

    # Load source image
    src_pil = Image.open(source_path).convert("RGB").resize((512, 512))
    src_t   = to_tensor(src_pil).unsqueeze(0).cuda().half()

    # Clean prompt
    clean_prompt = target_prompt.replace("[", "").replace("]", "")

    # Encode to latent z0
    with torch.no_grad():
        z0 = vae.encode(src_t).latent_dist.sample() * 0.18215

    # ── STEP 1: DDIM Inversion ─────────────────────────────────────────────
    # Encode source image forward through diffusion
    # Save intermediate latents for structure constraint
    null_enc   = encode_null()
    src_latents = {}  # timestep → latent

    if USE_ATTN:
        save_handles = register_save_hooks(unet)

    zt = z0.clone()
    inversion_ts = scheduler.timesteps.flip(0)  # forward: t=0 to t=T

    with torch.no_grad():
        for t in inversion_ts:
            pred = unet(zt, t, null_enc).sample
            # DDIM forward step
            alpha = scheduler.alphas_cumprod[int(t)]
            alpha_prev = scheduler.alphas_cumprod[
                max(int(t) - scheduler.config.num_train_timesteps // STEPS, 0)
            ]
            sigma = ((1 - alpha_prev) / (1 - alpha)).sqrt() * (1 - alpha / alpha_prev).sqrt()
            zt = alpha_prev.sqrt() * (zt - (1 - alpha).sqrt() * pred) / alpha.sqrt() \
                 + (1 - alpha_prev - sigma**2).clamp(min=0).sqrt() * pred \
                 + sigma * torch.randn_like(zt)
            src_latents[int(t)] = zt.clone()

    if USE_ATTN:
        clear_hooks(save_handles)

    # ── STEPS 2-6: Guided Denoising Loop ──────────────────────────────────
    # Encode target prompt
    txt_enc = encode_prompt(clean_prompt)
    txt_emb = clip_model.encode_text(clip_tok([clean_prompt]).cuda()).float()

    # Start from t_start noise level
    start_idx = int(STEPS * (1 - T_START))
    active_ts  = scheduler.timesteps[start_idx:]
    n_steps    = len(active_ts)

    # Get starting latent
    closest_t = min(src_latents.keys(),
                    key=lambda k: abs(k - int(active_ts[0])))
    zt = src_latents[closest_t].clone()

    # Source image tensor for structure loss
    src_01 = (src_t.float() + 1) / 2  # [0,1]

    # Background mask for structure loss
    bg_mask = get_background_mask(mask_str, size=512)

    if USE_ATTN:
        inject_handles = register_inject_hooks(unet)

    for step_idx, t in enumerate(active_ts):
        eta = cosine_schedule(step_idx, n_steps, 0.02, ETA_MAX)
        lam = structure_schedule(step_idx, n_steps, LAM_MAX, LAM_MIN)

        # ── STEP 2: LoRA U-Net Denoise ────────────────────────────────────
        zt_g     = zt.float().requires_grad_(True)
        pred_eps = unet(zt_g.half(), t, txt_enc).sample.float()

        # ── STEP 3: Predict clean image + compute L_CLIP ──────────────────
        alpha_t = scheduler.alphas_cumprod[int(t)].float()
        sigma_t = (1 - alpha_t).sqrt()
        alpha_t = alpha_t.sqrt()

        z0_pred = (zt_g - sigma_t * pred_eps) / (alpha_t + 1e-8)
        x_pred  = vae.decode(z0_pred.half() / 0.18215).sample.float().clamp(-1, 1)
        x_pred_01 = (x_pred + 1) / 2

        # CLIP image embedding
        x_pil   = TF.to_pil_image(x_pred_01[0].clamp(0, 1).cpu())
        img_emb = clip_model.encode_image(clip_prep(x_pil).unsqueeze(0).cuda())
        L_clip  = 1 - torch.nn.functional.cosine_similarity(
            img_emb.float(), txt_emb
        ).mean()

        # Structure loss on background
        if USE_STRUCT:
            L_struct = masked_structure_loss(x_pred_01, src_01, bg_mask)
            L_total  = L_clip + STRUCT_W * L_struct
        else:
            L_total  = L_clip

        # ── STEP 4: Gradient step ─────────────────────────────────────────
        grad = torch.autograd.grad(L_total, zt_g)[0]

        with torch.no_grad():
            zt = (zt_g - eta * grad).half().detach()

        # ── STEP 5: Structure constraint (pull toward source) ─────────────
        z_src = src_latents.get(
            min(src_latents.keys(), key=lambda k: abs(k - int(t))),
            zt
        )
        zt = zt + lam * (z_src - zt)

        # ── STEP 6: DDIM reverse step ─────────────────────────────────────
        with torch.no_grad():
            pred2 = unet(zt, t, txt_enc).sample
            zt    = scheduler.step(pred2, t, zt).prev_sample

    if USE_ATTN:
        clear_hooks(inject_handles)

    # Decode final latent
    with torch.no_grad():
        out = vae.decode(zt / 0.18215).sample.clamp(-1, 1)

    out_img = TF.to_pil_image(((out[0] + 1) / 2).clamp(0, 1).cpu())
    out_img.save(save_path)
    return out_img


# ── SANITY CHECK: run 5 images first ─────────────────────────────────────────
sys.stdout.write("Running sanity check on 5 images...\n")
sys.stdout.flush()

for i in range(5):
    row      = test.iloc[i]
    out_path = f"results/sanity/{i:04d}.png"
    t_start  = time.time()

    try:
        run_inference(
            source_path   = row["source"],
            target_prompt = row["target_prompt"],
            save_path     = out_path,
            mask_str      = row.get("mask", None)
        )
        elapsed = time.time() - t_start
        sys.stdout.write(
            f"  [{i}] OK ({elapsed:.1f}s) | "
            f"{row['edit_type']} | "
            f"{row['target_prompt'][:50]}\n"
        )
    except Exception as e:
        sys.stdout.write(f"  [{i}] ERROR: {e}\n")
        import traceback
        traceback.print_exc()

    sys.stdout.flush()

sys.stdout.write("\nSanity check done. Check results/sanity/ visually.\n")
sys.stdout.write("If edits look correct, proceeding to full 200-image run...\n\n")
sys.stdout.flush()

# ── FULL RUN: all 200 test images ────────────────────────────────────────────
sys.stdout.write("="*55 + "\n")
sys.stdout.write("  Running full inference on 200 test images\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

errors = []
start  = time.time()

for i, row in test.iterrows():
    save_path = f"{OUT_DIR}/{i:04d}.png"

    if os.path.exists(save_path):
        continue  # resume-safe

    try:
        run_inference(
            source_path   = row["source"],
            target_prompt = row["target_prompt"],
            save_path     = save_path,
            mask_str      = row.get("mask", None)
        )
    except Exception as e:
        errors.append({"idx": i, "error": str(e)})
        sys.stdout.write(f"  ERROR idx={i}: {e}\n")
        sys.stdout.flush()
        continue

    if (i + 1) % 10 == 0:
        elapsed   = time.time() - start
        done      = i + 1
        per_img   = elapsed / done
        remaining = per_img * (len(test) - done)
        sys.stdout.write(
            f"  {done}/200 | "
            f"{elapsed/60:.1f}m elapsed | "
            f"~{remaining/60:.1f}m left\n"
        )
        sys.stdout.flush()

done = len([f for f in os.listdir(OUT_DIR) if f.endswith(".png")])
sys.stdout.write(f"\nPhase 3 COMPLETE: {done}/200 images saved to {OUT_DIR}/\n")
if errors:
    sys.stdout.write(f"Errors: {len(errors)}\n")
    for e in errors[:5]:
        sys.stdout.write(f"  idx={e['idx']}: {e['error']}\n")
sys.stdout.flush()

sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  Next: run src/evaluate.py for Phase 4\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.flush()