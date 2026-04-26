# src/train_lora.py
# Phase 2: LoRA Fine-Tuning of Stable Diffusion
# Optimized for RTX 4090 (25.8GB VRAM)
# Run: python -u src/train_lora.py

import os
import sys
import time
import json
import pathlib
import traceback

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torchvision.transforms as T

import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from PIL import Image
import open_clip

sys.stdout.reconfigure(line_buffering=True)

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_ID    = "runwayml/stable-diffusion-v1-5"
LORA_RANK   = 16
LORA_ALPHA  = 32
LR          = 3e-5
EPOCHS      = 3
RESUME_FROM = "checkpoints/lora_best"   # start from best checkpoint
BATCH_SIZE  = 4
GRAD_ACCUM  = 2
LAMBDA_CLIP = 0.1
SAVE_DIR    = "checkpoints"
LOG_PATH    = "checkpoints/training_log.csv"
CSV_PATH    = "data/metadata.csv"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs("figures", exist_ok=True)

# ── STEP 1: LOAD CSV FIRST (before any models) ────────────────────────────────
sys.stdout.write("Loading CSV...\n")
sys.stdout.flush()

df        = pd.read_csv(CSV_PATH)
train_df  = df[df["split"] == "train"].reset_index(drop=True)
test_df   = df[df["split"] == "test"].reset_index(drop=True)

sys.stdout.write(f"CSV loaded: {len(df)} total rows\n")
sys.stdout.write(f"  Train: {len(train_df)}\n")
sys.stdout.write(f"  Test : {len(test_df)}\n")
sys.stdout.flush()

# ── STEP 2: PRINT CONFIG ──────────────────────────────────────────────────────
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  Phase 2: LoRA Fine-Tuning\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.write(f"  Model      : {MODEL_ID}\n")
sys.stdout.write(f"  LoRA rank  : {LORA_RANK}\n")
sys.stdout.write(f"  Batch size : {BATCH_SIZE} x accum {GRAD_ACCUM} = {BATCH_SIZE*GRAD_ACCUM}\n")
sys.stdout.write(f"  LR         : {LR}\n")
sys.stdout.write(f"  Epochs     : {EPOCHS}\n")
sys.stdout.write(f"  Device     : {torch.cuda.get_device_name(0)}\n")
sys.stdout.write(f"  VRAM       : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.flush()

# ── STEP 3: DATASET CLASS ─────────────────────────────────────────────────────
class EditDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)
        self.tf   = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        row = self.data.iloc[i]

        src = Image.open(row["source"]).convert("RGB")

        edited = row.get("edited", None)
        if pd.notna(edited) and edited and os.path.exists(str(edited)):
            tgt = Image.open(str(edited)).convert("RGB")
        else:
            tgt = src

        prompt = str(row["target_prompt"]).replace("[", "").replace("]", "")

        return {
            "source": self.tf(src),
            "target": self.tf(tgt),
            "prompt": prompt
        }

# ── STEP 4: LOAD MODELS ───────────────────────────────────────────────────────
sys.stdout.write("\nLoading SD components...\n")
sys.stdout.flush()

vae       = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae").cuda()
sys.stdout.write("  VAE loaded\n"); sys.stdout.flush()

tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
sys.stdout.write("  Tokenizer loaded\n"); sys.stdout.flush()

text_enc  = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder").cuda()
sys.stdout.write("  Text encoder loaded\n"); sys.stdout.flush()

unet      = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet")
sys.stdout.write("  UNet loaded\n"); sys.stdout.flush()

scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
sys.stdout.write("  Scheduler loaded\n"); sys.stdout.flush()

vae.requires_grad_(False)
text_enc.requires_grad_(False)
vae.eval()
text_enc.eval()
sys.stdout.write("  VAE + text encoder frozen\n"); sys.stdout.flush()

# ── STEP 5: ATTACH LORA ───────────────────────────────────────────────────────
sys.stdout.write("\nAttaching LoRA to U-Net...\n"); sys.stdout.flush()

lora_config = LoraConfig(
    r              = LORA_RANK,
    lora_alpha     = LORA_ALPHA,
    target_modules = ["to_q", "to_v"],
    lora_dropout   = 0.05,
    bias           = "none"
)
from peft import PeftModel
unet = PeftModel.from_pretrained(unet, RESUME_FROM, is_trainable=True)
unet = unet.cuda()
unet.print_trainable_parameters()
sys.stdout.write(f"  Resumed from: {RESUME_FROM}\n")
sys.stdout.flush()

# ── STEP 6: LOAD CLIP ─────────────────────────────────────────────────────────
sys.stdout.write("\nLoading CLIP...\n"); sys.stdout.flush()

clip_model, _, clip_prep = open_clip.create_model_and_transforms("ViT-L-14")
clip_tok   = open_clip.get_tokenizer("ViT-L-14")
clip_model = clip_model.cuda().eval()
clip_model.requires_grad_(False)
sys.stdout.write("  CLIP loaded and frozen\n"); sys.stdout.flush()

# ── STEP 7: DATALOADER ────────────────────────────────────────────────────────
sys.stdout.write("\nBuilding dataloader...\n"); sys.stdout.flush()

dataset = EditDataset(train_df)
loader  = DataLoader(
    dataset,
    batch_size  = BATCH_SIZE,
    shuffle     = True,
    num_workers = 0,
    pin_memory  = False
)

sys.stdout.write(f"  Samples      : {len(dataset)}\n")
sys.stdout.write(f"  Steps/epoch  : {len(loader)}\n")
sys.stdout.write(f"  Total steps  : {len(loader) * EPOCHS}\n")
sys.stdout.flush()

# Test one batch
sys.stdout.write("  Testing first batch...\n"); sys.stdout.flush()
test_batch = next(iter(loader))
sys.stdout.write(f"  Source shape : {test_batch['source'].shape}\n")
sys.stdout.write(f"  Target shape : {test_batch['target'].shape}\n")
sys.stdout.write(f"  Prompt sample: {test_batch['prompt'][0][:50]}\n")
sys.stdout.write("  Dataloader OK\n"); sys.stdout.flush()

# ── STEP 8: OPTIMIZER ─────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(
    unet.parameters(),
    lr           = LR,
    weight_decay = 1e-2,
    eps          = 1e-8
)
lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max = EPOCHS * len(loader) // GRAD_ACCUM
)
scaler = torch.cuda.amp.GradScaler()

# ── STEP 9: TRAINING LOOP ─────────────────────────────────────────────────────
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  Starting Training\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

log       = []
best_loss = float("inf")
total_start = time.time()

for epoch in range(EPOCHS):
    unet.train()
    e_loss = e_den = e_clip = 0.0
    n      = 0
    e_start = time.time()
    optimizer.zero_grad()

    for step, batch in enumerate(loader):

        with torch.cuda.amp.autocast():

            # 1. Encode target image to latent
            with torch.no_grad():
                z0 = vae.encode(
                    batch["target"].cuda()
                ).latent_dist.sample() * 0.18215

            # 2. Add noise at random timestep
            t   = torch.randint(0, 1000, (z0.shape[0],), device="cuda").long()
            eps = torch.randn_like(z0)
            zt  = scheduler.add_noise(z0, eps, t)

            # 3. Encode text prompt
            with torch.no_grad():
                toks = tokenizer(
                    list(batch["prompt"]),
                    padding        = "max_length",
                    max_length     = 77,
                    truncation     = True,
                    return_tensors = "pt"
                ).to("cuda")
                enc = text_enc(**toks).last_hidden_state

            # 4. Predict noise with LoRA U-Net
            pred_eps = unet(zt, t, enc).sample

            # 5. Denoising loss
            L_denoise = torch.nn.functional.mse_loss(pred_eps, eps)

            # 6. CLIP loss on first sample only
            with torch.no_grad():
                a_t   = scheduler.alphas_cumprod[t[0].item()].sqrt()
                s_t   = (1 - scheduler.alphas_cumprod[t[0].item()]).sqrt()
                z0p   = (zt[0:1] - s_t * pred_eps[0:1]) / (a_t + 1e-8)
                xp    = vae.decode(z0p / 0.18215).sample.clamp(-1, 1)
                xp_01 = (xp + 1) / 2

            # Convert tensor to PIL for clip_prep then back to tensor
            from torchvision.transforms.functional import to_pil_image
            xp_pil = to_pil_image(xp_01[0].clamp(0, 1).cpu())
            c_img  = clip_model.encode_image(clip_prep(xp_pil).unsqueeze(0).cuda())
            with torch.no_grad():
                c_txt = clip_model.encode_text(
                    clip_tok([batch["prompt"][0]]).cuda()
                )
            L_clip = 1 - torch.nn.functional.cosine_similarity(
                c_img, c_txt
            ).mean()

            # 7. Combined loss
            loss = (L_denoise + LAMBDA_CLIP * L_clip) / GRAD_ACCUM

        # Backward
        scaler.scale(loss).backward()

        e_loss += loss.item() * GRAD_ACCUM
        e_den  += L_denoise.item()
        e_clip += L_clip.item()
        n      += 1

        # Optimizer step every GRAD_ACCUM steps
        if (step + 1) % GRAD_ACCUM == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            lr_sched.step()
            optimizer.zero_grad()

        # Print progress every 25 steps
        if (step + 1) % 25 == 0:
            elapsed = time.time() - e_start
            eta     = (elapsed / (step + 1)) * (len(loader) - step - 1)
            sys.stdout.write(
                f"  Ep {epoch+1}/{EPOCHS} "
                f"Step {step+1}/{len(loader)} | "
                f"L={e_loss/n:.4f} | "
                f"L_dn={e_den/n:.4f} | "
                f"L_clip={e_clip/n:.4f} | "
                f"ETA {eta/60:.1f}m\n"
            )
            sys.stdout.flush()

    # ── End of epoch ──────────────────────────────────────────────────────────
    avg_loss = e_loss / n
    avg_den  = e_den  / n
    avg_clip = e_clip / n
    e_time   = time.time() - e_start

    sys.stdout.write(f"\n{'='*55}\n")
    sys.stdout.write(f"  Epoch {epoch+1}/{EPOCHS} complete\n")
    sys.stdout.write(f"  L_total   = {avg_loss:.4f}\n")
    sys.stdout.write(f"  L_denoise = {avg_den:.4f}\n")
    sys.stdout.write(f"  L_clip    = {avg_clip:.4f}\n")
    sys.stdout.write(f"  Time      : {e_time/60:.1f} min\n")
    sys.stdout.write(f"{'='*55}\n\n")
    sys.stdout.flush()

    # Save checkpoint
    ckpt = os.path.join(SAVE_DIR, f"lora_finetune_epoch{epoch+1}")
    unet.save_pretrained(ckpt)
    sys.stdout.write(f"  Saved: {ckpt}\n"); sys.stdout.flush()

    # Save best
    if avg_loss < best_loss:
        best_loss = avg_loss
        unet.save_pretrained(os.path.join(SAVE_DIR, "lora_best"))
        sys.stdout.write(f"  Best model updated (loss={best_loss:.4f})\n")
        sys.stdout.flush()

    log.append({
        "epoch"    : epoch + 1,
        "loss"     : avg_loss,
        "l_denoise": avg_den,
        "l_clip"   : avg_clip,
        "time_min" : e_time / 60
    })

# ── STEP 10: SAVE LOG + PLOT ──────────────────────────────────────────────────
log_df = pd.DataFrame(log)
log_df.to_csv(LOG_PATH, index=False)

sys.stdout.write("\nTraining log:\n")
sys.stdout.write(log_df.to_string(index=False) + "\n")
sys.stdout.flush()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(log_df["epoch"], log_df["loss"],      "b-o", label="L_total",    linewidth=2)
axes[0].plot(log_df["epoch"], log_df["l_denoise"], "g--o", label="L_denoise", linewidth=1.5)
axes[0].plot(log_df["epoch"], log_df["l_clip"],    "r--o", label="L_clip",    linewidth=1.5)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_title("Training Loss Curve")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(log_df["epoch"])

axes[1].bar(log_df["epoch"], log_df["time_min"], color="steelblue", alpha=0.7)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Minutes")
axes[1].set_title("Time per Epoch")
axes[1].grid(True, alpha=0.3, axis="y")
axes[1].set_xticks(log_df["epoch"])

plt.suptitle("Phase 2: LoRA Training — RTX 4090", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/training_loss.png", dpi=150, bbox_inches="tight")
sys.stdout.write("Loss curve saved: figures/training_loss.png\n")

total_time = (time.time() - total_start) / 60
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  Phase 2 COMPLETE\n")
sys.stdout.write(f"  Best loss      : {best_loss:.4f}\n")
sys.stdout.write(f"  Total time     : {total_time:.1f} minutes\n")
sys.stdout.write(f"  Best checkpoint: checkpoints/lora_best/\n")
sys.stdout.write(f"  Loss curve     : figures/training_loss.png\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.flush()