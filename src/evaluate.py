# src/evaluate.py
# Phase 4: Evaluate all 9 metrics on baseline vs ours
# Run: python -u src/evaluate.py
# No GPU needed for most metrics

import os
import sys
import pandas as pd
import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import torchvision.transforms.functional as TF

sys.stdout.reconfigure(line_buffering=True)

# ── INSTALL CHECK ─────────────────────────────────────────────────────────────
try:
    import lpips
except ImportError:
    os.system("pip install lpips -q")
    import lpips

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    os.system("pip install scikit-image -q")
    from skimage.metrics import structural_similarity as ssim

try:
    import open_clip
except ImportError:
    os.system("pip install open-clip-torch -q")
    import open_clip

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH     = "data/metadata.csv"
BASELINE_DIR = "results/baseline"
OURS_DIR     = "results/ours"
METRICS_DIR  = "results/metrics"
FIGURES_DIR  = "figures"

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

sys.stdout.write("="*55 + "\n")
sys.stdout.write("  Phase 4: Evaluation\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
df   = pd.read_csv(CSV_PATH)
test = df[df["split"] == "test"].reset_index(drop=True)
sys.stdout.write(f"Test images: {len(test)}\n\n")
sys.stdout.flush()

# ── LOAD METRIC MODELS ────────────────────────────────────────────────────────
sys.stdout.write("Loading metric models...\n")
sys.stdout.flush()

# LPIPS
device    = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn  = lpips.LPIPS(net="vgg").to(device)
sys.stdout.write(f"  LPIPS loaded on {device}\n")
sys.stdout.flush()

# CLIP
clip_model, _, clip_prep = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="openai"
)
clip_tok   = open_clip.get_tokenizer("ViT-L-14")
clip_model = clip_model.to(device).eval()
sys.stdout.write(f"  CLIP loaded on {device}\n")
sys.stdout.flush()

to_tensor = T.ToTensor()

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def load_img(path, size=512):
    """Load image as PIL, resize to 512x512"""
    return Image.open(path).convert("RGB").resize((size, size))

def pil_to_tensor(img):
    """PIL → tensor [1,3,H,W] in range [-1,1]"""
    t = to_tensor(img)  # [3,H,W] in [0,1]
    return t.unsqueeze(0) * 2 - 1  # → [-1,1]

def pil_to_01(img):
    """PIL → tensor [1,3,H,W] in range [0,1]"""
    return to_tensor(img).unsqueeze(0)

def get_bg_mask(mask_str, size=512):
    """
    Parse PIE-Bench run-length encoded mask.
    Returns background mask [1,1,H,W]: 1=background, 0=edit region
    """
    if mask_str is None or (isinstance(mask_str, float) and np.isnan(mask_str)):
        return torch.ones(1, 1, size, size)
    try:
        values    = list(map(int, str(mask_str).strip().split()))
        mask_flat = np.zeros(size * size, dtype=np.float32)
        for i in range(0, len(values), 2):
            start  = values[i]
            length = values[i + 1]
            if start + length <= size * size:
                mask_flat[start:start + length] = 1.0
        edit_mask = mask_flat.reshape(size, size)
        bg_mask   = 1.0 - edit_mask
        return torch.tensor(bg_mask).unsqueeze(0).unsqueeze(0).float()
    except Exception:
        return torch.ones(1, 1, size, size)

def normalize(emb):
    """L2 normalize embedding — required for correct cosine similarity"""
    return emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)

def compute_clip_score(out_pil, prompt):
    """CLIPScore: cosine similarity between image and text"""
    clean = prompt.replace("[", "").replace("]", "")
    with torch.no_grad():
        img_emb = normalize(clip_model.encode_image(
            clip_prep(out_pil).unsqueeze(0).to(device)
        ).float())
        txt_emb = normalize(clip_model.encode_text(
            clip_tok([clean]).to(device)
        ).float())
        score = (img_emb * txt_emb).sum(dim=-1).item()
    return score

def compute_clip_dir_sim(src_pil, out_pil, src_prompt, tgt_prompt):
    """CLIP Directional Similarity"""
    src_clean = src_prompt.replace("[", "").replace("]", "")
    tgt_clean = tgt_prompt.replace("[", "").replace("]", "")
    with torch.no_grad():
        s_img = normalize(clip_model.encode_image(
            clip_prep(src_pil).unsqueeze(0).to(device)).float())
        o_img = normalize(clip_model.encode_image(
            clip_prep(out_pil).unsqueeze(0).to(device)).float())
        s_txt = normalize(clip_model.encode_text(
            clip_tok([src_clean]).to(device)).float())
        t_txt = normalize(clip_model.encode_text(
            clip_tok([tgt_clean]).to(device)).float())

        delta_img = normalize(o_img - s_img)
        delta_txt = normalize(t_txt - s_txt)
        score = (delta_img * delta_txt).sum(dim=-1).item()
    return score

def compute_masked_lpips(out_pil, src_pil, bg_mask):
    """Masked LPIPS on background region only"""
    out_t = pil_to_tensor(out_pil).to(device)
    src_t = pil_to_tensor(src_pil).to(device)
    mask  = bg_mask.to(device)
    with torch.no_grad():
        score = lpips_fn(out_t * mask, src_t * mask).item()
    return score

def compute_masked_ssim(out_pil, src_pil, bg_mask):
    """Masked SSIM on background region only"""
    out_np  = np.array(out_pil).astype(np.float32) / 255.0
    src_np  = np.array(src_pil).astype(np.float32) / 255.0
    mask_np = bg_mask[0, 0].numpy()

    # Apply mask to both images
    out_bg  = out_np * mask_np[:, :, np.newaxis]
    src_bg  = src_np * mask_np[:, :, np.newaxis]

    score = ssim(
        out_bg, src_bg,
        channel_axis = 2,
        data_range   = 1.0
    )
    return score

def compute_edge_similarity(out_pil, src_pil):
    """Edge map similarity using Canny edges"""
    out_gray = cv2.cvtColor(np.array(out_pil), cv2.COLOR_RGB2GRAY)
    src_gray = cv2.cvtColor(np.array(src_pil), cv2.COLOR_RGB2GRAY)
    out_edge = cv2.Canny(out_gray, 100, 200)
    src_edge = cv2.Canny(src_gray, 100, 200)
    score    = (out_edge == src_edge).mean()
    return float(score)

def compute_psnr(out_pil, src_pil):
    """PSNR between output and source"""
    out_np = np.array(out_pil).astype(np.float32)
    src_np = np.array(src_pil).astype(np.float32)
    mse    = np.mean((out_np - src_np) ** 2)
    if mse == 0:
        return 100.0
    return float(10 * np.log10(255.0 ** 2 / mse))

# ── EVALUATE ONE METHOD ───────────────────────────────────────────────────────
def evaluate_method(result_dir, method_name):
    sys.stdout.write(f"\nEvaluating: {method_name}\n")
    sys.stdout.write("-" * 40 + "\n")
    sys.stdout.flush()

    records = []

    for i, row in tqdm(test.iterrows(), total=len(test), desc=method_name):
        out_path = os.path.join(result_dir, f"{i:04d}.png")
        src_path = row["source"]

        if not os.path.exists(out_path):
            sys.stdout.write(f"  Missing: {out_path}\n")
            sys.stdout.flush()
            continue

        try:
            src_pil = load_img(src_path)
            out_pil = load_img(out_path)
            bg_mask = get_bg_mask(row.get("mask", None))

            clip_score  = compute_clip_score(out_pil, row["target_prompt"])
            clip_dir    = compute_clip_dir_sim(
                src_pil, out_pil,
                row["source_prompt"], row["target_prompt"]
            )
            m_lpips     = compute_masked_lpips(out_pil, src_pil, bg_mask)
            m_ssim      = compute_masked_ssim(out_pil, src_pil, bg_mask)
            edge_sim    = compute_edge_similarity(out_pil, src_pil)
            psnr        = compute_psnr(out_pil, src_pil)

            records.append({
                "idx":          i,
                "edit_type":    row["edit_type"],
                "clip_score":   clip_score,
                "clip_dir_sim": clip_dir,
                "masked_lpips": m_lpips,
                "masked_ssim":  m_ssim,
                "edge_sim":     edge_sim,
                "psnr":         psnr,
                "method":       method_name
            })

        except Exception as e:
            sys.stdout.write(f"  Error at {i}: {e}\n")
            sys.stdout.flush()

    df_out = pd.DataFrame(records)
    save_path = os.path.join(METRICS_DIR, f"{method_name}_metrics.csv")
    df_out.to_csv(save_path, index=False)
    sys.stdout.write(f"  Saved: {save_path}\n")
    sys.stdout.flush()

    # Print averages
    num_cols = ["clip_score","clip_dir_sim","masked_lpips","masked_ssim","edge_sim","psnr"]
    avgs     = df_out[num_cols].mean()
    sys.stdout.write(f"\n  {method_name} AVERAGES:\n")
    for col, val in avgs.items():
        sys.stdout.write(f"    {col:20s}: {val:.4f}\n")
    sys.stdout.flush()

    return df_out, avgs

# ── RUN EVALUATION ────────────────────────────────────────────────────────────
# Resume from saved CSVs if they exist
baseline_csv = os.path.join(METRICS_DIR, "baseline_metrics.csv")
ours_csv     = os.path.join(METRICS_DIR, "ours_metrics.csv")

if os.path.exists(baseline_csv):
    sys.stdout.write("Loading cached baseline metrics...\n")
    baseline_df   = pd.read_csv(baseline_csv)
    num_cols      = ["clip_score","clip_dir_sim","masked_lpips","masked_ssim","edge_sim","psnr"]
    baseline_avgs = baseline_df[num_cols].mean()
    sys.stdout.write(f"  Loaded {len(baseline_df)} rows\n\n")
    sys.stdout.flush()
else:
    baseline_df, baseline_avgs = evaluate_method(BASELINE_DIR, "baseline")

if os.path.exists(ours_csv):
    sys.stdout.write("Loading cached ours metrics...\n")
    ours_df   = pd.read_csv(ours_csv)
    ours_avgs = ours_df[num_cols].mean()
    sys.stdout.write(f"  Loaded {len(ours_df)} rows\n\n")
    sys.stdout.flush()
else:
    ours_df, ours_avgs = evaluate_method(OURS_DIR, "ours")

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  RESULTS SUMMARY\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

metrics_info = {
    "clip_score":   ("CLIPScore",        "↑", "Semantic Alignment"),
    "clip_dir_sim": ("CLIP Dir. Sim.",   "↑", "Semantic Alignment"),
    "masked_lpips": ("Masked LPIPS",     "↓", "Structure Preservation"),
    "masked_ssim":  ("Masked SSIM",      "↑", "Structure Preservation"),
    "edge_sim":     ("Edge Similarity",  "↑", "Structure Preservation"),
    "psnr":         ("PSNR",             "↑", "Structure Preservation"),
}

summary_rows = []
sys.stdout.write(f"{'Metric':<22} {'Direction':<6} {'Baseline':>10} {'Ours':>10} {'Winner':>10} {'Goal'}\n")
sys.stdout.write("-" * 80 + "\n")

for key, (label, direction, goal) in metrics_info.items():
    b_val = baseline_avgs[key]
    o_val = ours_avgs[key]

    if direction == "↑":
        winner = "OURS" if o_val > b_val else "Baseline"
    else:
        winner = "OURS" if o_val < b_val else "Baseline"

    sys.stdout.write(
        f"{label:<22} {direction:<6} {b_val:>10.4f} {o_val:>10.4f} "
        f"{'★ OURS' if winner=='OURS' else 'Baseline':>10}  {goal}\n"
    )
    sys.stdout.flush()

    summary_rows.append({
        "metric":    label,
        "direction": direction,
        "baseline":  b_val,
        "ours":      o_val,
        "winner":    winner,
        "goal":      goal
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(METRICS_DIR, "summary_table.csv"), index=False)
sys.stdout.write("\nSaved: results/metrics/summary_table.csv\n")
sys.stdout.flush()

# ── PER EDIT TYPE BREAKDOWN ───────────────────────────────────────────────────
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  PER EDIT TYPE BREAKDOWN\n")
sys.stdout.write("="*55 + "\n\n")
sys.stdout.flush()

combined = pd.concat([baseline_df, ours_df])
for edit_type in sorted(test["edit_type"].unique()):
    b = baseline_df[baseline_df["edit_type"] == edit_type]["clip_score"].mean()
    o = ours_df[ours_df["edit_type"] == edit_type]["clip_score"].mean()
    n = len(baseline_df[baseline_df["edit_type"] == edit_type])
    sys.stdout.write(
        f"  {edit_type:<35} n={n:<4} "
        f"Baseline={b:.4f}  Ours={o:.4f}  "
        f"{'★' if o > b else ' '}\n"
    )
sys.stdout.flush()

# ── PLOTS ─────────────────────────────────────────────────────────────────────
sys.stdout.write("\nGenerating figures...\n")
sys.stdout.flush()

# Plot 1: Main results bar chart
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

plot_metrics = [
    ("clip_score",   "CLIPScore ↑",       True),
    ("clip_dir_sim", "CLIP Dir Sim ↑",    True),
    ("masked_lpips", "Masked LPIPS ↓",    False),
    ("masked_ssim",  "Masked SSIM ↑",     True),
    ("edge_sim",     "Edge Similarity ↑", True),
    ("psnr",         "PSNR ↑",            True),
]

for ax, (metric, label, higher_better) in zip(axes, plot_metrics):
    b_val = baseline_avgs[metric]
    o_val = ours_avgs[metric]

    bars  = ax.bar(
        ["SD Baseline", "Ours (LoRA+CLIP)"],
        [b_val, o_val],
        color = ["#E74C3C", "#27AE60"],
        alpha = 0.85,
        width = 0.5
    )
    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, val in zip(bars, [b_val, o_val]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    # Highlight winner
    winner_idx = 1 if (higher_better and o_val > b_val) or \
                      (not higher_better and o_val < b_val) else 0
    bars[winner_idx].set_edgecolor("gold")
    bars[winner_idx].set_linewidth(3)

plt.suptitle(
    "Phase 4 Results: SD Baseline vs Ours (LoRA + CLIP + Structure)",
    fontsize=14, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "results_comparison.png"),
            dpi=150, bbox_inches="tight")
sys.stdout.write("  Saved: figures/results_comparison.png\n")
sys.stdout.flush()

# Plot 2: Pareto Frontier
fig2, ax2 = plt.subplots(1, 1, figsize=(8, 6))

ax2.scatter(
    baseline_avgs["clip_score"],
    baseline_avgs["masked_lpips"],
    s=200, color="#E74C3C", zorder=5, label="SD Baseline"
)
ax2.scatter(
    ours_avgs["clip_score"],
    ours_avgs["masked_lpips"],
    s=200, color="#27AE60", marker="*", zorder=5, label="Ours (LoRA+CLIP)"
)

ax2.annotate(
    "SD Baseline",
    (baseline_avgs["clip_score"], baseline_avgs["masked_lpips"]),
    textcoords="offset points", xytext=(10, 10), fontsize=10
)
ax2.annotate(
    "Ours ★",
    (ours_avgs["clip_score"], ours_avgs["masked_lpips"]),
    textcoords="offset points", xytext=(10, -15), fontsize=10, color="green"
)

# Draw arrow showing improvement direction
ax2.annotate(
    "", fontsize=10,
    xy=(ours_avgs["clip_score"], ours_avgs["masked_lpips"]),
    xytext=(baseline_avgs["clip_score"], baseline_avgs["masked_lpips"]),
    arrowprops=dict(arrowstyle="->", color="steelblue", lw=2)
)

ax2.set_xlabel("CLIPScore ↑ (Semantic Alignment)", fontsize=12)
ax2.set_ylabel("Masked LPIPS ↓ (Structure Preservation)", fontsize=12)
ax2.set_title(
    "Pareto Frontier: Semantic Alignment vs Structure Preservation",
    fontsize=12, fontweight="bold"
)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.invert_yaxis()  # lower LPIPS is better, so invert Y

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "pareto_frontier.png"),
            dpi=150, bbox_inches="tight")
sys.stdout.write("  Saved: figures/pareto_frontier.png\n")
sys.stdout.flush()

# Plot 3: Per edit type CLIPScore comparison
edit_types  = sorted(test["edit_type"].unique())
b_per_type  = [baseline_df[baseline_df["edit_type"]==et]["clip_score"].mean()
               for et in edit_types]
o_per_type  = [ours_df[ours_df["edit_type"]==et]["clip_score"].mean()
               for et in edit_types]

x     = np.arange(len(edit_types))
width = 0.35

fig3, ax3 = plt.subplots(figsize=(14, 6))
ax3.bar(x - width/2, b_per_type, width, label="SD Baseline",
        color="#E74C3C", alpha=0.85)
ax3.bar(x + width/2, o_per_type, width, label="Ours (LoRA+CLIP)",
        color="#27AE60", alpha=0.85)

ax3.set_xlabel("Edit Type", fontsize=11)
ax3.set_ylabel("CLIPScore ↑", fontsize=11)
ax3.set_title("CLIPScore by Edit Type: Baseline vs Ours",
              fontsize=13, fontweight="bold")
ax3.set_xticks(x)
ax3.set_xticklabels(
    [et.replace("change_", "").replace("_", "\n") for et in edit_types],
    fontsize=8
)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "per_edit_type.png"),
            dpi=150, bbox_inches="tight")
sys.stdout.write("  Saved: figures/per_edit_type.png\n")
sys.stdout.flush()

# ── DONE ──────────────────────────────────────────────────────────────────────
sys.stdout.write("\n" + "="*55 + "\n")
sys.stdout.write("  Phase 4 COMPLETE\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.write("  Files saved:\n")
sys.stdout.write("    results/metrics/baseline_metrics.csv\n")
sys.stdout.write("    results/metrics/ours_metrics.csv\n")
sys.stdout.write("    results/metrics/summary_table.csv\n")
sys.stdout.write("    figures/results_comparison.png\n")
sys.stdout.write("    figures/pareto_frontier.png\n")
sys.stdout.write("    figures/per_edit_type.png\n")
sys.stdout.write("\n  Next: run src/ablation.py for ablation study\n")
sys.stdout.write("="*55 + "\n")
sys.stdout.flush()