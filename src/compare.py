# src/compare.py
# Quick visual comparison: Source vs Baseline vs Our Output
# Run: python src/compare.py

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

df   = pd.read_csv("data/metadata.csv")
test = df[df["split"] == "test"].reset_index(drop=True)

os.makedirs("figures", exist_ok=True)

# Pick 8 diverse examples across different edit types
edit_types = test["edit_type"].unique()
selected   = []

for et in edit_types:
    subset = test[test["edit_type"] == et]
    if len(subset) > 0:
        selected.append(subset.iloc[0])
    if len(selected) >= 8:
        break

fig, axes = plt.subplots(len(selected), 3, figsize=(15, len(selected) * 4))

for row_idx, row in enumerate(selected):
    # Use position in test dataframe, not the idx column
    test_pos = test[test["id"] == row["id"]].index[0]

    src_path      = row["source"]
    baseline_path = f"results/baseline/{test_pos:04d}.png"
    ours_path     = f"results/ours/{test_pos:04d}.png"
    # Debug: confirm files exist
    sys.stdout.write(
        f"#{row_idx+1}: baseline={os.path.exists(baseline_path)} "
        f"ours={os.path.exists(ours_path)} "
        f"paths: {baseline_path} | {ours_path}\n"
    )
    sys.stdout.flush()

    src      = Image.open(src_path).convert("RGB")
    baseline = Image.open(baseline_path).convert("RGB") if os.path.exists(baseline_path) else None
    ours     = Image.open(ours_path).convert("RGB")     if os.path.exists(ours_path)     else None

    # Column 1: Source
    axes[row_idx][0].imshow(src)
    axes[row_idx][0].set_title("SOURCE", fontweight="bold", fontsize=11, color="black")
    axes[row_idx][0].set_xlabel(
        f"Prompt: {row['source_prompt'][:55]}",
        fontsize=7, wrap=True
    )
    axes[row_idx][0].axis("off")

    # Column 2: Baseline SD
    if baseline:
        axes[row_idx][1].imshow(baseline)
    axes[row_idx][1].set_title("SD BASELINE (vanilla)", fontweight="bold", fontsize=11, color="red")
    axes[row_idx][1].set_xlabel(
        f"Edit: {row['target_prompt'][:55]}",
        fontsize=7, wrap=True
    )
    axes[row_idx][1].axis("off")

    # Column 3: Our output
    if ours:
        axes[row_idx][2].imshow(ours)
    axes[row_idx][2].set_title("OURS (LoRA + CLIP)", fontweight="bold", fontsize=11, color="green")
    axes[row_idx][2].set_xlabel(
        f"Type: {row['edit_type']}",
        fontsize=8
    )
    axes[row_idx][2].axis("off")

    # Row label
    axes[row_idx][0].set_ylabel(
        f"#{row_idx+1}",
        fontsize=13, fontweight="bold", rotation=0, labelpad=20
    )

plt.suptitle(
    "Phase 3 Results: Source  |  SD Baseline  |  Ours (LoRA + CLIP + Structure)",
    fontsize=14, fontweight="bold", y=1.01
)
plt.tight_layout()
plt.savefig("figures/comparison_gallery.png", dpi=130, bbox_inches="tight")
sys.stdout.write("Saved: figures/comparison_gallery.png\n")
sys.stdout.flush()

# Also print text summary of what changed
sys.stdout.write("\n=== Edit Summary ===\n")
for row_idx, row in enumerate(selected):
    sys.stdout.write(
        f"\n#{row_idx+1} [{row['edit_type']}]\n"
        f"  FROM: {row['source_prompt'][:70]}\n"
        f"  TO  : {row['target_prompt'][:70]}\n"
    )
sys.stdout.flush()