# download_data.py
# Downloads PIE-Bench + MagicBrush and builds metadata.csv
# Run once. Takes ~15 minutes total.

from datasets import load_dataset, concatenate_datasets
import pandas as pd
import os, json
from PIL import Image

os.makedirs("data/pie_bench/images", exist_ok=True)
os.makedirs("data/magic_brush", exist_ok=True)

# ── PIE-Bench ────────────────────────────────────────────────
print("="*50)
print("Downloading PIE-Bench...")
print("="*50)

configs = [
    '0_random_140',
    '1_change_object_80',
    '2_add_object_80',
    '3_delete_object_80',
    '4_change_attribute_content_40',
    '5_change_attribute_pose_40',
    '6_change_attribute_color_40',
    '7_change_attribute_material_40',
    '8_change_background_80',
    '9_change_style_80',
]

all_splits = []
for config in configs:
    print(f"  Loading {config}...")
    ds = load_dataset("UB-CVML-Group/PIE_Bench_pp", config, split="V1")
    all_splits.append(ds)

pie_ds = concatenate_datasets(all_splits)
print(f"PIE-Bench total: {len(pie_ds)} samples")

# Save images
print("\nSaving PIE-Bench images...")
for i, sample in enumerate(pie_ds):
    sample["image"].save(f"data/pie_bench/images/{sample['id']}.png")
    if i % 100 == 0:
        print(f"  {i}/700")

print("PIE-Bench images saved.")

# ── MagicBrush ───────────────────────────────────────────────
print("\n" + "="*50)
print("Downloading MagicBrush...")
print("="*50)

mb_ds = load_dataset("osunlp/MagicBrush", split="train")
mb_ds = mb_ds.filter(lambda x: x["turn_index"] == 1)
mb_ds = mb_ds.select(range(min(535, len(mb_ds))))
print(f"MagicBrush using: {len(mb_ds)} samples")

print("\nSaving MagicBrush images...")
for i, sample in enumerate(mb_ds):
    sample["source_img"].convert("RGB").resize((512,512)).save(
        f"data/magic_brush/{i:04d}_source.png")
    sample["target_img"].convert("RGB").resize((512,512)).save(
        f"data/magic_brush/{i:04d}_edited.png")
    if i % 100 == 0:
        print(f"  {i}/{len(mb_ds)}")

print("MagicBrush images saved.")

# ── Build metadata.csv ───────────────────────────────────────
print("\n" + "="*50)
print("Building metadata.csv...")
print("="*50)

rows = []

edit_type_map = {
    0: "random",           1: "change_object",
    2: "add_object",       3: "delete_object",
    4: "change_attribute_content",
    5: "change_attribute_pose",
    6: "change_attribute_color",
    7: "change_attribute_material",
    8: "change_background", 9: "change_style"
}

# PIE-Bench rows
for i, sample in enumerate(pie_ds):
    edit_action = json.loads(sample["edit_action"]) \
        if isinstance(sample["edit_action"], str) else sample["edit_action"]
    first_action = list(edit_action.values())[0] if edit_action else {}
    edit_type = edit_type_map.get(first_action.get("edit_type", 0), "unknown")

    rows.append({
        "idx":           i,
        "id":            sample["id"],
        "source":        f"data/pie_bench/images/{sample['id']}.png",
        "edited":        None,           # no ground truth in PIE-Bench++
        "source_prompt": sample["source_prompt"],
        "target_prompt": sample["target_prompt"],
        "edit_type":     edit_type,
        "mask":          sample["mask"],
        "blended_words": sample["blended_words"],
        "split":         "train" if i < 500 else "test",
        "dataset":       "pie_bench"
    })

# MagicBrush rows
for i, sample in enumerate(mb_ds):
    rows.append({
        "idx":           500 + i,
        "id":            f"mb_{i:04d}",
        "source":        f"data/magic_brush/{i:04d}_source.png",
        "edited":        f"data/magic_brush/{i:04d}_edited.png",
        "source_prompt": "a photo",
        "target_prompt": sample["instruction"],
        "edit_type":     "instruction",
        "mask":          None,
        "blended_words": None,
        "split":         "train",
        "dataset":       "magic_brush"
    })

df = pd.DataFrame(rows)
df.to_csv("data/metadata.csv", index=False)

print("\n=== metadata.csv created ===")
print(df["split"].value_counts())
print(df["dataset"].value_counts())
print(f"Total rows: {len(df)}")