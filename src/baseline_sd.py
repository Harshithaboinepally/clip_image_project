# baseline_sd.py
# Runs vanilla SD img2img on 200 test images
# Much faster on 4090 — ~8 minutes vs 40 minutes on T4

from diffusers import StableDiffusionImg2ImgPipeline
import torch, pandas as pd, os, time
from PIL import Image

os.makedirs("results/baseline", exist_ok=True)

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False
).to("cuda")
pipe.enable_attention_slicing()
print("Pipeline ready:", next(pipe.unet.parameters()).device)

df   = pd.read_csv("data/metadata.csv")
test = df[df["split"] == "test"].reset_index(drop=True)
print(f"Running on {len(test)} test images...\n")

start = time.time()
for i, row in test.iterrows():
    save_path = f"results/baseline/{i:04d}.png"
    if os.path.exists(save_path):
        continue

    src = Image.open(row["source"]).convert("RGB")
    out = pipe(
        prompt              = row["target_prompt"].replace("[","").replace("]",""),
        image               = src,
        strength            = 0.6,
        guidance_scale      = 7.5,
        num_inference_steps = 50
    ).images[0]
    out.save(save_path)

    if (i + 1) % 20 == 0:
        elapsed   = time.time() - start
        per_img   = elapsed / (i + 1)
        remaining = per_img * (len(test) - i - 1)
        print(f"  {i+1}/200 | {elapsed/60:.1f}m elapsed | ~{remaining/60:.1f}m left")

done = len(os.listdir("results/baseline"))
print(f"\nPhase 1 complete: {done}/200 baseline images saved")
print(f"Total time: {(time.time()-start)/60:.1f} minutes")