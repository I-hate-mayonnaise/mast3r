#!/bin/bash
#SBATCH --job-name=mast3r-infer
#SBATCH --nodelist=kasailab-node03
#SBATCH --output=logs/inference_%j.out
#SBATCH --error=logs/inference_%j.err

set -e

cd /exps/umemura/mast3r

export PYTHONUNBUFFERED=1

echo "===== Job Information ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
nvidia-smi

echo "===== MASt3R Inference Test ====="

/exps/umemura/conda_envs/mast3r/bin/python - <<'PY'
import time
import torch

import mast3r.utils.path_to_dust3r
from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.image import load_images

checkpoint = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

image1 = "dust3r/croco/assets/Chateau1.png"
image2 = "dust3r/croco/assets/Chateau2.png"

device = "cuda"

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

print("\n[1] Loading model...")
model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device)
model.eval()

print("\n[2] Loading images...")
imgs = load_images([image1, image2], size=512)

for i, img in enumerate(imgs):
    print(f"Image {i+1}:")
    for key, value in img.items():
        if torch.is_tensor(value):
            print(f"  {key}: shape={tuple(value.shape)}")

print("\n[3] Running inference...")

for i in range(5):
    torch.cuda.synchronize()
    start = time.perf_counter()

    output = inference(
        [tuple(imgs)],
        model,
        device,
        batch_size=1,
        verbose=True
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print(f"Inference {i+1}: {elapsed:.4f} seconds")

print("\n[4] Checking outputs...")
print("Output keys:", list(output.keys()))

for pred_name in ("pred1", "pred2"):
    pred = output[pred_name]
    print(f"\n{pred_name}:")
    for key, value in pred.items():
        if torch.is_tensor(value):
            print(f"  {key}: shape={tuple(value.shape)}, "
                  f"dtype={value.dtype}, device={value.device}")

print("\nInference time:", round(elapsed, 2), "seconds")
print("Allocated GPU memory:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
print("\nMASt3R inference completed successfully!")

PY

echo "===== Test Completed ====="
