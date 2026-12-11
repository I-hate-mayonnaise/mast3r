#!/bin/bash
#SBATCH --job-name=mast3r-all
#SBATCH --nodelist=kasailab-node03
#SBATCH --output=logs/all_pairs_%j.out
#SBATCH --error=logs/all_pairs_%j.err

set -e

cd /exps/umemura/mast3r

export PATH=/exps/umemura/conda_envs/mast3r/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "===== Job Information ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "SUBSAMPLE (env): ${SUBSAMPLE:-<default 8>}"
echo "OUTPUT_DIR (env): ${OUTPUT_DIR:-<default outputs/all_pairs>}"
nvidia-smi

python - <<'PY'
import os
import csv
import time
import numpy as np
import torch

import mast3r.utils.path_to_dust3r
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs
from dust3r.inference import inference
from dust3r.utils.image import load_images

# -----------------------------
# Experiment settings (env-aware)
# -----------------------------
CHECKPOINT = os.environ.get(
    "CHECKPOINT",
    "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
)

DEVICE = os.environ.get("DEVICE", "cuda")
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "512"))

WARMUP = int(os.environ.get("WARMUP", "5"))
REPEATS = int(os.environ.get("REPEATS", "10"))

SUBSAMPLE = int(os.environ.get("SUBSAMPLE", "8"))
DIST = os.environ.get("DIST", "dot")
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", str(2**13)))

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/all_pairs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Image pairs
# -----------------------------
PAIRS = [
    {
        "name": "Chateau",
        "image1": "dust3r/croco/assets/Chateau1.png",
        "image2": "dust3r/croco/assets/Chateau2.png",
    },
    {
        "name": "NLE_01",
        "image1": (
            "assets/NLE_tower/"
            "1AD85EF5-B651-4291-A5C0-7BDB7D966384-83120-000041DADF639E09.jpg"
        ),
        "image2": (
            "assets/NLE_tower/"
            "28EDBB63-B9F9-42FB-AC86-4852A33ED71B-83120-000041DAF22407A1.jpg"
        ),
    },
    {
        "name": "NLE_02",
        "image1": (
            "assets/NLE_tower/"
            "91E9B685-7A7D-42D7-B933-23A800EE4129-83120-000041DAE12C8176.jpg"
        ),
        "image2": (
            "assets/NLE_tower/"
            "CDBBD885-54C3-4EB4-9181-226059A60EE0-83120-000041DAE0C3D612.jpg"
        ),
    },
    {
        "name": "NLE_03",
        "image1": (
            "assets/NLE_tower/"
            "FF5599FD-768B-431A-AB83-BDA5FB44CB9D-83120-000041DADDE35483.jpg"
        ),
        "image2": (
            "assets/NLE_tower/"
            "1AD85EF5-B651-4291-A5C0-7BDB7D966384-83120-000041DADF639E09.jpg"
        ),
    },
]

# -----------------------------
# Utility functions
# -----------------------------
def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()

def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "median": float(np.median(values)),
    }

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def run_inference(model, imgs):
    return inference(
        [tuple(imgs)],
        model,
        DEVICE,
        batch_size=1,
        verbose=False,
    )

def run_matching(desc1, desc2):
    return fast_reciprocal_NNs(
        desc1,
        desc2,
        subsample_or_initxy1=SUBSAMPLE,
        device=DEVICE,
        dist=DIST,
        block_size=BLOCK_SIZE,
    )

# -----------------------------
# Check environment
# -----------------------------
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("\n===== Experiment Settings =====")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}")
print(f"Checkpoint: {CHECKPOINT}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Warmup: {WARMUP}")
print(f"Measured repetitions: {REPEATS}")
print(f"Subsample spacing: {SUBSAMPLE}")
print(f"Distance: {DIST}")
print(f"Block size: {BLOCK_SIZE}")
print(f"Output dir: {OUTPUT_DIR}")

# -----------------------------
# Load model only once
# -----------------------------
print("\n===== Loading MASt3R =====")
model_load_start = time.perf_counter()

model = AsymmetricMASt3R.from_pretrained(CHECKPOINT).to(DEVICE)
model.eval()

synchronize()
model_load_time = time.perf_counter() - model_load_start

print(f"Model loading time: {model_load_time:.4f} sec")

# -----------------------------
# Run all pairs
# -----------------------------
csv_path = os.path.join(OUTPUT_DIR, "summary.csv")
summary_rows = []

for pair_index, pair in enumerate(PAIRS, start=1):
    name = pair["name"]
    image1 = pair["image1"]
    image2 = pair["image2"]

    print("\n" + "=" * 60)
    print(f"Pair {pair_index}/{len(PAIRS)}: {name}")
    print(f"Image 1: {image1}")
    print(f"Image 2: {image2}")
    print("=" * 60)

    # Check files
    if not os.path.isfile(image1):
        raise FileNotFoundError(image1)
    if not os.path.isfile(image2):
        raise FileNotFoundError(image2)

    # Load images (excluded from inference timing)
    imgs = load_images([image1, image2], size=IMAGE_SIZE)

    # -------------------------
    # Inference warmup
    # -------------------------
    print(f"\n[Inference] Warmup: {WARMUP} iterations")

    for i in range(WARMUP):
        _ = run_inference(model, imgs)
        synchronize()
        print(f"  Warmup {i + 1}/{WARMUP}")

    # -------------------------
    # Inference measurement
    # -------------------------
    print(f"\n[Inference] Measurement: {REPEATS} iterations")

    inference_times = []
    output = None

    for i in range(REPEATS):
        synchronize()
        start = time.perf_counter()

        output = run_inference(model, imgs)

        synchronize()
        elapsed = time.perf_counter() - start
        inference_times.append(elapsed)

        print(f"  Inference {i + 1}/{REPEATS}: {elapsed:.4f} sec")

    # Extract descriptors from final inference output
    desc1 = output["pred1"]["desc"][0]
    desc2 = output["pred2"]["desc"][0]

    print(f"\nDescriptor 1 shape: {tuple(desc1.shape)}")
    print(f"Descriptor 2 shape: {tuple(desc2.shape)}")

    # -------------------------
    # Matching warmup
    # -------------------------
    print(f"\n[Matching] Warmup: {WARMUP} iterations")

    for i in range(WARMUP):
        _ = run_matching(desc1, desc2)
        synchronize()
        print(f"  Warmup {i + 1}/{WARMUP}")

    # -------------------------
    # Matching measurement
    # -------------------------
    print(f"\n[Matching] Measurement: {REPEATS} iterations")

    matching_times = []
    matches1 = None
    matches2 = None

    for i in range(REPEATS):
        synchronize()
        start = time.perf_counter()

        matches1, matches2 = run_matching(desc1, desc2)

        synchronize()
        elapsed = time.perf_counter() - start
        matching_times.append(elapsed)

        print(f"  Matching {i + 1}/{REPEATS}: {elapsed:.4f} sec")

    # Convert final matches to NumPy
    matches1 = to_numpy(matches1)
    matches2 = to_numpy(matches2)

    match_count = len(matches1)

    # Save correspondences
    npz_path = os.path.join(OUTPUT_DIR, f"{name}_matches.npz")
    np.savez_compressed(
        npz_path,
        matches1=matches1,
        matches2=matches2,
    )

    # Summaries
    inf_stats = summarize(inference_times)
    match_stats = summarize(matching_times)

    row = {
        "pair": name,
        "image1": image1,
        "image2": image2,
        "subsample": SUBSAMPLE,
        "inference_mean_sec": inf_stats["mean"],
        "inference_std_sec": inf_stats["std"],
        "inference_median_sec": inf_stats["median"],
        "matching_mean_sec": match_stats["mean"],
        "matching_std_sec": match_stats["std"],
        "matching_median_sec": match_stats["median"],
        "match_count": match_count,
    }
    summary_rows.append(row)

    print(f"\n===== Result: {name} =====")
    print(
        f"Inference: {inf_stats['mean']:.4f} "
        f"+/- {inf_stats['std']:.4f} sec"
    )
    print(
        f"Matching:  {match_stats['mean']:.4f} "
        f"+/- {match_stats['std']:.4f} sec"
    )
    print(f"Number of matches: {match_count}")
    print(f"Saved: {npz_path}")

    # Save CSV after every pair, so partial results survive interruption
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

# -----------------------------
# Final summary
# -----------------------------
print("\n" + "=" * 60)
print("===== ALL PAIRS COMPLETED =====")
print(f"Model loading time (excluded): {model_load_time:.4f} sec")
print(f"Summary CSV: {csv_path}")

for row in summary_rows:
    print(
        f"{row['pair']:10s} | "
        f"sub={row['subsample']:2d} | "
        f"Inference {row['inference_mean_sec']:.4f}s | "
        f"Matching {row['matching_mean_sec']:.4f}s | "
        f"Matches {row['match_count']}"
    )

print("=" * 60)
PY