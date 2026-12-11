#!/bin/bash
#SBATCH --job-name=mast3r-recon-prob
#SBATCH --output=logs/recon_prob_%j.out
#SBATCH --error=logs/recon_prob_%j.err

set -euo pipefail

cd /exps/umemura/mast3r
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

# -----------------------------
# Experiment parameters
# -----------------------------
export BASE_SUBSAMPLE="${BASE_SUBSAMPLE:-8}"
export SEED="${SEED:-42}"
export GRAD_POWER="${GRAD_POWER:-1.0}"
export CONF_THRESH="${CONF_THRESH:-1.5}"
export LR1="${LR1:-0.07}"
export NITER1="${NITER1:-300}"
export LR2="${LR2:-0.01}"
export NITER2="${NITER2:-300}"

export BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-outputs/dtu_scan1/recon_prob}"
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_OUTPUT_ROOT}/${BASE_SUBSAMPLE}_p${GRAD_POWER}_s${SEED}}"
export IMAGES="${IMAGES:-/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_001_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_002_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_003_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_004_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_005_max.png}"

mkdir -p "$OUTPUT_DIR" logs

echo "===== Job Information ====="
echo "Mode: PROBABILISTIC"
echo "BASE_SUBSAMPLE=$BASE_SUBSAMPLE"
echo "GRAD_POWER=$GRAD_POWER"
echo "SEED=$SEED"
echo "CONF_THRESH=$CONF_THRESH"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "IMAGES=$IMAGES"
echo "Node: $(hostname)"
nvidia-smi

/exps/umemura/conda_envs/mast3r/bin/python - <<'PY'
import os
import json
import time
import shutil
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mast3r.utils.path_to_dust3r
from mast3r.model import AsymmetricMASt3R
import mast3r.cloud_opt.sparse_ga as sga
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs


# -----------------------------
# Configuration and validation
# -----------------------------
checkpoint = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
device = "cuda"

base_subsample = int(os.environ["BASE_SUBSAMPLE"])
seed = int(os.environ["SEED"])
grad_power = float(os.environ["GRAD_POWER"])
conf_thresh = float(os.environ["CONF_THRESH"])
lr1 = float(os.environ["LR1"])
niter1 = int(os.environ["NITER1"])
lr2 = float(os.environ["LR2"])
niter2 = int(os.environ["NITER2"])
output_dir = os.environ["OUTPUT_DIR"]
raw_images = os.environ["IMAGES"]

if base_subsample <= 0:
    raise ValueError(f"BASE_SUBSAMPLE must be > 0, got {base_subsample}")
if grad_power < 0:
    raise ValueError(f"GRAD_POWER must be >= 0, got {grad_power}")
if niter1 < 0 or niter2 < 0:
    raise ValueError("NITER1 and NITER2 must be >= 0")
if not os.path.isfile(checkpoint):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available, but this experiment requires a GPU.")

image_list = [p.strip() for p in raw_images.split(",") if p.strip()]
if len(image_list) < 2:
    raise ValueError("Please specify at least 2 images in IMAGES.")
missing_images = [p for p in image_list if not os.path.isfile(p)]
if missing_images:
    raise FileNotFoundError("Input image(s) not found:\n" + "\n".join(missing_images))

os.makedirs(output_dir, exist_ok=True)


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# -----------------------------
# Utility functions
# -----------------------------
def save_ply(path, points, colors=None):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    mask = np.isfinite(points).all(axis=1)
    points = points[mask]

    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8)
        if colors.ndim != 2 or colors.shape != (len(mask), 3):
            raise ValueError(
                f"colors must have shape ({len(mask)}, 3), got {colors.shape}"
            )
        colors = colors[mask]

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if colors is not None:
            for p, c in zip(points, colors):
                f.write(
                    f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
                )
        else:
            for p in points:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

    return int(len(points))


def sample_prob_grad_xy(rgb_uint8, b_sub=8, power=1.0, rng_seed=42):
    H, W = rgb_uint8.shape[:2]
    if H < 2 or W < 2:
        raise ValueError(f"Image is too small for np.gradient: shape={(H, W)}")

    gray = rgb_uint8.mean(axis=2).astype(np.float32) / 255.0
    gy, gx = np.gradient(gray)
    grad_mag = np.hypot(gx, gy) + 1e-4

    weights = np.power(grad_mag.reshape(-1).astype(np.float64), power)
    weights = np.clip(weights, 0.0, None)
    w_sum = float(weights.sum())
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        probs = np.full(H * W, 1.0 / float(H * W), dtype=np.float64)
    else:
        probs = weights / w_sum
        probs /= probs.sum()

    n_samples = max(1, (H // b_sub) * (W // b_sub))
    rng = np.random.default_rng(rng_seed)
    chosen = rng.choice(H * W, size=min(n_samples, H * W), replace=False, p=probs)
    y_out, x_out = np.unravel_index(chosen, (H, W))
    return np.stack([x_out, y_out], axis=1)


def save_pair0_visuals(
    img1_u8, img2_u8, pts_init, m1_xy, m2_xy, out_dir,
    title_prefix="Probabilistic", max_lines=150
):
    H1, W1 = img1_u8.shape[:2]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.imshow(img1_u8)
    if len(pts_init):
        ax.scatter(pts_init[:, 0], pts_init[:, 1], s=4, c="cyan", alpha=0.8)
    ax.set_title(f"Query Init Points - {title_prefix} (n={len(pts_init)})")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "init_points_pair0.png"), bbox_inches="tight")
    plt.close(fig)

    canvas = np.concatenate([img1_u8, img2_u8], axis=1)
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    ax.imshow(canvas)

    n_m = len(m1_xy)
    if n_m > 0:
        step = max(1, n_m // max_lines)
        sub1 = m1_xy[::step][:max_lines]
        sub2 = m2_xy[::step][:max_lines]
        cmap = plt.cm.hsv(np.linspace(0, 1, len(sub1)))
        for (x1, y1), (x2, y2), col in zip(sub1, sub2, cmap):
            ax.plot(
                [x1, x2 + W1], [y1, y2],
                color=col, linewidth=0.8, alpha=0.85
            )
            ax.scatter([x1, x2 + W1], [y1, y2], color=col, s=6)

    ax.set_title(
        f"Reciprocal Matches - {title_prefix} "
        f"(total={n_m}, shown={min(n_m, max_lines)})"
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "matches_pair0.png"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Load model, images, and pairs
# -----------------------------
print(f"BASE_SUBSAMPLE={base_subsample}, GRAD_POWER={grad_power}, SEED={seed}, CONF_THRESH={conf_thresh}")
print(f"Number of input images: {len(image_list)}")

print("Loading MASt3R model...")
model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device)
model.eval()

print("Loading images...")
imgs = load_images(image_list, size=512)
if len(imgs) != len(image_list):
    raise RuntimeError(
        f"Loaded image count mismatch: requested={len(image_list)}, loaded={len(imgs)}"
    )

scene_graph = "complete" if len(imgs) > 2 else "swin-1"
pairs = make_pairs(
    imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True
)
if len(pairs) == 0:
    raise RuntimeError("make_pairs returned no image pairs.")

rgb_list = [
    np.clip(
        (im["img"][0].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255.0,
        0, 255
    ).astype(np.uint8)
    for im in imgs
]

precomputed_xy = [
    sample_prob_grad_xy(rgb, b_sub=base_subsample, power=grad_power, rng_seed=seed + i)
    for i, rgb in enumerate(rgb_list)
]

# Keep pairs symmetrized for sparse_global_alignment, while tracking unique
# unordered pairs in traversal order for correspondence hooks.
expected_pairs = []
seen_unordered_pairs = set()
for im1, im2 in pairs:
    i1 = int(im1["idx"])
    i2 = int(im2["idx"])
    unordered_key = tuple(sorted((i1, i2)))
    if unordered_key in seen_unordered_pairs:
        continue
    seen_unordered_pairs.add(unordered_key)
    expected_pairs.append((i1, i2))

for i1, i2 in expected_pairs:
    if not (0 <= i1 < len(imgs) and 0 <= i2 < len(imgs)):
        raise IndexError(f"Pair contains invalid image indices: {(i1, i2)}")

print(f"Number of generated pairs (symmetrized): {len(pairs)}")
print(f"Number of unique unordered pairs to track: {len(expected_pairs)}")
print(f"Probabilistic query points per image: {[len(x) for x in precomputed_xy]}")


# -----------------------------
# Hooks for probabilistic matching
# -----------------------------
current_pair = {"i1": 0, "i2": 1, "step": 0, "pair_seq": 0}

orig_extract = sga.extract_correspondences
orig_fast_nn = sga.fast_reciprocal_NNs

match_stats = {
    "calls": 0,
    "total_queries": 0,
    "total_matches": 0,
    "match_time_sec": 0.0,
    "raw_matches_per_query": [],
    "merged_pair_matches": [],
    "viz_saved": False,
}


def hooked_extract_correspondences(
    feats, qonfs, subsample=8, device=None, ptmap_key="pred_desc"
):
    seq = current_pair["pair_seq"]
    if seq >= len(expected_pairs):
        raise RuntimeError(
            f"Unexpected pair index {seq} >= {len(expected_pairs)}"
        )

    i1, i2 = expected_pairs[seq]
    current_pair["i1"] = i1
    current_pair["i2"] = i2
    current_pair["step"] = 0
    current_pair["pair_seq"] += 1

    result = orig_extract(
        feats, qonfs, subsample=subsample,
        device=device, ptmap_key=ptmap_key
    )

    if current_pair["step"] != 4:
        raise RuntimeError(
            f"Expected 4 fast_reciprocal_NNs calls for pair {(i1, i2)}, "
            f"got {current_pair['step']}"
        )

    try:
        merged_count = int(len(result[2]))
    except Exception:
        merged_count = None

    match_stats["merged_pair_matches"].append({
        "pair": [i1, i2],
        "count": merged_count,
    })
    return result


def hooked_fast_nn(
    feat1, feat2, subsample_or_initxy1=8, ret_xy=False, **kwargs
):
    step = current_pair["step"]
    if step >= 4:
        raise RuntimeError(
            f"More than 4 fast_reciprocal_NNs calls for pair "
            f"{(current_pair['i1'], current_pair['i2'])}"
        )

    img_idx = current_pair["i1"] if (step % 2 == 0) else current_pair["i2"]
    current_pair["step"] += 1

    if not (0 <= img_idx < len(precomputed_xy)):
        raise IndexError(f"Invalid image index for probabilistic points: {img_idx}")

    pts_init = precomputed_xy[img_idx]
    H1, W1 = feat1.shape[:2]
    image_shape = rgb_list[img_idx].shape[:2]

    if (H1, W1) != image_shape:
        raise RuntimeError(
            f"Feature/image resolution mismatch for image {img_idx}: "
            f"feature={(H1, W1)}, image={image_shape}."
        )

    valid = (
        (pts_init[:, 0] >= 0) & (pts_init[:, 0] < W1) &
        (pts_init[:, 1] >= 0) & (pts_init[:, 1] < H1)
    )
    pts_init_valid = pts_init[valid]
    if len(pts_init_valid) == 0:
        raise RuntimeError(
            f"No valid probabilistic query points for image {img_idx}"
        )

    init_tuple = (pts_init_valid[:, 0], pts_init_valid[:, 1])

    cuda_sync()
    t0 = time.perf_counter()
    result = orig_fast_nn(
        feat1, feat2,
        subsample_or_initxy1=init_tuple,
        ret_xy=ret_xy,
        **kwargs
    )
    cuda_sync()
    dt = time.perf_counter() - t0

    n_matches = int(len(result[0]))
    n_queries = int(len(pts_init_valid))
    match_stats["calls"] += 1
    match_stats["total_queries"] += n_queries
    match_stats["total_matches"] += n_matches
    match_stats["match_time_sec"] += dt
    match_stats["raw_matches_per_query"].append({
        "pair": [current_pair["i1"], current_pair["i2"]],
        "step": step,
        "query_image": img_idx,
        "queries": n_queries,
        "matches": n_matches,
        "match_time_sec": round(dt, 6),
    })

    if (
        not match_stats["viz_saved"]
        and current_pair["pair_seq"] == 1
        and step == 0
    ):
        if ret_xy:
            m1_xy = np.asarray(result[0])
            m2_xy = np.asarray(result[1])
        else:
            W2 = feat2.shape[1]
            y1, x1 = np.unravel_index(np.asarray(result[0]), (H1, W1))
            y2, x2 = np.unravel_index(
                np.asarray(result[1]), (feat2.shape[0], W2)
            )
            m1_xy = np.stack([x1, y1], axis=1)
            m2_xy = np.stack([x2, y2], axis=1)

        save_pair0_visuals(
            rgb_list[current_pair["i1"]],
            rgb_list[current_pair["i2"]],
            pts_init_valid,
            m1_xy, m2_xy,
            output_dir,
            title_prefix=f"Probabilistic({base_subsample}, p={grad_power})"
        )
        match_stats["viz_saved"] = True

    return result


sga.extract_correspondences = hooked_extract_correspondences
sga.fast_reciprocal_NNs = hooked_fast_nn


# -----------------------------
# Run sparse global alignment and reconstruction
# -----------------------------
cache_dir = os.path.join(output_dir, "cache")
output_abs = os.path.abspath(output_dir)
cache_abs = os.path.abspath(cache_dir)

if cache_abs == output_abs or not cache_abs.startswith(output_abs + os.sep):
    raise RuntimeError(
        f"Refusing to remove cache outside OUTPUT_DIR: {cache_abs}"
    )

if os.path.exists(cache_dir):
    print(f"Removing previous cache: {cache_dir}")
    shutil.rmtree(cache_dir)

print("Starting sparse global alignment and reconstruction...")
cuda_sync()
t_start = time.perf_counter()

scene = sga.sparse_global_alignment(
    image_list, pairs, cache_dir, model,
    subsample=base_subsample,
    device=device,
    lr1=lr1, niter1=niter1,
    lr2=lr2, niter2=niter2
)

cuda_sync()

if current_pair["pair_seq"] != len(expected_pairs):
    raise RuntimeError(
        f"Pair processing count mismatch: processed={current_pair['pair_seq']}, "
        f"expected={len(expected_pairs)}"
    )

expected_calls = len(expected_pairs) * 4
if match_stats["calls"] != expected_calls:
    raise RuntimeError(
        f"Matcher call count mismatch: calls={match_stats['calls']}, "
        f"expected={expected_calls}"
    )

print("Extracting dense 3D points...")
cuda_sync()
t_export_start = time.perf_counter()

im_poses = scene.get_im_poses().detach().cpu().numpy()
np.save(os.path.join(output_dir, "poses.npy"), im_poses)

pts3d, _, confs = scene.get_dense_pts3d(clean_depth=True)

if len(pts3d) != len(rgb_list) or len(confs) != len(rgb_list):
    raise RuntimeError(
        f"Dense output count mismatch: pts3d={len(pts3d)}, "
        f"confs={len(confs)}, images={len(rgb_list)}"
    )

all_pts, all_cols = [], []
for image_idx, (p, c, col) in enumerate(zip(pts3d, confs, rgb_list)):
    p_np = p.detach().cpu().numpy().reshape(-1, 3)
    c_np = c.detach().cpu().numpy().reshape(-1)
    col_np = np.asarray(col, dtype=np.uint8).reshape(-1, 3)

    if len(p_np) != len(c_np) or len(p_np) != len(col_np):
        raise RuntimeError(
            f"Point/confidence/color count mismatch for image {image_idx}: "
            f"{len(p_np)}, {len(c_np)}, {len(col_np)}"
        )

    keep = (c_np >= conf_thresh) & np.isfinite(p_np).all(axis=1)
    all_pts.append(p_np[keep])
    all_cols.append(col_np[keep])

merged_pts = (
    np.concatenate(all_pts, axis=0)
    if all_pts else np.empty((0, 3), dtype=np.float32)
)
merged_cols = (
    np.concatenate(all_cols, axis=0)
    if all_cols else np.empty((0, 3), dtype=np.uint8)
)

ply_path = os.path.join(output_dir, "recon_dense.ply")
saved_ply_points = save_ply(ply_path, merged_pts, merged_cols)

cuda_sync()
now = time.perf_counter()
reconstruction_export_time = now - t_export_start
total_pipeline_time = now - t_start


# -----------------------------
# Save metrics
# -----------------------------
metrics = {
    "mode": "probabilistic",
    "params": {
        "base_subsample": base_subsample,
        "grad_power": grad_power,
        "seed": seed,
        "conf_thresh": conf_thresh,
        "lr1": lr1,
        "niter1": niter1,
        "lr2": lr2,
        "niter2": niter2,
    },
    "num_images": len(image_list),
    "images": image_list,
    "num_pairs": len(expected_pairs),
    "pairs": [list(p) for p in expected_pairs],
    "nn_calls": match_stats["calls"],
    "total_query_points": match_stats["total_queries"],
    "raw_reciprocal_matches_sum": match_stats["total_matches"],
    "overall_raw_match_ratio": round(
        match_stats["total_matches"] / max(1, match_stats["total_queries"]), 6
    ),
    "raw_matches_per_query": match_stats["raw_matches_per_query"],
    "final_merged_matches_per_pair": match_stats["merged_pair_matches"],
    "final_merged_matches_sum": int(sum(
        x["count"] for x in match_stats["merged_pair_matches"]
        if x["count"] is not None
    )),
    "match_time_sec": round(match_stats["match_time_sec"], 6),
    "total_pipeline_time_sec": round(total_pipeline_time, 6),
    "reconstruction_export_time_sec": round(reconstruction_export_time, 6),
    "confidence_threshold": conf_thresh,
    "dense_ply_points": saved_ply_points,
    "visualization_saved": match_stats["viz_saved"],
}

metrics_path = os.path.join(output_dir, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(
    f"Done [PROB]: "
    f"raw_matches={match_stats['total_matches']}, "
    f"final_pair_matches={metrics['final_merged_matches_sum']}, "
    f"queries={match_stats['total_queries']}, "
    f"match_time={match_stats['match_time_sec']:.3f}s, "
    f"PLY_points={saved_ply_points}, "
    f"reconstruction_export={reconstruction_export_time:.2f}s"
)
print(f"PLY: {ply_path}")
print(f"Metrics: {metrics_path}")
PY