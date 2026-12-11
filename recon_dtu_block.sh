#!/bin/bash
#SBATCH --job-name=mast3r-recon-block
#SBATCH --output=logs/recon_block_%j.out
#SBATCH --error=logs/recon_block_%j.err

set -euo pipefail

cd /exps/umemura/mast3r
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

# -----------------------------
# Experiment parameters
# -----------------------------
export BLOCK_SIZE="${BLOCK_SIZE:-32}"
export STRIDE_HIGH="${STRIDE_HIGH:-4}"
export STRIDE_MID="${STRIDE_MID:-8}"
export STRIDE_LOW="${STRIDE_LOW:-16}"
export BASE_SUBSAMPLE="${BASE_SUBSAMPLE:-8}"
export CONF_THRESH="${CONF_THRESH:-1.5}"
export LR1="${LR1:-0.07}"
export NITER1="${NITER1:-300}"
export LR2="${LR2:-0.01}"
export NITER2="${NITER2:-300}"

# Include all sampling parameters in the default output directory.
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/dtu_scan1/recon_block/${BLOCK_SIZE}_${STRIDE_HIGH}_${STRIDE_MID}_${STRIDE_LOW}}"
export IMAGES="${IMAGES:-/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_001_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_002_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_003_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_004_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_005_max.png}"

# Slurm opens output/error files before running the script, so logs must
# already exist when sbatch is invoked:
#   mkdir -p logs && sbatch this_script.sh
mkdir -p "$OUTPUT_DIR" logs

echo "===== Job Information ====="
echo "Mode: BLOCK ADAPTIVE"
echo "BLOCK_SIZE=$BLOCK_SIZE"
echo "STRIDES=${STRIDE_HIGH}/${STRIDE_MID}/${STRIDE_LOW}"
echo "BASE_SUBSAMPLE=$BASE_SUBSAMPLE"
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

block_size = int(os.environ["BLOCK_SIZE"])
stride_high = int(os.environ["STRIDE_HIGH"])
stride_mid = int(os.environ["STRIDE_MID"])
stride_low = int(os.environ["STRIDE_LOW"])
base_subsample = int(os.environ["BASE_SUBSAMPLE"])
conf_thresh = float(os.environ["CONF_THRESH"])
lr1 = float(os.environ["LR1"])
niter1 = int(os.environ["NITER1"])
lr2 = float(os.environ["LR2"])
niter2 = int(os.environ["NITER2"])
output_dir = os.environ["OUTPUT_DIR"]
raw_images = os.environ["IMAGES"]

if block_size <= 0:
    raise ValueError(f"BLOCK_SIZE must be positive, got {block_size}")
if not (0 < stride_high <= stride_mid <= stride_low):
    raise ValueError(
        "Require 0 < STRIDE_HIGH <= STRIDE_MID <= STRIDE_LOW, "
        f"got {stride_high}, {stride_mid}, {stride_low}"
    )
if base_subsample <= 0:
    raise ValueError(f"BASE_SUBSAMPLE must be positive, got {base_subsample}")
if niter1 < 0 or niter2 < 0:
    raise ValueError("NITER1 and NITER2 must be non-negative")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available, but this script is configured to use CUDA.")
if not os.path.isfile(checkpoint):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

image_list = [p.strip() for p in raw_images.split(",") if p.strip()]
if len(image_list) < 2:
    raise ValueError("Please specify at least 2 images in IMAGES.")
missing_images = [p for p in image_list if not os.path.isfile(p)]
if missing_images:
    raise FileNotFoundError("Image file(s) not found:\n" + "\n".join(missing_images))

os.makedirs(output_dir, exist_ok=True)
print(f"Number of input images: {len(image_list)}")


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
        colors = np.asarray(colors)
        if colors.ndim != 2 or colors.shape != (len(mask), 3):
            raise ValueError(
                f"colors must have shape ({len(mask)}, 3), got {colors.shape}"
            )
        colors = np.clip(colors, 0, 255).astype(np.uint8)[mask]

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


def sample_block_adaptive_xy(rgb_uint8, bsize=32, s_high=4, s_mid=8, s_low=16):
    if bsize <= 0:
        raise ValueError(f"Block size must be positive, got {bsize}")
    if not (0 < s_high <= s_mid <= s_low):
        raise ValueError(
            f"Require 0 < s_high <= s_mid <= s_low, got {s_high}, {s_mid}, {s_low}"
        )

    H, W = rgb_uint8.shape[:2]
    if H < 2 or W < 2:
        raise ValueError(f"Image is too small for np.gradient: shape={(H, W)}")

    gray = rgb_uint8.mean(axis=2).astype(np.float32) / 255.0
    gy, gx = np.gradient(gray)
    grad_mag = np.hypot(gx, gy)

    block_means, block_boxes = [], []
    for y0 in range(0, H, bsize):
        y1 = min(y0 + bsize, H)
        for x0 in range(0, W, bsize):
            x1 = min(x0 + bsize, W)
            block_means.append(float(grad_mag[y0:y1, x0:x1].mean()))
            block_boxes.append((x0, x1, y0, y1))

    block_means = np.asarray(block_means, dtype=np.float32)
    q_low, q_high = np.percentile(block_means, [33.3, 66.7])

    # If all blocks have essentially the same complexity, use the middle
    # sampling density instead of classifying every tied block as "high".
    uniform_complexity = np.allclose(block_means, block_means[0])

    xs_list, ys_list = [], []
    for m_val, (x0, x1, y0, y1) in zip(block_means, block_boxes):
        if uniform_complexity:
            step = s_mid
        elif m_val > q_high:
            step = s_high
        elif m_val > q_low:
            step = s_mid
        else:
            step = s_low

        bw, bh = x1 - x0, y1 - y0
        local_y, local_x = np.mgrid[
            step // 2:bh:step, step // 2:bw:step
        ].reshape(2, -1)

        if local_x.size == 0:
            local_x = np.array([bw // 2], dtype=np.int64)
            local_y = np.array([bh // 2], dtype=np.int64)

        xs_list.append(np.clip(x0 + local_x, 0, W - 1))
        ys_list.append(np.clip(y0 + local_y, 0, H - 1))

    xs = np.concatenate(xs_list).astype(np.int64)
    ys = np.concatenate(ys_list).astype(np.int64)
    flat_idx = np.unique(ys * W + xs)
    y_out, x_out = np.unravel_index(flat_idx, (H, W))
    return np.stack([x_out, y_out], axis=1)


def save_pair0_visuals(
    img1_u8, img2_u8, pts_init, m1_xy, m2_xy, out_dir,
    title_prefix="Block", max_lines=150
):
    H1, W1 = img1_u8.shape[:2]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.imshow(img1_u8)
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
    sample_block_adaptive_xy(
        rgb, bsize=block_size,
        s_high=stride_high, s_mid=stride_mid, s_low=stride_low
    )
    for rgb in rgb_list
]

# make_pairs(..., symmetrize=True) may contain both (i, j) and (j, i).
# sparse global alignment processes each unordered image pair only once here.
# Keep the first occurrence so the hook follows the actual processing order.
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

print(f"Number of pairs: {len(expected_pairs)}")
print(f"Adaptive query points per image: {[len(x) for x in precomputed_xy]}")


# -----------------------------
# Hooks for adaptive matching
# -----------------------------
current_pair = {"i1": 0, "i2": 1, "step": 0, "pair_seq": 0}

orig_extract = sga.extract_correspondences
orig_fast_nn = sga.fast_reciprocal_NNs

match_stats = {
    "calls": 0,
    "total_queries": 0,
    "total_matches": 0,
    "total_final_pair_matches": 0,
    "match_time_sec": 0.0,
    "viz_saved": False,
}


def hooked_extract_correspondences(
    feats, qonfs, subsample=8, device=None, ptmap_key="pred_desc"
):
    seq = current_pair["pair_seq"]
    if seq >= len(expected_pairs):
        raise AssertionError(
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
        raise AssertionError(
            f"Expected 4 fast_reciprocal_NNs calls for pair {(i1, i2)}, "
            f"got {current_pair['step']}"
        )

    # extract_correspondences returns (xy1, xy2, confidence).
    match_stats["total_final_pair_matches"] += int(len(result[2]))
    return result


def hooked_fast_nn(
    feat1, feat2, subsample_or_initxy1=8, ret_xy=False, **kwargs
):
    step = current_pair["step"]
    if step >= 4:
        raise AssertionError(
            f"More than 4 fast_reciprocal_NNs calls for pair "
            f"{(current_pair['i1'], current_pair['i2'])}"
        )

    # extract_correspondences calls the matcher in this order:
    # 1) feat11 -> feat21 (image i1 as query)
    # 2) feat21 -> feat11 (image i2 as query)
    # 3) feat12 -> feat22 (image i1 as query)
    # 4) feat22 -> feat12 (image i2 as query)
    img_idx = current_pair["i1"] if (step % 2 == 0) else current_pair["i2"]
    current_pair["step"] += 1

    if not (0 <= img_idx < len(precomputed_xy)):
        raise IndexError(f"Invalid image index for adaptive points: {img_idx}")

    pts_init = precomputed_xy[img_idx]
    H1, W1 = feat1.shape[:2]
    image_shape = rgb_list[img_idx].shape[:2]

    if (H1, W1) != image_shape:
        raise RuntimeError(
            f"Feature/image resolution mismatch for image {img_idx}: "
            f"feature={(H1, W1)}, image={image_shape}. "
            "Adaptive coordinates must be transformed to feature-map scale."
        )

    valid = (
        (pts_init[:, 0] >= 0) & (pts_init[:, 0] < W1) &
        (pts_init[:, 1] >= 0) & (pts_init[:, 1] < H1)
    )
    pts_init_valid = pts_init[valid]
    if len(pts_init_valid) == 0:
        raise RuntimeError(
            f"No valid adaptive query points for image {img_idx}"
        )

    init_tuple = (pts_init_valid[:, 0], pts_init_valid[:, 1])

    # Synchronize before and after the timed region to avoid including
    # previously queued CUDA work in this matcher measurement.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = orig_fast_nn(
        feat1, feat2,
        subsample_or_initxy1=init_tuple,
        ret_xy=ret_xy,
        **kwargs
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    n_matches = int(len(result[0]))
    match_stats["calls"] += 1
    match_stats["total_queries"] += int(len(pts_init_valid))
    match_stats["total_matches"] += n_matches
    match_stats["match_time_sec"] += dt

    # Save visualization for the first query direction of the first pair.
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
            title_prefix="Block Adaptive"
        )
        match_stats["viz_saved"] = True

    return result


sga.extract_correspondences = hooked_extract_correspondences
sga.fast_reciprocal_NNs = hooked_fast_nn


# -----------------------------
# Run reconstruction
# -----------------------------
cache_dir = os.path.join(output_dir, "cache")
output_abs = os.path.abspath(output_dir)
cache_abs = os.path.abspath(cache_dir)

if not cache_abs.startswith(output_abs + os.sep):
    raise RuntimeError(
        f"Refusing to remove cache outside OUTPUT_DIR: {cache_abs}"
    )

if os.path.exists(cache_dir):
    print(f"Removing previous cache: {cache_dir}")
    shutil.rmtree(cache_dir)

print("Starting sparse global alignment and reconstruction...")
t_start = time.perf_counter()

scene = sga.sparse_global_alignment(
    image_list, pairs, cache_dir, model,
    subsample=base_subsample,
    device=device,
    lr1=lr1, niter1=niter1,
    lr2=lr2, niter2=niter2
)

# With a fresh cache, every pair should have gone through extract_correspondences.
expected_calls = len(expected_pairs) * 4
if current_pair["pair_seq"] != len(expected_pairs):
    raise RuntimeError(
        f"Pair processing count mismatch: processed={current_pair['pair_seq']}, "
        f"expected={len(expected_pairs)}"
    )
if match_stats["calls"] != expected_calls:
    raise RuntimeError(
        f"Matcher call count mismatch: calls={match_stats['calls']}, "
        f"expected={expected_calls}"
    )

print("Extracting dense 3D points...")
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

if len(merged_pts) != len(merged_cols):
    raise RuntimeError(
        f"Merged point/color count mismatch: {len(merged_pts)} vs {len(merged_cols)}"
    )

ply_path = os.path.join(output_dir, "recon_dense.ply")
saved_ply_points = save_ply(ply_path, merged_pts, merged_cols)
reconstruction_export_time = time.perf_counter() - t_start


# -----------------------------
# Save metrics
# -----------------------------
metrics = {
    "mode": "block_adaptive",
    "params": {
        "block_size": block_size,
        "adaptive_strides": [stride_high, stride_mid, stride_low],
        "base_subsample": base_subsample,
        "conf_thresh": conf_thresh,
        "lr1": lr1,
        "niter1": niter1,
        "lr2": lr2,
        "niter2": niter2,
    },
    "num_images": len(image_list),
    "num_pairs": len(expected_pairs),
    "images": image_list,
    "nn_calls": match_stats["calls"],
    "total_query_points": match_stats["total_queries"],
    "raw_reciprocal_matches_sum": match_stats["total_matches"],
    "final_merged_matches_sum": match_stats["total_final_pair_matches"],
    "raw_matches_per_query": round(
        match_stats["total_matches"] / max(1, match_stats["total_queries"]), 4
    ),
    "match_time_sec": round(match_stats["match_time_sec"], 4),
    "reconstruction_export_time_sec": round(reconstruction_export_time, 4),
    "dense_ply_points": saved_ply_points,
    "visualization_saved": match_stats["viz_saved"],
}

metrics_path = os.path.join(output_dir, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(
    f"Done [BLOCK]: "
    f"raw_matches={match_stats['total_matches']}, "
    f"final_pair_matches={match_stats['total_final_pair_matches']}, "
    f"queries={match_stats['total_queries']}, "
    f"match_time={match_stats['match_time_sec']:.3f}s, "
    f"PLY_points={saved_ply_points}, "
    f"reconstruction_export={reconstruction_export_time:.2f}s"
)
print(f"PLY: {ply_path}")
print(f"Metrics: {metrics_path}")
PY
