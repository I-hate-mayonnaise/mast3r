#!/bin/bash
#SBATCH --job-name=mast3r-recon-fixed
#SBATCH --output=logs/recon_fixed_%j.out
#SBATCH --error=logs/recon_fixed_%j.err

set -euo pipefail
cd /exps/umemura/mast3r
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

export SUBSAMPLE="${SUBSAMPLE:-8}"
export CONF_THRESH="${CONF_THRESH:-1.5}"
export LR1="${LR1:-0.07}"
export NITER1="${NITER1:-300}"
export LR2="${LR2:-0.01}"
export NITER2="${NITER2:-300}"
export BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-outputs/dtu_scan1/recon_fixed}"
export OUTPUT_DIR="${OUTPUT_DIR:-${BASE_OUTPUT_ROOT}/${SUBSAMPLE}}"
export IMAGES="${IMAGES:-/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_001_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_002_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_003_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_004_max.png,/exps/umemura/datasets/dtu/SampleSet/MVS_Data/Rectified/scan1/rect_005_max.png}"

mkdir -p logs "$OUTPUT_DIR"

echo "===== Job Information ====="
echo "Mode: FIXED"
echo "SUBSAMPLE=$SUBSAMPLE"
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

# ---------------------------------------------------------------------
# Configuration and validation
# ---------------------------------------------------------------------
checkpoint = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
device = "cuda"

subsample = int(os.environ.get("SUBSAMPLE", "8"))
conf_thresh = float(os.environ.get("CONF_THRESH", "1.5"))
lr1 = float(os.environ.get("LR1", "0.07"))
niter1 = int(os.environ.get("NITER1", "300"))
lr2 = float(os.environ.get("LR2", "0.01"))
niter2 = int(os.environ.get("NITER2", "300"))
output_dir = os.environ.get("OUTPUT_DIR", f"outputs/dtu_scan1/recon_fixed/{subsample}")
raw_images = os.environ.get("IMAGES", "")

if subsample <= 0:
    raise ValueError(f"SUBSAMPLE must be > 0, got {subsample}")
if niter1 < 0 or niter2 < 0:
    raise ValueError("NITER1 and NITER2 must be >= 0")
if not os.path.isfile(checkpoint):
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available, but this experiment requires a GPU.")

image_list = [p.strip() for p in raw_images.split(",") if p.strip()]
if len(image_list) < 2:
    raise ValueError("Please specify at least 2 images in IMAGES.")
for path in image_list:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input image not found: {path}")

os.makedirs(output_dir, exist_ok=True)

def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def save_ply(path, points, colors=None):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    mask = np.isfinite(points).all(axis=1)
    points = points[mask]

    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8)
        if colors.ndim != 2 or colors.shape[1] != 3:
            raise ValueError(f"colors must have shape (N, 3), got {colors.shape}")
        if len(colors) != len(mask):
            raise ValueError(f"Color/point count mismatch: {len(colors)} vs {len(mask)}")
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

def save_pair0_visuals(
    img1_u8, img2_u8, pts_init_img, m1_xy_img, m2_xy_img,
    out_dir, title_prefix="Fixed", max_lines=150
):
    H1, W1 = img1_u8.shape[:2]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.imshow(img1_u8)
    if len(pts_init_img):
        ax.scatter(
            pts_init_img[:, 0], pts_init_img[:, 1],
            s=4, c="cyan", alpha=0.8
        )
    ax.set_title(f"Query Init Points - {title_prefix} (n={len(pts_init_img)})")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "init_points_pair0.png"), bbox_inches="tight")
    plt.close(fig)

    canvas = np.concatenate([img1_u8, img2_u8], axis=1)
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    ax.imshow(canvas)
    n_m = len(m1_xy_img)
    if n_m > 0:
        step = max(1, n_m // max_lines)
        sub1 = m1_xy_img[::step][:max_lines]
        sub2 = m2_xy_img[::step][:max_lines]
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

# ---------------------------------------------------------------------
# Load model and images
# ---------------------------------------------------------------------
print(f"SUBSAMPLE={subsample}, CONF_THRESH={conf_thresh}")
print(f"Number of input images: {len(image_list)}")

print("Loading MASt3R model...")
model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device)
model.eval()

print("Loading images...")
imgs = load_images(image_list, size=512)
if len(imgs) != len(image_list):
    raise RuntimeError(
        f"Loaded image count mismatch: loaded={len(imgs)}, requested={len(image_list)}"
    )

scene_graph = "complete" if len(imgs) > 2 else "swin-1"
pairs = make_pairs(
    imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True
)

# make_pairs(symmetrize=True) can contain both (i, j) and (j, i).
# sparse_global_alignment processes one entry per unordered image pair.
# Keep the first encountered orientation, preserving pair traversal order.
expected_pairs = []
seen_pairs = set()

for im1, im2 in pairs:
    idx1 = int(im1["idx"])
    idx2 = int(im2["idx"])
    key = tuple(sorted((idx1, idx2)))

    if key not in seen_pairs:
        seen_pairs.add(key)
        expected_pairs.append((idx1, idx2))

if len(expected_pairs) == 0:
    raise RuntimeError("No image pairs were generated.")

rgb_list = [
    np.clip(
        (im["img"][0].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255.0,
        0, 255
    ).astype(np.uint8)
    for im in imgs
]

for idx1, idx2 in expected_pairs:
    if not (0 <= idx1 < len(rgb_list) and 0 <= idx2 < len(rgb_list)):
        raise IndexError(
            f"Pair image index out of range: ({idx1}, {idx2}), "
            f"number of loaded images={len(rgb_list)}"
        )

print(f"Number of generated pairs: {len(pairs)}")
print(f"Number of unique pairs to track: {len(expected_pairs)}")
print("Tracked pair order:")
for i, (idx1, idx2) in enumerate(expected_pairs):
    print(f"  {i}: {idx1} -> {idx2}")

# ---------------------------------------------------------------------
# Instrument correspondence extraction and reciprocal NN matching
# ---------------------------------------------------------------------
current_pair = {
    "i1": 0,
    "i2": 1,
    "step": 0,
    "pair_seq": 0,
}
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

    idx1, idx2 = expected_pairs[seq]
    current_pair["i1"] = idx1
    current_pair["i2"] = idx2
    current_pair["step"] = 0
    current_pair["pair_seq"] += 1

    result = orig_extract(
        feats, qonfs, subsample=subsample, device=device, ptmap_key=ptmap_key
    )

    if current_pair["step"] != 4:
        raise RuntimeError(
            "Expected 4 fast_reciprocal_NNs calls per pair, "
            f"got {current_pair['step']} for pair {idx1}->{idx2}"
        )

    # result[2] is the merged correspondence index/result structure
    try:
        merged_count = int(len(result[2]))
    except Exception:
        merged_count = None
    match_stats["merged_pair_matches"].append({
        "pair": [idx1, idx2],
        "count": merged_count,
    })
    return result

def hooked_fast_nn(
    feat1, feat2, subsample_or_initxy1=8, ret_xy=False, **kwargs
):
    step = current_pair["step"]
    if step >= 4:
        raise RuntimeError(
            f"More than 4 matcher calls for pair "
            f"{current_pair['i1']}->{current_pair['i2']}"
        )

    # The first and third calls query image i1; the second and fourth query i2.
    img_idx = current_pair["i1"] if (step % 2 == 0) else current_pair["i2"]
    current_pair["step"] += 1

    H1, W1 = feat1.shape[:2]
    H2, W2 = feat2.shape[:2]

    # Generate the same fixed grid as fast_reciprocal_NNs(subsample=...).
    ys, xs = np.mgrid[subsample // 2:H1:subsample, subsample // 2:W1:subsample]
    pts_init_feat = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1)

    if img_idx >= len(rgb_list):
        raise IndexError(f"Invalid image index for matcher: {img_idx}")

    img_h, img_w = rgb_list[img_idx].shape[:2]
    scale_x = img_w / float(W1)
    scale_y = img_h / float(H1)

    # Synchronize before and after timing because CUDA execution is asynchronous.
    cuda_sync()
    t0 = time.perf_counter()
    res = orig_fast_nn(
        feat1, feat2,
        subsample_or_initxy1=subsample,
        ret_xy=ret_xy,
        **kwargs
    )
    cuda_sync()
    dt = time.perf_counter() - t0

    n_m = int(len(res[0]))
    n_q = int(len(pts_init_feat))
    match_stats["calls"] += 1
    match_stats["total_queries"] += n_q
    match_stats["total_matches"] += n_m
    match_stats["match_time_sec"] += dt
    match_stats["raw_matches_per_query"].append({
        "pair": [current_pair["i1"], current_pair["i2"]],
        "step": step,
        "query_image": img_idx,
        "queries": n_q,
        "matches": n_m,
        "match_time_sec": round(dt, 6),
    })

    # Save only the first query direction of the first processed pair.
    if (
        not match_stats["viz_saved"]
        and current_pair["pair_seq"] == 1
        and step == 0
    ):
        if ret_xy:
            m1_xy_feat = np.asarray(res[0], dtype=np.float32)
            m2_xy_feat = np.asarray(res[1], dtype=np.float32)
        else:
            idx1_arr = np.asarray(res[0])
            idx2_arr = np.asarray(res[1])
            y1, x1 = np.unravel_index(idx1_arr, (H1, W1))
            y2, x2 = np.unravel_index(idx2_arr, (H2, W2))
            m1_xy_feat = np.stack([x1, y1], axis=1).astype(np.float32)
            m2_xy_feat = np.stack([x2, y2], axis=1).astype(np.float32)

        # Convert feature-map coordinates to the corresponding resized-image pixels.
        m1_xy_img = m1_xy_feat * np.array([scale_x, scale_y], dtype=np.float32)
        m2_xy_img = m2_xy_feat * np.array(
            [img_w / float(W2), img_h / float(H2)], dtype=np.float32
        )
        pts_init_img = pts_init_feat * np.array(
            [scale_x, scale_y], dtype=np.float32
        )

        # For the first call, feat1 corresponds to the first image of this pair.
        pair_idx1, pair_idx2 = expected_pairs[0]
        save_pair0_visuals(
            rgb_list[pair_idx1],
            rgb_list[pair_idx2],
            pts_init_img,
            m1_xy_img,
            m2_xy_img,
            output_dir,
            title_prefix=f"Fixed({subsample})",
        )
        match_stats["viz_saved"] = True

    return res

sga.extract_correspondences = hooked_extract_correspondences
sga.fast_reciprocal_NNs = hooked_fast_nn

# ---------------------------------------------------------------------
# Run sparse global alignment and reconstruction
# ---------------------------------------------------------------------
cache_dir = os.path.join(output_dir, "cache")
abs_output = os.path.abspath(output_dir)
abs_cache = os.path.abspath(cache_dir)
if abs_cache == abs_output or not abs_cache.startswith(abs_output + os.sep):
    raise RuntimeError(f"Unsafe cache directory path: {cache_dir}")

if os.path.exists(cache_dir):
    print(f"Removing previous cache: {cache_dir}")
    shutil.rmtree(cache_dir)

print("Starting sparse global alignment and reconstruction...")
cuda_sync()
t_start = time.perf_counter()

scene = sga.sparse_global_alignment(
    image_list, pairs, cache_dir, model,
    subsample=subsample,
    device=device,
    lr1=lr1,
    niter1=niter1,
    lr2=lr2,
    niter2=niter2,
)

cuda_sync()

if current_pair["pair_seq"] != len(expected_pairs):
    raise RuntimeError(
        "Pair processing count mismatch: "
        f"processed={current_pair['pair_seq']}, expected={len(expected_pairs)}"
    )

expected_calls = len(expected_pairs) * 4
if match_stats["calls"] != expected_calls:
    raise RuntimeError(
        f"Matcher call count mismatch: got {match_stats['calls']}, "
        f"expected {expected_calls}"
    )

print("Extracting dense 3D points...")
cuda_sync()
t_export_start = time.perf_counter()

im_poses = scene.get_im_poses().detach().cpu().numpy()
np.save(os.path.join(output_dir, "poses.npy"), im_poses)

pts3d, _, confs = scene.get_dense_pts3d(clean_depth=True)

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

merged_pts = np.concatenate(all_pts, axis=0) if all_pts else np.empty((0, 3), dtype=np.float32)
merged_cols = np.concatenate(all_cols, axis=0) if all_cols else np.empty((0, 3), dtype=np.uint8)

ply_path = os.path.join(output_dir, "recon_dense.ply")
saved_ply_points = save_ply(ply_path, merged_pts, merged_cols)

cuda_sync()
now = time.perf_counter()
reconstruction_export_time = now - t_export_start
total_pipeline_time = now - t_start

metrics = {
    "mode": "fixed",
    "params": {
        "subsample": subsample,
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
    f"Done [FIXED]: raw_matches={match_stats['total_matches']}, "
    f"final_pair_matches={metrics['final_merged_matches_sum']}, "
    f"queries={match_stats['total_queries']}, "
    f"match_time={match_stats['match_time_sec']:.3f}s, "
    f"PLY_points={saved_ply_points}, "
    f"reconstruction_export={reconstruction_export_time:.2f}s"
)
print(f"PLY: {ply_path}")
print(f"Metrics: {metrics_path}")
PY
