import os
import re
import glob
import json
import time
import numpy as np
import scipy.io as sio
from scipy.linalg import rq
from scipy.spatial import cKDTree

DTU_ROOT = "/exps/umemura/datasets/dtu/SampleSet/MVS_Data"
CALIB_DIR = os.path.join(DTU_ROOT, "Calibration/cal18")
STL_PATH = os.path.join(DTU_ROOT, "Points/stl/stl001_total.ply")
MASK_PATH = os.path.join(DTU_ROOT, "ObsMask/ObsMask1_10.mat")
PLANE_PATH = os.path.join(DTU_ROOT, "ObsMask/Plane1.mat")
CACHE_PATH = "/exps/umemura/mast3r/outputs/dtu_scan1/gt_scan1_cache.npz"


def load_ply_xyz(path):
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="strict").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        n_verts = 0
        fmt = "ascii"
        props = []
        in_vertex = False
        for line in header_lines:
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    n_verts = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                props.append((parts[1], parts[2]))

        if fmt == "ascii":
            raw = f.read().decode("ascii")
            lines = raw.splitlines()[:n_verts]
            arr = np.fromstring(" ".join(lines), sep=" ", dtype=np.float64)
            return arr.reshape(n_verts, len(props))[:, :3]
        elif fmt == "binary_little_endian":
            type_map = {
                "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
                "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
                "float": "f4", "float32": "f4",
                "double": "f8", "float64": "f8",
            }
            dt = np.dtype([(name, "<" + type_map[t]) for t, name in props])
            arr = np.fromfile(f, dtype=dt, count=n_verts)
            return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")


def decompose_projection_matrix(P):
    """Decompose 3x4 projection matrix P = K [R | t] into K, R (w2c), t (w2c), and camera center C_w."""
    M = P[:, :3]
    K, R = rq(M)
    # Enforce positive diagonal entries on K
    T_sign = np.diag(np.sign(np.diag(K)))
    T_sign[T_sign == 0] = 1.0
    K = K @ T_sign
    R = T_sign @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    t = np.linalg.solve(K, P[:, 3])
    C_w = -(R.T @ t)
    z_w = R.T[:, 2]  # optical axis +Z in world (STL) frame
    return C_w, z_w


def reduce_pts_haa(pts, dst=0.2, seed=42):
    """Exact reproduction of reducePts_haa.m."""
    n_points = len(pts)
    if n_points == 0:
        return pts

    rng = np.random.default_rng(seed)
    rand_ord = rng.permutation(n_points)
    tree = cKDTree(pts)

    keep = np.ones(n_points, dtype=bool)
    chunk_size = 200_000
    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        order_chunk = rand_ord[start:end]
        active_ids = order_chunk[keep[order_chunk]]
        if len(active_ids) == 0:
            continue
        neighbors_list = tree.query_ball_point(pts[active_ids], r=dst, workers=8)
        for pt_id, nbrs in zip(active_ids, neighbors_list):
            if keep[pt_id]:
                keep[nbrs] = False
                keep[pt_id] = True

    return pts[keep]


def max_dist_cp(q_to_tree, q_from, bb, max_dist=60.0):
    """Exact reproduction of MaxDistCP.m."""
    dist = np.full(len(q_from), max_dist, dtype=np.float64)
    if len(q_from) == 0:
        return dist

    grid_range = np.floor((bb[1] - bb[0]) / max_dist)
    upper_bound = bb[0] + (grid_range + 1.0) * max_dist
    in_bb = np.all((q_from >= bb[0]) & (q_from < upper_bound), axis=1)

    if np.any(in_bb):
        d, _ = q_to_tree.query(q_from[in_bb], k=1, distance_upper_bound=max_dist, workers=8)
        dist[in_bb] = np.where(np.isfinite(d), d, max_dist)
    return dist


def umeyama_sim3(src, dst):
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = np.sum(src_c ** 2) / n
    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / var_src
    t = mu_dst - s * (R @ mu_src)
    return float(s), R, t


def align_cameras_from_pos_files(poses_pred, image_paths):
    c_pred = poses_pred[:, :3, 3]
    z_pred = poses_pred[:, :3, 2]

    c_gt_list, z_gt_list = [], []
    for p in image_paths:
        m = re.search(r"rect_(\d+)_", os.path.basename(p))
        if not m:
            raise ValueError(f"Cannot parse view index from {p}")
        cam_id = int(m.group(1))
        pos_path = os.path.join(CALIB_DIR, f"pos_{cam_id:03d}.txt")
        P = np.loadtxt(pos_path, dtype=np.float64).reshape(3, 4)
        C_w, z_w = decompose_projection_matrix(P)
        c_gt_list.append(C_w)
        z_gt_list.append(z_w)

    c_gt = np.asarray(c_gt_list, dtype=np.float64)
    z_gt = np.asarray(z_gt_list, dtype=np.float64)

    s0, _, _ = umeyama_sim3(c_pred, c_gt)
    step_gt = 200.0
    step_pred = step_gt / max(s0, 1e-8)

    src_pts = np.vstack([c_pred, c_pred + step_pred * z_pred])
    dst_pts = np.vstack([c_gt, c_gt + step_gt * z_gt])
    s, R, t = umeyama_sim3(src_pts, dst_pts)

    c_aligned = s * (c_pred @ R.T) + t
    cam_rmse = float(np.sqrt(np.mean(np.sum((c_aligned - c_gt) ** 2, axis=1))))
    return s, R, t, cam_rmse


def main():
    t0 = time.time()
    mask_data = sio.loadmat(MASK_PATH)
    obs_mask = mask_data["ObsMask"].astype(bool)
    bb = np.asarray(mask_data["BB"], dtype=np.float64)
    res = float(np.asarray(mask_data["Res"]).squeeze())
    plane_P = np.asarray(sio.loadmat(PLANE_PATH)["P"], dtype=np.float64).reshape(4)

    if os.path.isfile(CACHE_PATH):
        q_stl = np.load(CACHE_PATH)["q_stl"]
    else:
        q_stl = load_ply_xyz(STL_PATH)
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        np.savez(CACHE_PATH, q_stl=q_stl)

    stl_above_plane = (q_stl @ plane_P[:3] + plane_P[3]) > 0
    q_stl_above = q_stl[stl_above_plane]
    stl_tree = cKDTree(q_stl)
    print(f"Loaded GT ({len(q_stl):,} total / {len(q_stl_above):,} above plane) in {time.time() - t0:.2f}s", flush=True)

    pose_files = sorted(glob.glob("/exps/umemura/mast3r/outputs/dtu_scan1/**/poses.npy", recursive=True))
    if not pose_files:
        print("No poses.npy found.")
        return

    rows = []
    for pose_path in pose_files:
        ts = time.time()
        out_dir = os.path.dirname(pose_path)
        ply_path = os.path.join(out_dir, "recon_dense.ply")
        metrics_path = os.path.join(out_dir, "metrics.json")
        if not (os.path.isfile(ply_path) and os.path.isfile(metrics_path)):
            continue

        with open(metrics_path) as f:
            m = json.load(f)

        mode = m.get("mode", os.path.basename(os.path.dirname(out_dir)))
        cfg = os.path.basename(out_dir)

        poses = np.load(pose_path).astype(np.float64)
        s, R, t, cam_rmse = align_cameras_from_pos_files(poses, m["images"])

        pts_pred = load_ply_xyz(ply_path)
        pts_aligned = s * (pts_pred @ R.T) + t
        q_data = reduce_pts_haa(pts_aligned, dst=0.2, seed=42)

        qv = np.floor((q_data - bb[0]) / res + 0.5).astype(np.int64)
        in_bounds = (
            (qv[:, 0] >= 0) & (qv[:, 0] < obs_mask.shape[0]) &
            (qv[:, 1] >= 0) & (qv[:, 1] < obs_mask.shape[1]) &
            (qv[:, 2] >= 0) & (qv[:, 2] < obs_mask.shape[2])
        )
        data_in_mask = np.zeros(len(q_data), dtype=bool)
        valid_idx = np.where(in_bounds)[0]
        data_in_mask[valid_idx] = obs_mask[
            qv[valid_idx, 0], qv[valid_idx, 1], qv[valid_idx, 2]
        ]

        d_data = max_dist_cp(stl_tree, q_data[data_in_mask], bb, max_dist=60.0)
        data_tree = cKDTree(q_data)
        d_stl = max_dist_cp(data_tree, q_stl_above, bb, max_dist=60.0)

        d_data_valid = d_data[d_data < 20.0]
        d_stl_valid = d_stl[d_stl < 20.0]

        acc = float(np.mean(d_data_valid)) if len(d_data_valid) else float("nan")
        comp = float(np.mean(d_stl_valid)) if len(d_stl_valid) else float("nan")
        overall = 0.5 * (acc + comp)

        q = m.get("total_query_points", 0)
        ratio = m.get("overall_raw_match_ratio", m.get("raw_matches_per_query", 0.0))
        mt = m.get("match_time_sec", 0.0)

        rows.append((
            mode, cfg, f"{q:,}", f"{ratio:.4f}", f"{mt:.3f}s",
            f"{cam_rmse:.2f}", f"{acc:.3f}", f"{comp:.3f}", f"{overall:.3f}"
        ))
        print(f"Evaluated {mode}/{cfg} ({len(q_data):,} reduced pts) in {time.time() - ts:.2f}s", flush=True)

    rows.sort(key=lambda x: (x[0], x[2], x[1]))
    hdr = ("Mode", "Config", "Queries", "Ratio", "MatchT", "CamRMSE", "Acc.(mm)", "Comp.(mm)", "Overall")
    widths = [max(len(x) for x in col) for col in zip(hdr, *rows)]
    fmt = " | ".join(f"{{:<{w}}}" if i < 2 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print("\n" + fmt.format(*hdr))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt.format(*r))


if __name__ == "__main__":
    main()
