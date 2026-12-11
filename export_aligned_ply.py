import os
import re
import glob
import json
import argparse
import numpy as np
from scipy.linalg import rq

DTU_ROOT = "/exps/umemura/datasets/dtu/SampleSet/MVS_Data"
CALIB_DIR = os.path.join(DTU_ROOT, "Calibration/cal18")


def decompose_projection_matrix(P):
    M = P[:, :3]
    K, R = rq(M)
    T_sign = np.diag(np.sign(np.diag(K)))
    T_sign[T_sign == 0] = 1.0
    K = K @ T_sign
    R = T_sign @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    t = np.linalg.solve(K, P[:, 3])
    C_w = -(R.T @ t)
    z_w = R.T[:, 2]
    return C_w, z_w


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
    return umeyama_sim3(src_pts, dst_pts)


def transform_and_save_ply(src_path, dst_path, s, R, t):
    """Transform x,y,z by Sim(3) while preserving RGB colors and other vertex properties."""
    with open(src_path, "rb") as f:
        header_lines = []
        while True:
            raw_line = f.readline()
            line = raw_line.decode("ascii", errors="strict").strip()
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
            arr = np.fromstring(" ".join(lines), sep=" ", dtype=np.float64).reshape(n_verts, len(props))
            pts = arr[:, :3]
            pts_aligned = s * (pts @ R.T) + t
            arr[:, :3] = pts_aligned

            # Write out as binary_little_endian for fast loading in CloudCompare/MeshLab
            has_rgb = len(props) >= 6
            out_header = [
                "ply",
                "format binary_little_endian 1.0",
                f"element vertex {n_verts}",
                "property float x",
                "property float y",
                "property float z",
            ]
            if has_rgb:
                out_header += [
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                ]
                out_dt = np.dtype([
                    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                ])
                out_arr = np.empty(n_verts, dtype=out_dt)
                out_arr["x"], out_arr["y"], out_arr["z"] = pts_aligned[:, 0], pts_aligned[:, 1], pts_aligned[:, 2]
                out_arr["red"] = np.clip(arr[:, 3], 0, 255).astype(np.uint8)
                out_arr["green"] = np.clip(arr[:, 4], 0, 255).astype(np.uint8)
                out_arr["blue"] = np.clip(arr[:, 5], 0, 255).astype(np.uint8)
            else:
                out_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
                out_arr = np.empty(n_verts, dtype=out_dt)
                out_arr["x"], out_arr["y"], out_arr["z"] = pts_aligned[:, 0], pts_aligned[:, 1], pts_aligned[:, 2]
            out_header.append("end_header")

            with open(dst_path, "wb") as out_f:
                out_f.write(("\n".join(out_header) + "\n").encode("ascii"))
                out_arr.tofile(out_f)

        elif fmt == "binary_little_endian":
            type_map = {
                "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
                "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
                "float": "f4", "float32": "f4",
                "double": "f8", "float64": "f8",
            }
            dt = np.dtype([(name, "<" + type_map[t]) for t, name in props])
            arr = np.fromfile(f, dtype=dt, count=n_verts).copy()
            pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
            pts_aligned = s * (pts @ R.T) + t
            arr["x"] = pts_aligned[:, 0].astype(arr["x"].dtype)
            arr["y"] = pts_aligned[:, 1].astype(arr["y"].dtype)
            arr["z"] = pts_aligned[:, 2].astype(arr["z"].dtype)

            with open(dst_path, "wb") as out_f:
                out_f.write(("\n".join(header_lines) + "\n").encode("ascii"))
                arr.tofile(out_f)
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")


def main():
    parser = argparse.ArgumentParser(description="Export Sim(3)-aligned PLY point clouds in DTU GT coordinates.")
    parser.add_argument("--scan", type=int, default=1, help="DTU scan ID (default: 1)")
    parser.add_argument("--base_dir", type=str, default="/exps/umemura/mast3r/outputs", help="Root outputs directory")
    parser.add_argument("--out_name", type=str, default="recon_aligned.ply", help="Output PLY filename")
    args = parser.parse_args()

    scan_dir = os.path.join(args.base_dir, f"dtu_scan{args.scan}")
    pose_files = sorted(glob.glob(os.path.join(scan_dir, "**/poses.npy"), recursive=True))
    if not pose_files:
        print(f"No poses.npy found under {scan_dir}")
        return

    for pose_path in pose_files:
        out_dir = os.path.dirname(pose_path)
        ply_path = os.path.join(out_dir, "recon_dense.ply")
        metrics_path = os.path.join(out_dir, "metrics.json")
        if not (os.path.isfile(ply_path) and os.path.isfile(metrics_path)):
            continue

        with open(metrics_path) as f:
            m = json.load(f)

        poses = np.load(pose_path).astype(np.float64)
        s, R, t = align_cameras_from_pos_files(poses, m["images"])

        dst_ply = os.path.join(out_dir, args.out_name)
        transform_and_save_ply(ply_path, dst_ply, s, R, t)

        # Save Sim(3) matrix as JSON for reproducibility
        sim3_path = os.path.join(out_dir, "sim3_to_gt.json")
        with open(sim3_path, "w") as sf:
            json.dump({"scale": s, "R": R.tolist(), "t": t.tolist()}, sf, indent=2)

        rel_dir = os.path.relpath(out_dir, scan_dir)
        print(f"Saved {rel_dir}/{args.out_name} (scale={s:.3f})")


if __name__ == "__main__":
    main()
