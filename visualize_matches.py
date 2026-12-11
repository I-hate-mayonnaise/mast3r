import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mast3r.utils.path_to_dust3r
from dust3r.utils.image import load_images

DEFAULT_N_VIZ = 40
DEFAULT_BORDER_MARGIN = 3
DEFAULT_LINEWIDTH = 0.8
DEFAULT_MARKERSIZE = 4.0
DEFAULT_IMAGE_SIZE = 512
DEFAULT_INPUT_DIR = "outputs/all_pairs"
DEFAULT_OUTPUT_DIR = "outputs/all_pairs"
DEFAULT_SUFFIX = "_viz_test_matching.png"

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


def tensor_to_image(img):
    """load_imagesの画像テンソルを表示用RGB画像に変換する。"""
    img = img.detach().cpu().float()

    # (1, 3, H, W) -> (H, W, 3)
    if img.ndim == 4:
        img = img[0]

    img = img.permute(1, 2, 0).numpy()

    # 値域を表示可能な [0, 1] にする
    if img.min() < 0:
        img = (img + 1.0) / 2.0

    return np.clip(img, 0, 1)


def filter_matches(matches1, matches2, w1, h1, w2, h2, border_margin=0):
    """画像範囲内（および指定時は画像端マージン内）の対応点を抽出する。"""
    m = max(0, int(border_margin))
    valid0 = (
        (matches1[:, 0] >= m) & (matches1[:, 0] < w1 - m) &
        (matches1[:, 1] >= m) & (matches1[:, 1] < h1 - m)
    )
    valid1 = (
        (matches2[:, 0] >= m) & (matches2[:, 0] < w2 - m) &
        (matches2[:, 1] >= m) & (matches2[:, 1] < h2 - m)
    )
    valid = valid0 & valid1
    return matches1[valid], matches2[valid]


def visualize(
    pair,
    input_dir=DEFAULT_INPUT_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
    n_viz=DEFAULT_N_VIZ,
    border_margin=DEFAULT_BORDER_MARGIN,
    linewidth=DEFAULT_LINEWIDTH,
    markersize=DEFAULT_MARKERSIZE,
    image_size=DEFAULT_IMAGE_SIZE,
    suffix=DEFAULT_SUFFIX,
):
    name = pair["name"]
    npz_path = os.path.join(input_dir, f"{name}_matches.npz")

    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    print(f"\n===== {name} =====")

    data = np.load(npz_path)
    matches1 = np.asarray(data["matches1"])
    matches2 = np.asarray(data["matches2"])

    if matches1.ndim != 2 or matches1.shape[1] != 2:
        raise ValueError(f"Unexpected matches1 shape: {matches1.shape}")
    if matches2.ndim != 2 or matches2.shape[1] != 2:
        raise ValueError(f"Unexpected matches2 shape: {matches2.shape}")
    if len(matches1) != len(matches2):
        raise ValueError("The number of matches does not agree.")

    total = len(matches1)
    if total == 0:
        print(f"[WARN] {name}: no matches in {npz_path}")
        return

    # MASt3Rと同じ前処理で画像を読み込む
    imgs = load_images([pair["image1"], pair["image2"]], size=image_size)
    image1 = tensor_to_image(imgs[0]["img"])
    image2 = tensor_to_image(imgs[1]["img"])

    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    matches1, matches2 = filter_matches(
        matches1, matches2, w1, h1, w2, h2, border_margin=border_margin
    )
    valid_count = len(matches1)

    if valid_count == 0:
        print(f"[WARN] {name}: no valid matches after filtering (border={border_margin})")
        return

    # test_matching.sh と同様に左右画像を高さを揃えて横連結
    img0 = np.pad(
        image1,
        ((0, max(h2 - h1, 0)), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    img1 = np.pad(
        image2,
        ((0, max(h1 - h2, 0)), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    combined = np.concatenate([img0, img1], axis=1)

    k = min(n_viz, valid_count)
    indices = (
        np.array([0], dtype=int)
        if k == 1
        else np.round(np.linspace(0, valid_count - 1, k)).astype(int)
    )

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.imshow(combined)
    ax.axis("off")
    ax.set_title(f"MASt3R matches ({name}): {valid_count} valid correspondences")

    cmap = plt.get_cmap("jet")
    denom = max(k - 1, 1)

    for i, idx in enumerate(indices):
        x0, y0 = matches1[idx]
        x1, y1 = matches2[idx]
        ax.plot(
            [x0, x1 + w1],
            [y0, y1],
            "-+",
            color=cmap(i / denom),
            linewidth=linewidth,
            markersize=markersize,
        )

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{name}{suffix}")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Total matches: {total}")
    print(f"Valid matches (border>={border_margin}px): {valid_count}")
    print(f"Displayed matches: {k}")
    print(f"Saved: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize MASt3R matches in test_matching.sh style."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing <NAME>_matches.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where visualization PNGs will be saved",
    )
    parser.add_argument(
        "--n-viz",
        type=int,
        default=DEFAULT_N_VIZ,
        help="Maximum number of matches to display (default: 40)",
    )
    parser.add_argument(
        "--border-margin",
        type=int,
        default=DEFAULT_BORDER_MARGIN,
        help="Exclude matches within N px from image borders (default: 3; use 0 to disable)",
    )
    parser.add_argument(
        "--linewidth",
        type=float,
        default=DEFAULT_LINEWIDTH,
        help="Line width for match connections (default: 0.8)",
    )
    parser.add_argument(
        "--markersize",
        type=float,
        default=DEFAULT_MARKERSIZE,
        help="Marker size for '+' points (default: 4.0)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Image size passed to load_images (default: 512)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=DEFAULT_SUFFIX,
        help="Output filename suffix (default: _viz_test_matching.png)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for pair in PAIRS:
        visualize(
            pair=pair,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            n_viz=args.n_viz,
            border_margin=args.border_margin,
            linewidth=args.linewidth,
            markersize=args.markersize,
            image_size=args.image_size,
            suffix=args.suffix,
        )
    print("\n===== ALL VISUALIZATIONS COMPLETED =====")