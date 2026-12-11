import os
import re
import csv
import glob
import json
import argparse


def parse_block_config(cfg_name):
    parts = [int(x) for x in re.findall(r"\d+", cfg_name)]
    if len(parts) == 4:
        return parts[0], f"{parts[1]}/{parts[2]}/{parts[3]}"
    return -1, cfg_name


def main():
    parser = argparse.ArgumentParser(description="Compare block_adaptive metrics.json files instantly.")
    parser.add_argument("--scan", type=int, default=1, help="DTU scan ID (default: 1)")
    parser.add_argument("--base_dir", type=str, default="/exps/umemura/mast3r/outputs", help="Root outputs directory")
    parser.add_argument("--ref_config", type=str, default="32_6_8_16", help="Reference config for ratio/delta")
    parser.add_argument("--all_modes", action="store_true", help="Include fixed and probabilistic too")
    args = parser.parse_args()

    scan_dir = os.path.join(args.base_dir, f"dtu_scan{args.scan}")
    metric_files = sorted(glob.glob(os.path.join(scan_dir, "**/metrics.json"), recursive=True))

    rows = []
    for mp in metric_files:
        out_dir = os.path.dirname(mp)
        with open(mp) as f:
            m = json.load(f)

        mode = m.get("mode", os.path.basename(os.path.dirname(out_dir)))
        cfg = os.path.basename(out_dir)
        is_block = ("block" in mode.lower()) or ("block" in os.path.basename(os.path.dirname(out_dir)).lower())

        if not args.all_modes and not is_block:
            continue

        queries = int(m.get("total_query_points", 0))
        raw_sum = int(m.get("raw_reciprocal_matches_sum", 0))
        final_sum = int(m.get("final_merged_matches_sum", 0))
        raw_ratio = float(m.get("raw_matches_per_query", m.get("overall_raw_match_ratio", 0.0)))
        final_ratio = (final_sum / queries) if queries > 0 else 0.0
        match_t = float(m.get("match_time_sec", 0.0))
        export_t = float(m.get("reconstruction_export_time_sec", 0.0))
        dense_pts = int(m.get("dense_ply_points", 0))
        q_per_sec = (queries / match_t) if match_t > 0 else 0.0

        blk_size, steps_str = parse_block_config(cfg) if is_block else (0, cfg)
        rows.append({
            "mode": mode,
            "config": cfg,
            "block_size": blk_size,
            "steps": steps_str,
            "queries": queries,
            "raw_matches": raw_sum,
            "final_matches": final_sum,
            "raw_ratio": raw_ratio,
            "final_ratio": final_ratio,
            "match_t": match_t,
            "export_t": export_t,
            "q_per_sec": q_per_sec,
            "dense_pts": dense_pts,
        })

    if not rows:
        print(f"No metrics.json found under {scan_dir}")
        return

    rows.sort(key=lambda r: (r["mode"], -r["block_size"], -r["queries"], r["config"]))
    ref = next((r for r in rows if r["config"] == args.ref_config), rows[0])

    for r in rows:
        r["q_rel"] = r["queries"] / max(ref["queries"], 1)
        r["t_rel"] = r["match_t"] / max(ref["match_t"], 1e-9)
        r["d_raw_ratio"] = r["raw_ratio"] - ref["raw_ratio"]
        r["d_final_ratio"] = r["final_ratio"] - ref["final_ratio"]

    hdr = (
        "Mode", "Config", "Steps", "Queries", f"Q/{ref['config']}",
        "RawMatches", "FinalMatches", "RawRatio", "FinalRatio",
        "MatchT", f"T/{ref['config']}", "Q/sec", "DensePts"
    )
    table = []
    for r in rows:
        table.append((
            r["mode"],
            r["config"],
            r["steps"],
            f"{r['queries']:,}",
            f"{r['q_rel']:.2f}x",
            f"{r['raw_matches']:,}",
            f"{r['final_matches']:,}",
            f"{r['raw_ratio']:.4f}",
            f"{r['final_ratio']:.4f}",
            f"{r['match_t']:.3f}s",
            f"{r['t_rel']:.2f}x",
            f"{r['q_per_sec']:,.0f}",
            f"{r['dense_pts']:,}",
        ))

    widths = [max(len(x) for x in col) for col in zip(hdr, *table)]
    fmt = " | ".join(f"{{:<{w}}}" if i < 3 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print(f"\n=== Metrics Comparison (Scan {args.scan}, Ref: {ref['config']}) ===")
    print(fmt.format(*hdr))
    print("-+-".join("-" * w for w in widths))
    for row in table:
        print(fmt.format(*row))

    csv_path = os.path.join(scan_dir, "metrics_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV -> {csv_path}")


if __name__ == "__main__":
    main()
