"""A/B Benchmark 1: mep.onnx Dense vs Sparse-Tile Inference vs Fast Guided Filter.

Evaluates latency, isolated Peak RSS RAM, active-area ratio, and edge-band accuracy
against dense `do_sau.model.edges()` on 1280x960 images.

Usage:
    python -m phong_3d.edge_bench --out results-edge.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
from skimage import data as skdata

from do_sau import imaging, model as da_model
from phong_3d import profile_hw


def depth_edge_gap(depth: np.ndarray, window: int = 21) -> np.ndarray:
    """Local depth range (max - min) in a square window, matching train_edges.py."""
    sq = np.ones((window, window), np.uint8)
    d32 = depth.astype(np.float32, copy=False)
    return cv2.dilate(d32, sq) - cv2.erode(d32, sq)


def fast_guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int = 12, eps: float = 1e-3, subsample: int = 4) -> np.ndarray:
    """He & Sun (2015) Fast Guided Filter (grayscale guide, O(N/s^2) box filters, 0 neural params)."""
    h, w = src.shape
    sh, sw = max(1, h // subsample), max(1, w // subsample)
    I_sub = cv2.resize(guide.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    p_sub = cv2.resize(src.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    r_sub = max(1, radius // subsample)
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    mean_I = cv2.boxFilter(I_sub, -1, ksize)
    mean_p = cv2.boxFilter(p_sub, -1, ksize)
    mean_Ip = cv2.boxFilter(I_sub * p_sub, -1, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I_sub * I_sub, -1, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    mean_a_up = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    mean_b_up = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(mean_a_up * guide + mean_b_up, 0.0, 1.0).astype(np.float32)


def fast_guided_filter_rgb(guide_rgb: np.ndarray, src: np.ndarray, radius: int = 12, eps: float = 1e-3, subsample: int = 4) -> np.ndarray:
    """He & Sun (2015) Fast Guided Filter with 3-channel RGB color guidance (3x3 covariance per pixel)."""
    h, w = src.shape
    sh, sw = max(1, h // subsample), max(1, w // subsample)
    I_sub = cv2.resize(guide_rgb.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    p_sub = cv2.resize(src.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    r_sub = max(1, radius // subsample)
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    I_r, I_g, I_b = I_sub[..., 0], I_sub[..., 1], I_sub[..., 2]
    m_r = cv2.boxFilter(I_r, -1, ksize)
    m_g = cv2.boxFilter(I_g, -1, ksize)
    m_b = cv2.boxFilter(I_b, -1, ksize)
    m_p = cv2.boxFilter(p_sub, -1, ksize)

    cov_rp = cv2.boxFilter(I_r * p_sub, -1, ksize) - m_r * m_p
    cov_gp = cv2.boxFilter(I_g * p_sub, -1, ksize) - m_g * m_p
    cov_bp = cv2.boxFilter(I_b * p_sub, -1, ksize) - m_b * m_p

    v_rr = cv2.boxFilter(I_r * I_r, -1, ksize) - m_r * m_r + eps
    v_rg = cv2.boxFilter(I_r * I_g, -1, ksize) - m_r * m_g
    v_rb = cv2.boxFilter(I_r * I_b, -1, ksize) - m_r * m_b
    v_gg = cv2.boxFilter(I_g * I_g, -1, ksize) - m_g * m_g + eps
    v_gb = cv2.boxFilter(I_g * I_b, -1, ksize) - m_g * m_b
    v_bb = cv2.boxFilter(I_b * I_b, -1, ksize) - m_b * m_b + eps

    # Analytic 3x3 symmetric matrix inverse (Cramer's rule)
    inv_rr = v_gg * v_bb - v_gb * v_gb
    inv_rg = v_rb * v_gb - v_rg * v_bb
    inv_rb = v_rg * v_gb - v_rb * v_gg
    inv_gg = v_rr * v_bb - v_rb * v_rb
    inv_gb = v_rg * v_rb - v_rr * v_gb
    inv_bb = v_rr * v_gg - v_rg * v_rg
    det = np.maximum(v_rr * inv_rr + v_rg * inv_rg + v_rb * inv_rb, 1e-12)

    a_r = (inv_rr * cov_rp + inv_rg * cov_gp + inv_rb * cov_bp) / det
    a_g = (inv_rg * cov_rp + inv_gg * cov_gp + inv_gb * cov_bp) / det
    a_b = (inv_rb * cov_rp + inv_gb * cov_gp + inv_bb * cov_bp) / det
    b = m_p - (a_r * m_r + a_g * m_g + a_b * m_b)

    ma_r = cv2.resize(cv2.boxFilter(a_r, -1, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
    ma_g = cv2.resize(cv2.boxFilter(a_g, -1, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
    ma_b = cv2.resize(cv2.boxFilter(a_b, -1, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
    mb = cv2.resize(cv2.boxFilter(b, -1, ksize), (w, h), interpolation=cv2.INTER_LINEAR)

    q = ma_r * guide_rgb[..., 0] + ma_g * guide_rgb[..., 1] + ma_b * guide_rgb[..., 2] + mb
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def edges_guided_filter(photo: Image.Image, depth: np.ndarray, radius: int = 12, eps: float = 1e-3, subsample: int = 4) -> np.ndarray:
    """Zero-parameter edge matte estimator using local depth contrast + RGB Fast Guided Filter."""
    h, w = depth.shape
    rgb = np.asarray(photo.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255.0
    sq = np.ones((21, 21), np.uint8)
    d32 = depth.astype(np.float32, copy=False)
    near = cv2.dilate(d32, sq)
    far = cv2.erode(d32, sq)
    # Local relative depth position (0 = far side, 1 = near side), sharpened like train_edges.py
    at = (d32 - far) / (near - far + 0.02)
    prior = 1.0 / (1.0 + np.exp(-4.0 * (at - 0.5)))
    return fast_guided_filter_rgb(rgb, prior.astype(np.float32), radius=radius, eps=eps, subsample=subsample)


def edges_sparse_tile(
    photo: Image.Image,
    depth: np.ndarray,
    tile_size: int = 128,
    pad: int = 24,
    gap_threshold: float = 0.05,
    session=None,
) -> tuple[np.ndarray, dict]:
    """Run mep.onnx (static batch=1) only on tiles containing significant depth jumps (gap > gap_threshold).

    Each active tile is cropped with a `pad`-pixel halo to preserve receptive-field context
    and avoid seam artifacts; inactive tiles receive the analytical local-depth prior (0.5).
    """
    if tile_size % 8 != 0 or pad % 8 != 0:
        raise ValueError("tile_size and pad must be multiples of 8 for mep.onnx")
    h, w = depth.shape
    sess = session or da_model._edge_session()
    colours = np.asarray(photo.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255.0
    d32 = depth.astype(np.float32, copy=False)
    gap = depth_edge_gap(d32, window=21)

    pad_h = (-h) % tile_size
    pad_w = (-w) % tile_size
    full_h, full_w = h + pad_h, w + pad_w
    c_pad = np.pad(colours, ((pad, pad + pad_h), (pad, pad + pad_w), (0, 0)), mode="edge")
    d_pad = np.pad(d32, ((pad, pad + pad_h), (pad, pad + pad_w)), mode="edge")

    active_coords: list[tuple[int, int]] = []
    n_rows = full_h // tile_size
    n_cols = full_w // tile_size
    for tr in range(n_rows):
        y0, y1 = tr * tile_size, min((tr + 1) * tile_size, h)
        for tc in range(n_cols):
            x0, x1 = tc * tile_size, min((tc + 1) * tile_size, w)
            if gap[y0:y1, x0:x1].max() > gap_threshold:
                active_coords.append((tr, tc))

    out = np.full((full_h, full_w), 0.5, dtype=np.float32)
    win = tile_size + 2 * pad
    for tr, tc in active_coords:
        y, x = tr * tile_size, tc * tile_size
        p_tile = c_pad[y : y + win, x : x + win].transpose(2, 0, 1)[None]
        d_tile = d_pad[y : y + win, x : x + win][None, None]
        pred = sess.run(None, {"photo": p_tile, "depth": d_tile})[0]
        out[y : y + tile_size, x : x + tile_size] = pred[0, 0, pad : pad + tile_size, pad : pad + tile_size]

    total_tiles = n_rows * n_cols
    stats = {
        "total_tiles": total_tiles,
        "active_tiles": len(active_coords),
        "active_tile_pct": round(100.0 * len(active_coords) / max(total_tiles, 1), 2),
        "edge_pixel_pct": round(100.0 * float((gap > gap_threshold).mean()), 2),
    }
    return out[:h, :w], stats


def _load_bench_samples(target_wh: tuple[int, int] = (1280, 960)) -> list[tuple[str, Image.Image, np.ndarray]]:
    """Load real images, resize to target_wh, and compute Depth Anything V2 depth maps."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    raw_imgs: list[tuple[str, Image.Image]] = []
    for name in ("phong.jpg", "man-hinh.jpg", "nghich.jpg"):
        p = repo_root / "do-sau" / name
        if p.exists():
            raw_imgs.append((name, Image.open(p).convert("RGB")))
    raw_imgs.append(("coffee", Image.fromarray(skdata.coffee()).convert("RGB")))
    raw_imgs.append(("astronaut", Image.fromarray(skdata.astronaut()).convert("RGB")))
    raw_imgs.append(("stereo_left", Image.fromarray(skdata.stereo_motorcycle()[0]).convert("RGB")))

    da_net = da_model.DepthModel(da_model.fetch())
    samples = []
    for name, img in raw_imgs:
        resized = img.resize(target_wh, Image.Resampling.LANCZOS)
        raw, _ = da_net.predict(resized, "vua")
        d01 = imaging.spread(imaging.normalise(raw))
        d_full = cv2.resize(d01, target_wh, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        samples.append((name, resized, d_full))
    return samples


def _measure_peak_rss_worker(method: str, width: int, height: int) -> dict:
    """Measure isolated Peak RSS (VmHWM) for a single method on a synthetic 1280x960 frame."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    photo = Image.fromarray(arr, mode="RGB")
    depth = np.full((height, width), 0.25, dtype=np.float32)
    depth[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 0.85
    if method == "dense":
        da_model.edges(photo, depth)
    elif method == "sparse_128_pad24":
        edges_sparse_tile(photo, depth, tile_size=128, pad=24)
    elif method == "sparse_160_pad24":
        edges_sparse_tile(photo, depth, tile_size=160, pad=24)
    elif method == "sparse_256_pad32":
        edges_sparse_tile(photo, depth, tile_size=256, pad=32)
    elif method == "fast_guided_filter":
        edges_guided_filter(photo, depth)
    hwm = profile_hw.read_vm_hwm_mb()
    return {"peak_rss_mb": round(hwm if hwm is not None else profile_hw.rss_mb(), 2)}


def _isolated_rss(method: str, width: int = 1280, height: int = 960) -> float:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "phong-3d"), str(repo_root / "do-sau")])
    proc = subprocess.run(
        [sys.executable, "-m", "phong_3d.edge_bench", "--rss-worker", method, "--width", str(width), "--height", str(height)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return float(json.loads(proc.stdout)["peak_rss_mb"])


def run_benchmark(width: int = 1280, height: int = 960, repeats: int = 3) -> dict:
    samples = _load_bench_samples((width, height))
    methods = {
        "dense": lambda p, d: (da_model.edges(p, d), {"active_tile_pct": 100.0}),
        "sparse_128_pad24": lambda p, d: edges_sparse_tile(p, d, tile_size=128, pad=24),
        "sparse_160_pad24": lambda p, d: edges_sparse_tile(p, d, tile_size=160, pad=24),
        "sparse_256_pad32": lambda p, d: edges_sparse_tile(p, d, tile_size=256, pad=32),
        "fast_guided_filter": lambda p, d: (edges_guided_filter(p, d), {"active_tile_pct": 100.0}),
    }

    # Reference outputs from dense mep.onnx
    refs = {}
    bands = {}
    for name, photo, depth in samples:
        refs[name] = da_model.edges(photo, depth)
        bands[name] = depth_edge_gap(depth, window=21) > 0.05

    summary = {}
    dense_p50 = None
    for mname, fn in methods.items():
        lat_ms = []
        edge_maes, edge_rmses, edge_ious, active_pcts, edge_px_pcts = [], [], [], [], []
        # Warmup once
        fn(samples[0][1], samples[0][2])
        for name, photo, depth in samples:
            for r in range(repeats):
                t0 = time.perf_counter()
                pred, st = fn(photo, depth)
                dt = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(dt)
                if r == 0:
                    band = bands[name]
                    ref = refs[name]
                    diff = np.abs(pred - ref)
                    edge_maes.append(float(diff[band].mean()) if band.any() else 0.0)
                    edge_rmses.append(float(np.sqrt(np.mean(diff[band] ** 2))) if band.any() else 0.0)
                    p_bin, r_bin = pred[band] > 0.5, ref[band] > 0.5
                    inter = float((p_bin & r_bin).sum())
                    union = float((p_bin | r_bin).sum())
                    edge_ious.append(inter / union if union > 0 else 1.0)
                    active_pcts.append(float(st.get("active_tile_pct", 100.0)))
                    edge_px_pcts.append(float(100.0 * band.mean()))
        arr = np.array(lat_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        if mname == "dense":
            dense_p50 = p50
        summary[mname] = {
            "p50_ms": round(p50, 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(arr.mean()), 2),
            "speedup_vs_dense": round(dense_p50 / p50, 3) if dense_p50 and p50 > 0 else 1.0,
            "peak_rss_mb": _isolated_rss(mname, width, height),
            "active_tile_pct_mean": round(float(np.mean(active_pcts)), 2),
            "edge_pixel_pct_mean": round(float(np.mean(edge_px_pcts)), 2),
            "edge_mae": round(float(np.mean(edge_maes)), 5),
            "edge_rmse": round(float(np.mean(edge_rmses)), 5),
            "edge_iou": round(float(np.mean(edge_ious)), 4),
        }

    return {
        "system": profile_hw.system_info(),
        "resolution": [width, height],
        "sample_names": [s[0] for s in samples],
        "methods": summary,
    }


def format_markdown(report: dict) -> str:
    w, h = report["resolution"]
    lines = [
        f"## Edge Matting A/B Benchmark (`{w}x{h}`, {len(report['sample_names'])} real images)",
        "",
        "| Method | p50 (ms) | p95 (ms) | Speedup | Peak RSS (MB) | Active Tiles (%) | Edge MAE | Edge RMSE | Edge IoU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["methods"].items():
        lines.append(
            f"| {name} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['speedup_vs_dense']:.2f}x | "
            f"{r['peak_rss_mb']:.1f} | {r['active_tile_pct_mean']:.1f}% | "
            f"{r['edge_mae']:.5f} | {r['edge_rmse']:.5f} | {r['edge_iou']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark mep.onnx Dense vs Sparse-Tile vs Fast Guided Filter.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--rss-worker", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.rss_worker:
        print(json.dumps(_measure_peak_rss_worker(args.rss_worker, args.width, args.height)))
        return

    report = run_benchmark(args.width, args.height, args.repeats)
    md = format_markdown(report)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
