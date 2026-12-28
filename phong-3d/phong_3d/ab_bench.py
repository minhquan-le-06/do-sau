"""A/B Benchmarks 2 & 3:
  - A/B 2: Metric3D `predicted_normal` vs finite-difference normals in `do_sau.room.walls` / `upright`.
  - A/B 3: Tiled vs Dense RootSIFT matching in `phong_3d.join.shared` (Peak RSS, latency, bit-exactness).

Usage:
    python -m phong_3d.ab_bench --out results-ab.json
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
from scipy.spatial.transform import Rotation

from do_sau import metric, model as da_model, room as room_mod
from phong_3d import join, profile_hw


def synthetic_room_with_normals(
    height: int = 480,
    width: int = 640,
    focal: tuple[float, float] = (0.9, 0.9),
    half: tuple[float, float, float] = (2.5, 1.4, 3.0),
    at: tuple[float, float, float] = (0.0, 0.0, -1.5),
    yaw_deg: float = 35.0,
    pitch_deg: float = 8.0,
    roll_deg: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render an exact synthetic box room with ground-truth depth, unit normals (camera frame), and true UP vector."""
    turn = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()
    ray_cam = room_mod.points(np.ones((height, width), dtype=np.float64), focal)
    ray_room = ray_cam @ turn.T
    at_arr = np.array(at, dtype=np.float64)
    half_arr = np.array(half, dtype=np.float64)
    with np.errstate(divide="ignore"):
        t_pos = (half_arr - at_arr) / ray_room
        t_neg = (-half_arr - at_arr) / ray_room
        away = np.where(ray_room > 0, t_pos, t_neg)
    axis = away.argmin(-1)
    z = away.min(-1).astype(np.float32)

    # True inward surface normals in room frame, then transformed into camera frame
    sign_hit = np.where(np.take_along_axis(ray_room, axis[..., None], -1)[..., 0] > 0, -1.0, 1.0)
    n_room = np.zeros((height, width, 3), dtype=np.float64)
    for k in range(3):
        n_room[..., k] = np.where(axis == k, sign_hit, 0.0)
    n_cam = (n_room @ turn).astype(np.float32)
    true_up_cam = (np.array([0.0, -1.0, 0.0]) @ turn).astype(np.float64)
    return z, n_cam, true_up_cam


def bench_normals_synthetic(noise_levels: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.04)) -> list[dict]:
    """Compare finite-difference vs direct surface normals across realistic spatially-correlated depth noise."""
    focal = (0.9, 0.9)
    z_clean, n_true, true_up = synthetic_room_with_normals(focal=focal)
    rng = np.random.default_rng(123)
    rows = []
    for sigma in noise_levels:
        if sigma > 0:
            raw_noise = rng.normal(0.0, 1.0, z_clean.shape).astype(np.float32)
            # Spatially correlated waviness (blur sigma=4 px) mimicking real monocular depth ripples
            smooth_noise = cv2.GaussianBlur(raw_noise, (0, 0), 4.0)
            smooth_noise = smooth_noise / max(float(smooth_noise.std()), 1e-6) * sigma
            z_noisy = np.maximum(z_clean * (1.0 + smooth_noise), 0.1).astype(np.float32)
            # Simulate predicted_normal having small realistic angular noise (~3 deg) independent of depth ripples
            n_pred = n_true + rng.normal(0.0, 0.05, n_true.shape).astype(np.float32)
            n_pred /= np.maximum(np.linalg.norm(n_pred, axis=-1, keepdims=True), 1e-9)
        else:
            z_noisy = z_clean
            n_pred = n_true

        t0 = time.perf_counter()
        w_fd = room_mod.walls(z_noisy, focal, seed=0, normals=None)
        t_fd = (time.perf_counter() - t0) * 1000.0
        up_fd, _ = room_mod.upright(z_noisy, focal, w_fd)
        err_fd = float(np.degrees(np.arccos(np.clip(abs(up_fd @ true_up), 0.0, 1.0))))
        cov_fd = float(sum(m.sum() for m in w_fd) / z_clean.size * 100.0)

        t0 = time.perf_counter()
        w_pn = room_mod.walls(z_noisy, focal, seed=0, normals=n_pred)
        t_pn = (time.perf_counter() - t0) * 1000.0
        up_pn, _ = room_mod.upright(z_noisy, focal, w_pn)
        err_pn = float(np.degrees(np.arccos(np.clip(abs(up_pn @ true_up), 0.0, 1.0))))
        cov_pn = float(sum(m.sum() for m in w_pn) / z_clean.size * 100.0)

        rows.append(
            {
                "depth_noise_sigma": sigma,
                "fd_walls": len(w_fd),
                "fd_coverage_pct": round(cov_fd, 2),
                "fd_up_err_deg": round(err_fd, 3),
                "fd_ms": round(t_fd, 2),
                "pred_normal_walls": len(w_pn),
                "pred_normal_coverage_pct": round(cov_pn, 2),
                "pred_normal_up_err_deg": round(err_pn, 3),
                "pred_normal_ms": round(t_pn, 2),
            }
        )
    return rows


def bench_metric3d_predicted_normal_real() -> dict:
    """Measure real Metric3D v2 Small overhead and normal alignment on do-sau/phong.jpg."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    photo_path = repo_root / "do-sau" / "phong.jpg"
    photo = Image.open(photo_path).convert("RGB")
    f = metric.FILES["nho"]
    mpath = da_model.fetch(url=f.url, sha256=f.sha256, size=f.size, name=f.name)
    sess = da_model.open_session(mpath)
    inp_name = sess.get_inputs()[0].name

    pixels = np.asarray(photo)
    high, wide = metric.FRAME
    scale = min(high / pixels.shape[0], wide / pixels.shape[1])
    size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)
    top, left = (high - size[1]) // 2, (wide - size[0]) // 2
    filled = np.broadcast_to(metric.MEAN, (high, wide, 3)).copy()
    filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
    feed = {inp_name: filled.transpose(2, 0, 1)[None].astype(np.float32)}

    # Warmup
    sess.run(["predicted_depth"], feed)
    # Depth-only latency
    t_depth = []
    for _ in range(3):
        t0 = time.perf_counter()
        out_d = sess.run(["predicted_depth"], feed)[0].squeeze()
        t_depth.append((time.perf_counter() - t0) * 1000.0)
    # Depth + Normal + Confidence latency
    t_both = []
    for _ in range(3):
        t0 = time.perf_counter()
        out_d2, out_n, out_c = sess.run(["predicted_depth", "predicted_normal", "normal_confidence"], feed)
        t_both.append((time.perf_counter() - t0) * 1000.0)

    out_d = out_d2.squeeze()
    out_n = out_n[0].transpose(1, 2, 0)  # H, W, 3
    part = np.s_[
        top * out_d.shape[0] // high : (top + size[1]) * out_d.shape[0] // high,
        left * out_d.shape[1] // wide : (left + size[0]) * out_d.shape[1] // wide,
    ]
    z_crop = np.maximum(out_d[part].astype(np.float32), 1e-3) * size[1] / metric.CANONICAL
    n_crop = out_n[part].astype(np.float32)

    height, width = (max(16, round(side * metric.LONGEST / max(z_crop.shape))) for side in z_crop.shape)
    focal = 0.9
    z = cv2.resize(z_crop, (width, height), interpolation=cv2.INTER_LINEAR) * np.float32(focal)
    n_res = cv2.resize(n_crop, (width, height), interpolation=cv2.INTER_LINEAR)
    # Metric3D camera normals use OpenGL/right-up-back or right-down-away; align sign to camera-facing finite diff
    p = room_mod.points(z, (focal, focal))
    soft = cv2.blur(np.nan_to_num(p).astype(np.float32), (7, 7))
    right, below = np.zeros_like(soft), np.zeros_like(soft)
    right[:, 6:-6] = soft[:, 12:] - soft[:, :-12]
    below[6:-6] = soft[12:] - soft[:-12]
    fd_n = np.cross(right, below)
    fd_n /= np.maximum(np.linalg.norm(fd_n, axis=-1, keepdims=True), 1e-9)
    n_res /= np.maximum(np.linalg.norm(n_res, axis=-1, keepdims=True), 1e-9)
    # Determine per-axis sign convention that aligns Metric3D predicted_normal to room.py camera frame
    axis_signs = [1.0 if float(np.mean(fd_n[10:-10, 10:-10, k] * n_res[10:-10, 10:-10, k])) >= 0 else -1.0 for k in range(3)]
    n_aligned = n_res * np.array(axis_signs, dtype=np.float32)
    cos_sim = np.sum(fd_n[10:-10, 10:-10] * n_aligned[10:-10, 10:-10], axis=-1)
    median_angle_deg = float(np.degrees(np.arccos(np.clip(np.median(cos_sim), -1.0, 1.0))))

    t0 = time.perf_counter()
    w_fd = room_mod.walls(z, (focal, focal), seed=0, normals=None)
    fd_walls_ms = (time.perf_counter() - t0) * 1000.0
    up_fd, _ = room_mod.upright(z, (focal, focal), w_fd)

    t0 = time.perf_counter()
    w_pn = room_mod.walls(z, (focal, focal), seed=0, normals=n_aligned)
    pn_walls_ms = (time.perf_counter() - t0) * 1000.0
    up_pn, _ = room_mod.upright(z, (focal, focal), w_pn)
    up_diff_deg = float(np.degrees(np.arccos(np.clip(abs(up_fd @ up_pn), 0.0, 1.0))))

    return {
        "photo": photo_path.name,
        "ort_depth_only_p50_ms": round(float(np.median(t_depth)), 2),
        "ort_depth_and_normal_p50_ms": round(float(np.median(t_both)), 2),
        "ort_normal_overhead_ms": round(float(np.median(t_both) - np.median(t_depth)), 2),
        "axis_signs_to_room_frame": axis_signs,
        "median_normal_angle_diff_deg": round(median_angle_deg, 2),
        "fd_walls_count": len(w_fd),
        "fd_walls_coverage_pct": round(float(sum(m.sum() for m in w_fd) / z.size * 100.0), 2),
        "fd_walls_ms": round(fd_walls_ms, 2),
        "pn_walls_count": len(w_pn),
        "pn_walls_coverage_pct": round(float(sum(m.sum() for m in w_pn) / z.size * 100.0), 2),
        "pn_walls_ms": round(pn_walls_ms, 2),
        "upright_diff_deg": round(up_diff_deg, 3),
    }


def _dense_shared(one_looks: np.ndarray, other_looks: np.ndarray) -> np.ndarray:
    likeness = one_looks @ other_looks.T
    best = np.argpartition(-likeness, 1, axis=1)[:, :2]
    rows = np.arange(len(best))
    swap = likeness[rows, best[:, 0]] < likeness[rows, best[:, 1]]
    best[swap] = best[swap][:, ::-1]
    first, second = (np.sqrt(np.maximum(2 - 2 * likeness[rows, best[:, i]], 0)) for i in (0, 1))
    good = (first < 0.8 * second) & (likeness.argmax(0)[best[:, 0]] == rows)
    return np.stack([rows[good], best[good, 0]], 1)


def _join_worker(mode: str, n: int, chunk: int) -> dict:
    rng = np.random.default_rng(99)
    # Create synthetic RootSIFT descriptors (unit-norm positive vectors with ~500 true matches)
    base = np.abs(rng.standard_normal((n, 128)).astype(np.float32))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    other = np.abs(rng.standard_normal((n, 128)).astype(np.float32))
    other[:500] = base[:500] + rng.normal(0.0, 0.02, (500, 128)).astype(np.float32)
    other = np.maximum(other, 0.0)
    other /= np.linalg.norm(other, axis=1, keepdims=True)

    class _Dummy:
        def __init__(self, looks):
            self.at = np.zeros((len(looks), 2), dtype=np.float32)
            self.looks = looks

    v1, v2 = _Dummy(base), _Dummy(other)
    rss_before = profile_hw.rss_mb()
    t0 = time.perf_counter()
    if mode == "dense":
        pairs = _dense_shared(v1.looks, v2.looks)
    else:
        pairs = join.shared(v1, v2, chunk=chunk)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    hwm = profile_hw.read_vm_hwm_mb() or profile_hw.rss_mb()
    return {
        "mode": mode,
        "n_keypoints": n,
        "chunk": chunk,
        "matches": int(len(pairs)),
        "latency_ms": round(dt_ms, 2),
        "rss_before_mb": round(rss_before, 2),
        "peak_rss_mb": round(hwm, 2),
        "peak_delta_mb": round(hwm - rss_before, 2),
    }


def bench_join_tiled(n: int = 6000) -> dict:
    """Verify bit-exactness and measure isolated Peak RSS & latency for dense vs tiled matching."""
    # 1. Bit-exactness check in current process
    rng = np.random.default_rng(99)
    a = np.abs(rng.standard_normal((1500, 128)).astype(np.float32))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.abs(rng.standard_normal((1500, 128)).astype(np.float32))
    b[:300] = a[:300] + rng.normal(0.0, 0.02, (300, 128)).astype(np.float32)
    b = np.maximum(b, 0.0)
    b /= np.linalg.norm(b, axis=1, keepdims=True)

    class _Dummy:
        def __init__(self, looks):
            self.at = np.zeros((len(looks), 2), dtype=np.float32)
            self.looks = looks

    ref = _dense_shared(a, b)
    tiled = join.shared(_Dummy(a), _Dummy(b), chunk=256)
    bit_exact = bool(np.array_equal(ref, tiled))

    # 2. Isolated Peak RSS subprocess benchmarks at n=6000
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "phong-3d"), str(repo_root / "do-sau")])
    runs = []
    for mode, chunk in (("dense", 0), ("tiled", 256), ("tiled", 512), ("tiled", 1024)):
        proc = subprocess.run(
            [sys.executable, "-m", "phong_3d.ab_bench", "--join-worker", mode, "--n", str(n), "--chunk", str(chunk)],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        runs.append(json.loads(proc.stdout))
    return {"bit_exact": bit_exact, "runs": runs}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="A/B benchmarks for Metric3D normals and join.py tiled matching.")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--join-worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, default=6000, help=argparse.SUPPRESS)
    parser.add_argument("--chunk", type=int, default=512, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.join_worker:
        print(json.dumps(_join_worker(args.join_worker, args.n, args.chunk)))
        return

    report = {
        "system": profile_hw.system_info(),
        "normals_synthetic": bench_normals_synthetic(),
        "normals_real_metric3d": bench_metric3d_predicted_normal_real(),
        "join_tiled": bench_join_tiled(6000),
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
