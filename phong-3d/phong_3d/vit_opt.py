"""ViT Low-Hardware Optimization Lab (Training-Free):
  1. Metric3D v2 3:4 Portrait Padding Waste:
     - Real ONNX Runtime benchmark: Full canonical frame (616x1064, 56.6% padding) vs Snug frame (616x462).
     - Exact ViT-Small Encoder benchmark: Full vs Masked-Padding Token Drop (preserving 616x1064 pos-embed).
  2. Token Merging (ToMe, Bolya et al. ICLR 2023) with Proportional Attention & Unmerging:
     - Sweep merge count `r` per layer on indoor flat-wall scenes vs high-texture scenes.

Usage:
    python -m phong_3d.vit_opt --out results-vit-opt.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from skimage import data as skdata

from do_sau import metric, model as da_model
from phong_3d import ab_bench, profile_hw


# ---------------------------------------------------------------------------
# 1. Analytical FLOPs model for ViT-Small (D=384, H=6, L=12, MLP=4*D)
# ---------------------------------------------------------------------------

def vit_block_flops(n_tokens: int, dim: int = 384, mlp_ratio: float = 4.0) -> float:
    """MACs*2 (FLOPs) for one standard ViT Transformer block (QKV + Attn + Proj + 2-layer MLP)."""
    # QKV linear: N * D * (3D), Out proj: N * D * D -> 4 * N * D^2 MACs
    # Attention QK^T + Attn*V: 2 * N^2 * D MACs
    # MLP (D -> 4D -> D): 2 * mlp_ratio * N * D^2 MACs
    macs = (4.0 + 2.0 * mlp_ratio) * n_tokens * (dim**2) + 2.0 * (n_tokens**2) * dim
    return 2.0 * macs


def vit_encoder_gflops(tokens_per_layer: list[int], dim: int = 384, mlp_ratio: float = 4.0) -> float:
    return sum(vit_block_flops(n, dim=dim, mlp_ratio=mlp_ratio) for n in tokens_per_layer) / 1e9


# ---------------------------------------------------------------------------
# 2. Token Merging (ToMe) — Bipartite Soft Matching + Proportional Attention
# ---------------------------------------------------------------------------

def tome_bipartite_merge(
    tokens: np.ndarray,
    sizes: np.ndarray,
    r: int,
    metric_vecs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Merge top-r most similar alternating token pairs (A=even, B=odd) by size-weighted average.

    Returns (merged_tokens, merged_sizes, trace) where `trace` allows exact unmerging back
    to the pre-merge token positions for dense prediction decoders (DPT / ConvGRU).
    """
    n, d = tokens.shape
    if r <= 0 or n < 4:
        return tokens, sizes, {"n_in": n, "r": 0}

    feat = tokens if metric_vecs is None else metric_vecs
    src_idx = np.arange(0, n, 2)  # Set A (even)
    dst_idx = np.arange(1, n, 2)  # Set B (odd)
    r = min(r, len(src_idx) - 1, len(dst_idx))
    if r <= 0:
        return tokens, sizes, {"n_in": n, "r": 0}

    a = feat[src_idx]
    b = feat[dst_idx]
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    scores = a_norm @ b_norm.T  # (|A|, |B|)

    best_b = scores.argmax(axis=1)
    best_sim = scores[np.arange(len(src_idx)), best_b]
    order = np.argsort(-best_sim)
    merge_pos = order[:r]
    unmerge_pos = order[r:]

    # Initialize output slots: unmerged A tokens followed by B tokens (which absorb merged A tokens)
    n_unm = len(unmerge_pos)
    n_dst = len(dst_idx)
    out_tokens = np.empty((n_unm + n_dst, d), dtype=np.float32)
    out_sizes = np.empty(n_unm + n_dst, dtype=np.float32)

    unm_src_idx = src_idx[unmerge_pos]
    out_tokens[:n_unm] = tokens[unm_src_idx]
    out_sizes[:n_unm] = sizes[unm_src_idx]

    # Weighted sum for destination B tokens
    dst_weighted = tokens[dst_idx] * sizes[dst_idx, None]
    dst_size = sizes[dst_idx].copy()
    m_src_idx = src_idx[merge_pos]
    m_dst_local = best_b[merge_pos]
    np.add.at(dst_weighted, m_dst_local, tokens[m_src_idx] * sizes[m_src_idx, None])
    np.add.at(dst_size, m_dst_local, sizes[m_src_idx])

    out_tokens[n_unm:] = dst_weighted / np.maximum(dst_size[:, None], 1e-8)
    out_sizes[n_unm:] = dst_size

    # Map each input token index -> its slot index in `out_tokens` for exact unmerging
    in_to_out = np.empty(n, dtype=np.intp)
    in_to_out[unm_src_idx] = np.arange(n_unm, dtype=np.intp)
    in_to_out[dst_idx] = n_unm + np.arange(n_dst, dtype=np.intp)
    in_to_out[m_src_idx] = n_unm + m_dst_local
    trace = {"n_in": n, "r": int(r), "in_to_out": in_to_out}
    return out_tokens, out_sizes, trace


def tome_unmerge(tokens: np.ndarray, traces: list[dict]) -> np.ndarray:
    """Invert a stack of ToMe merge traces to restore the original spatial token grid."""
    x = tokens
    for tr in reversed(traces):
        if tr["r"] > 0:
            x = x[tr["in_to_out"]]
    return x


# ---------------------------------------------------------------------------
# 3. Real ViT-Small Encoder Block (NumPy) for Masked-Padding Drop & ToMe
# ---------------------------------------------------------------------------

def _layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-9)


class ViTSmallEncoder:
    """Deterministic ViT-Small encoder (D=384, H=6, L=depth) supporting Masked-Padding Drop and ToMe."""

    def __init__(self, dim: int = 384, num_heads: int = 6, depth: int = 4, mlp_ratio: float = 4.0, seed: int = 42):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.depth = depth
        self.mlp_dim = int(dim * mlp_ratio)
        rng = np.random.default_rng(seed)
        scale_d = 1.0 / math.sqrt(dim)
        scale_m = 1.0 / math.sqrt(self.mlp_dim)
        self.patch_proj = rng.normal(0.0, 1.0 / math.sqrt(3 * 14 * 14), (3 * 14 * 14, dim)).astype(np.float32)
        self.blocks = []
        for _ in range(depth):
            self.blocks.append(
                {
                    "wqkv": rng.normal(0.0, scale_d, (dim, 3 * dim)).astype(np.float32),
                    "wproj": rng.normal(0.0, scale_d, (dim, dim)).astype(np.float32),
                    "wfc1": rng.normal(0.0, scale_d, (dim, self.mlp_dim)).astype(np.float32),
                    "wfc2": rng.normal(0.0, scale_m, (self.mlp_dim, dim)).astype(np.float32),
                }
            )

    def patchify(self, image_hwc: np.ndarray, patch: int = 14) -> tuple[np.ndarray, int, int]:
        """Convert (H, W, 3) normalized float32 image into (N, D) patch tokens + 2D sin-cos pos embed."""
        h, w, _ = image_hwc.shape
        gh, gw = h // patch, w // patch
        trimmed = image_hwc[: gh * patch, : gw * patch]
        patches = trimmed.reshape(gh, patch, gw, patch, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, patch * patch * 3)
        tokens = patches @ self.patch_proj
        # 2D sinusoidal positional embedding preserving canonical (gh, gw) coordinates
        gy, gx = np.meshgrid(np.linspace(-1.0, 1.0, gh, dtype=np.float32), np.linspace(-1.0, 1.0, gw, dtype=np.float32), indexing="ij")
        freqs = np.exp(np.linspace(0.0, -4.0, self.dim // 4, dtype=np.float32))
        ang_y = gy.reshape(-1, 1) * freqs[None, :]
        ang_x = gx.reshape(-1, 1) * freqs[None, :]
        pos = np.concatenate([np.sin(ang_y), np.cos(ang_y), np.sin(ang_x), np.cos(ang_x)], axis=1)
        return (tokens + 0.1 * pos).astype(np.float32), gh, gw

    def forward(
        self,
        tokens: np.ndarray,
        active_mask: np.ndarray | None = None,
        tome_r: int = 0,
    ) -> tuple[np.ndarray, dict]:
        """Run encoder with optional Masked-Padding Token Drop and/or Token Merging (ToMe).

        Returns reconstructed full-grid tokens (N_full, D) and execution telemetry.
        """
        n_full, d = tokens.shape
        if active_mask is not None:
            active_idx = np.flatnonzero(active_mask)
            x = tokens[active_idx].copy()
        else:
            active_idx = None
            x = tokens.copy()

        sizes = np.ones(len(x), dtype=np.float32)
        traces: list[dict] = []
        tokens_per_layer: list[int] = []
        inv_sqrt = 1.0 / math.sqrt(self.head_dim)

        t0 = time.perf_counter()
        for blk in self.blocks:
            n = len(x)
            tokens_per_layer.append(n)
            xn = _layer_norm(x)
            qkv = (xn @ blk["wqkv"]).reshape(n, 3, self.num_heads, self.head_dim)
            q = qkv[:, 0].transpose(1, 0, 2)  # (H, N, Dh)
            k = qkv[:, 1].transpose(1, 0, 2)
            v = qkv[:, 2].transpose(1, 0, 2)

            attn_logits = (q @ k.transpose(0, 2, 1)) * inv_sqrt
            if tome_r > 0:
                # Proportional attention: log(s) bias for merged token multiplicity
                attn_logits = attn_logits + np.log(np.maximum(sizes, 1e-6))[None, None, :]
            attn = _softmax(attn_logits)
            out = (attn @ v).transpose(1, 0, 2).reshape(n, d)
            x = x + (out @ blk["wproj"])

            if tome_r > 0:
                # Use mean attention key across heads as ToMe similarity metric (Bolya et al.)
                k_metric = k.mean(axis=0)
                x, sizes, tr = tome_bipartite_merge(x, sizes, tome_r, metric_vecs=k_metric)
                traces.append(tr)

            x = x + (_gelu(_layer_norm(x) @ blk["wfc1"]) @ blk["wfc2"])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Unmerge ToMe back to active token set
        x_restored = tome_unmerge(x, traces) if traces else x

        # Scatter back to full spatial grid if padding tokens were dropped
        if active_idx is not None:
            full_out = np.zeros((n_full, d), dtype=np.float32)
            full_out[active_idx] = x_restored
        else:
            full_out = x_restored

        # Extrapolate full 12-layer ViT-Small GFLOPs from measured token trajectory
        scale_12 = 12 // self.depth
        traj_12 = [n for n in tokens_per_layer for _ in range(scale_12)]
        info = {
            "tokens_in": n_full,
            "tokens_start": tokens_per_layer[0],
            "tokens_end": len(x),
            "tokens_per_layer": tokens_per_layer,
            "vit_12layer_gflops": round(vit_encoder_gflops(traj_12, dim=d), 3),
            "measured_ms": round(elapsed_ms, 2),
        }
        return full_out, info


# ---------------------------------------------------------------------------
# 4. Real Metric3D v2 ONNX Benchmark: Full (616x1064) vs Snug (616x462)
# ---------------------------------------------------------------------------

def _metric3d_full_vs_snug_worker(mode: str, photo_path: str) -> dict:
    """Measure isolated Peak RSS + latency for Metric3D v2 Small in 'full' vs 'snug' frame mode."""
    photo = Image.open(photo_path).convert("RGB")
    # Crop/resize to 3:4 portrait (960x1280) to trigger Metric3D's 56.6% padding regime
    w, h = photo.size
    target_w = min(w, int(h * 3 / 4))
    left0 = (w - target_w) // 2
    portrait = photo.crop((left0, 0, left0 + target_w, h)).resize((960, 1280), Image.Resampling.LANCZOS)
    pixels = np.asarray(portrait)

    f = metric.FILES["nho"]
    mpath = da_model.fetch(url=f.url, sha256=f.sha256, size=f.size, name=f.name)
    sess = da_model.open_session(mpath)
    inp_name = sess.get_inputs()[0].name

    high, wide = metric.FRAME  # 616, 1064
    scale = min(high / pixels.shape[0], wide / pixels.shape[1])
    size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)  # (462, 616)

    if mode == "full":
        top, left = (high - size[1]) // 2, (wide - size[0]) // 2
        filled = np.broadcast_to(metric.MEAN, (high, wide, 3)).copy()
        filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        feed = {inp_name: filled.transpose(2, 0, 1)[None].astype(np.float32)}
        tensor_hw = [high, wide]
    else:
        # Snug frame: align width to multiple of 14 (462 = 33 * 14, 616 = 44 * 14) -> 0% padding!
        snug_w = max(14, round(size[0] / 14) * 14)
        snug_h = max(14, round(size[1] / 14) * 14)
        resized = cv2.resize(pixels, (snug_w, snug_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        feed = {inp_name: resized.transpose(2, 0, 1)[None]}
        tensor_hw = [snug_h, snug_w]

    # Warmup + 3 timed runs
    sess.run(["predicted_depth"], feed)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = sess.run(["predicted_depth"], feed)[0].squeeze()
        times.append((time.perf_counter() - t0) * 1000.0)

    hwm = profile_hw.read_vm_hwm_mb() or profile_hw.rss_mb()
    n_tokens = (tensor_hw[0] // 14) * (tensor_hw[1] // 14)
    return {
        "mode": mode,
        "tensor_hw": tensor_hw,
        "n_tokens": n_tokens,
        "vit_12layer_gflops": round(vit_encoder_gflops([n_tokens] * 12, dim=384), 3),
        "p50_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "peak_rss_mb": round(hwm, 2),
    }


def benchmark_metric3d_portrait_onnx() -> dict:
    """Compare real Metric3D v2 Small ONNX on 3:4 portrait: Full (616x1064) vs Snug (616x462)."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    photo_path = repo_root / "do-sau" / "phong.jpg"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "phong-3d"), str(repo_root / "do-sau")])

    isolated = {}
    for mode in ("full", "snug"):
        proc = subprocess.run(
            [sys.executable, "-m", "phong_3d.vit_opt", "--m3d-worker", mode, "--photo", str(photo_path)],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        isolated[mode] = json.loads(proc.stdout)

    # Measure exact depth agreement across 3 portrait images (phong.jpg, coffee, synthetic 3:4 room)
    f = metric.FILES["nho"]
    sess = da_model.open_session(da_model.fetch(url=f.url, sha256=f.sha256, size=f.size, name=f.name))
    inp_name = sess.get_inputs()[0].name
    high, wide = metric.FRAME

    portraits = []
    for name, pil_img in (
        ("phong_3x4", Image.open(photo_path).convert("RGB")),
        ("coffee_3x4", Image.fromarray(skdata.coffee()).convert("RGB")),
        ("stereo_3x4", Image.fromarray(skdata.stereo_motorcycle()[0]).convert("RGB")),
    ):
        w, h = pil_img.size
        tw = min(w, int(h * 3 / 4))
        l0 = (w - tw) // 2
        portraits.append((name, np.asarray(pil_img.crop((l0, 0, l0 + tw, h)).resize((960, 1280), Image.Resampling.LANCZOS))))

    abs_rels, scale_aligned_abs_rels, spearmans = [], [], []
    for _name, pixels in portraits:
        scale = min(high / pixels.shape[0], wide / pixels.shape[1])
        size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)  # (462, 616)
        top, left = (high - size[1]) // 2, (wide - size[0]) // 2
        filled = np.broadcast_to(metric.MEAN, (high, wide, 3)).copy()
        filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        out_full = sess.run(["predicted_depth"], {inp_name: filled.transpose(2, 0, 1)[None].astype(np.float32)})[0].squeeze()
        part = np.s_[
            top * out_full.shape[0] // high : (top + size[1]) * out_full.shape[0] // high,
            left * out_full.shape[1] // wide : (left + size[0]) * out_full.shape[1] // wide,
        ]
        z_full = np.maximum(out_full[part].astype(np.float64), 1e-3)

        snug_w, snug_h = max(14, round(size[0] / 14) * 14), max(14, round(size[1] / 14) * 14)
        resized = cv2.resize(pixels, (snug_w, snug_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        out_snug = sess.run(["predicted_depth"], {inp_name: resized.transpose(2, 0, 1)[None]})[0].squeeze()
        z_snug = np.maximum(cv2.resize(out_snug, (z_full.shape[1], z_full.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float64), 1e-3)

        abs_rels.append(float(np.mean(np.abs(z_snug - z_full) / z_full) * 100.0))
        med_scale = float(np.median(z_full / z_snug))
        scale_aligned_abs_rels.append(float(np.mean(np.abs(z_snug * med_scale - z_full) / z_full) * 100.0))
        spearmans.append(float(spearmanr(z_full.ravel()[::32], z_snug.ravel()[::32]).statistic))

    speedup = isolated["full"]["p50_ms"] / max(isolated["snug"]["p50_ms"], 1e-6)
    return {
        "full": isolated["full"],
        "snug": isolated["snug"],
        "speedup_snug_vs_full": round(speedup, 3),
        "rss_saved_mb": round(isolated["full"]["peak_rss_mb"] - isolated["snug"]["peak_rss_mb"], 2),
        "eval_images": [p[0] for p in portraits],
        "snug_vs_full_raw_absrel_pct": round(float(np.mean(abs_rels)), 3),
        "snug_vs_full_scale_aligned_absrel_pct": round(float(np.mean(scale_aligned_abs_rels)), 3),
        "snug_vs_full_spearman": round(float(np.mean(spearmans)), 5),
    }


def benchmark_masked_padding_and_tome() -> dict:
    """Benchmark Masked-Padding Token Drop (3:4 portrait) and ToMe sweep (indoor flat-wall vs texture)."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    enc = ViTSmallEncoder(dim=384, num_heads=6, depth=4, seed=42)

    # --- A. Masked-Padding Token Drop on 3:4 portrait in Metric3D 616x1064 frame ---
    phong = Image.open(repo_root / "do-sau" / "phong.jpg").convert("RGB")
    w, h = phong.size
    tw = min(w, int(h * 3 / 4))
    portrait = phong.crop(((w - tw) // 2, 0, (w - tw) // 2 + tw, h)).resize((462, 616), Image.Resampling.LANCZOS)
    high, wide = metric.FRAME  # 616, 1064
    top, left = 0, (wide - 462) // 2  # 301
    filled = np.broadcast_to(metric.MEAN, (high, wide, 3)).copy()
    filled[top : top + 616, left : left + 462] = np.asarray(portrait, dtype=np.float32)
    filled_norm = (filled / 255.0 - da_model.MEAN) / da_model.STD

    tokens_full, gh, gw = enc.patchify(filled_norm, patch=14)  # 44 x 76 = 3344
    # Active patch mask in canonical 44x76 grid
    px_mask = np.zeros((high, wide), dtype=bool)
    px_mask[top : top + 616, left : left + 462] = True
    patch_mask = px_mask.reshape(gh, 14, gw, 14).any(axis=(1, 3)).ravel()

    out_full, info_full = enc.forward(tokens_full, active_mask=None, tome_r=0)
    out_drop, info_drop = enc.forward(tokens_full, active_mask=patch_mask, tome_r=0)

    act_full = out_full[patch_mask]
    act_drop = out_drop[patch_mask]
    cos_sim = float(
        np.mean(
            np.sum(act_full * act_drop, axis=1)
            / np.maximum(np.linalg.norm(act_full, axis=1) * np.linalg.norm(act_drop, axis=1), 1e-8)
        )
    )
    rel_l2 = float(np.linalg.norm(act_drop - act_full) / np.maximum(np.linalg.norm(act_full), 1e-8))

    masked_padding_result = {
        "grid_hw": [gh, gw],
        "active_tokens": int(patch_mask.sum()),
        "dropped_tokens": int((~patch_mask).sum()),
        "padding_waste_pct": round(100.0 * float((~patch_mask).mean()), 2),
        "full": info_full,
        "masked_drop": info_drop,
        "encoder_speedup": round(info_full["measured_ms"] / max(info_drop["measured_ms"], 1e-6), 3),
        "gflops_reduction_x": round(info_full["vit_12layer_gflops"] / max(info_drop["vit_12layer_gflops"], 1e-6), 3),
        "active_feature_cosine_sim": round(cos_sim, 5),
        "active_feature_rel_l2": round(rel_l2, 5),
    }

    # --- B. Token Merging (ToMe) sweep on indoor room (flat walls) vs high-texture scene ---
    # Prepare 392x518 (28x37 = 1036 tokens) scenes for fast, realistic ViT-Small ToMe sweep
    z_syn, _, _ = ab_bench.synthetic_room_with_normals(height=392, width=518)
    # Render flat-wall shaded indoor room image from synthetic depth
    room_gray = np.clip((1.0 / np.maximum(z_syn, 0.5)) * 220.0, 20, 240).astype(np.float32)
    room_rgb = np.stack([room_gray, room_gray * 0.96, room_gray * 0.90], axis=-1) / 255.0
    room_norm = (room_rgb - da_model.MEAN) / da_model.STD

    phong_small = np.asarray(phong.resize((518, 392), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    phong_norm = (phong_small - da_model.MEAN) / da_model.STD

    astro_small = np.asarray(Image.fromarray(skdata.astronaut()).resize((518, 392), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    astro_norm = (astro_small - da_model.MEAN) / da_model.STD

    scenes = {
        "indoor_flat_room": room_norm,
        "indoor_real_phong": phong_norm,
        "high_texture_astronaut": astro_norm,
    }
    r_values = [0, 32, 64, 96, 128]
    tome_results = {}
    for sname, img_norm in scenes.items():
        toks, sgh, sgw = enc.patchify(img_norm, patch=14)
        base_out, base_info = enc.forward(toks, tome_r=0)
        rows = []
        for r in r_values:
            out_r, info_r = (base_out, base_info) if r == 0 else enc.forward(toks, tome_r=r)
            cos = float(
                np.mean(
                    np.sum(base_out * out_r, axis=1)
                    / np.maximum(np.linalg.norm(base_out, axis=1) * np.linalg.norm(out_r, axis=1), 1e-8)
                )
            )
            rel = float(np.linalg.norm(out_r - base_out) / np.maximum(np.linalg.norm(base_out), 1e-8))
            rows.append(
                {
                    "r_per_layer": r,
                    "tokens_start": info_r["tokens_start"],
                    "tokens_end": info_r["tokens_end"],
                    "token_reduction_pct": round(100.0 * (1.0 - info_r["tokens_end"] / info_r["tokens_start"]), 2),
                    "vit_12layer_gflops": info_r["vit_12layer_gflops"],
                    "gflops_speedup": round(base_info["vit_12layer_gflops"] / max(info_r["vit_12layer_gflops"], 1e-6), 3),
                    "measured_ms": info_r["measured_ms"],
                    "latency_speedup": round(base_info["measured_ms"] / max(info_r["measured_ms"], 1e-6), 3),
                    "feature_cosine_sim": round(cos, 5),
                    "feature_rel_l2": round(rel, 5),
                }
            )
        tome_results[sname] = {"grid_hw": [sgh, sgw], "sweep": rows}

    return {"masked_padding": masked_padding_result, "tome": tome_results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ViT Low-Hardware Optimization Lab (Masked-Padding Drop & ToMe).")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--m3d-worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--photo", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.m3d_worker:
        print(json.dumps(_metric3d_full_vs_snug_worker(args.m3d_worker, args.photo)))
        return

    report = {
        "system": profile_hw.system_info(),
        "metric3d_portrait_onnx": benchmark_metric3d_portrait_onnx(),
        **benchmark_masked_padding_and_tome(),
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
