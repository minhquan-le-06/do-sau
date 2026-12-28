"""Quantization & compression lab for ONNX CV models (CPU-only low-hardware).

Compares FP32 vs Dynamic INT8 vs Static INT8 (QDQ) vs Mixed-Precision INT8 on:
  - Depth Anything V2 Small (da2, ~99 MB FP32)
  - mep.onnx edge matting CNN (mep, ~1.2 MB FP32)
  - Metric3D v2 Small (metric3d, ~151 MB FP32)

All temporary quantized .onnx files are written to --work-dir (default /tmp/cv_lab_quant)
so no large binary artifacts pollute git.

Usage:
    python -m phong_3d.quantize --models da2 mep metric3d --out results-quant.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from scipy.stats import spearmanr
from skimage import data as skdata

from do_sau import imaging, metric, model as da_model
from phong_3d import profile_hw


def load_eval_photos() -> list[tuple[str, Image.Image]]:
    """Load a diverse, deterministic set of real RGB images (skimage + repo samples)."""
    photos: list[tuple[str, Image.Image]] = []
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    for name in ("phong.jpg", "man-hinh.jpg", "nghich.jpg"):
        p = repo_root / "do-sau" / name
        if p.exists():
            photos.append((name, Image.open(p).convert("RGB")))

    stereo = skdata.stereo_motorcycle()
    photos.append(("stereo_left", Image.fromarray(stereo[0]).convert("RGB")))
    photos.append(("stereo_right", Image.fromarray(stereo[1]).convert("RGB")))
    for fn_name in ("coffee", "astronaut", "chelsea", "cat"):
        arr = getattr(skdata, fn_name)()
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        photos.append((fn_name, Image.fromarray(arr).convert("RGB")))
    return photos


def _da2_feed(photo: Image.Image, input_name: str, short_side: int = 518) -> dict[str, np.ndarray]:
    size = da_model.input_size(*photo.size, short_side)
    pixels = np.asarray(photo.resize(size, Image.Resampling.BICUBIC), np.float32) / 255.0
    batch = ((pixels - da_model.MEAN) / da_model.STD).transpose(2, 0, 1)[None].astype(np.float32)
    return {input_name: batch}


def _metric3d_feed(photo: Image.Image, input_name: str) -> dict[str, np.ndarray]:
    pixels = np.asarray(photo)
    high, wide = metric.FRAME
    scale = min(high / pixels.shape[0], wide / pixels.shape[1])
    size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)
    top, left = (high - size[1]) // 2, (wide - size[0]) // 2
    filled = np.broadcast_to(metric.MEAN, (high, wide, 3)).copy()
    filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
    return {input_name: filled.transpose(2, 0, 1)[None].astype(np.float32)}


def _mep_feed(photo: Image.Image, depth_01: np.ndarray, max_side: int = 640) -> dict[str, np.ndarray]:
    small = imaging.shrink(photo, max_side)
    w, h = small.size
    d = cv2.resize(depth_01, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    colours = np.asarray(small, np.float32) / 255.0
    room = ((0, -h % 8), (0, -w % 8))
    return {
        "photo": np.pad(colours, (*room, (0, 0)), "edge").transpose(2, 0, 1)[None].astype(np.float32),
        "depth": np.pad(d, room, "edge")[None, None].astype(np.float32),
    }


class ListCalibrationReader(CalibrationDataReader):
    def __init__(self, feeds: list[dict[str, np.ndarray]]):
        self._iter = iter(feeds)

    def get_next(self):
        return next(self._iter, None)


def identify_sensitive_nodes(onnx_path: str | pathlib.Path, kind: str) -> list[str]:
    """Identify first/last sensitive Conv/MatMul/Gemm nodes to keep in FP32 for Mixed-Precision."""
    proto = onnx.load(str(onnx_path), load_external_data=False)
    exclude: list[str] = []
    heavy_nodes = [n for n in proto.graph.node if n.op_type in ("Conv", "MatMul", "Gemm")]
    if kind == "mep":
        # Keep first 2 and last 3 Conv layers (entry + output heads) in FP32
        keep = heavy_nodes[:2] + heavy_nodes[-3:]
        exclude = [n.name for n in keep if n.name]
    else:
        # ViT + DPT (DA2 / Metric3D): keep patch_embed, neck/head/decode/fusion Convs, and first/last 2 MatMuls in FP32
        for n in proto.graph.node:
            lname = (n.name or "").lower()
            if n.op_type == "Conv":
                exclude.append(n.name)
            elif any(k in lname for k in ("patch_embed", "head", "neck", "decode", "depth", "normal", "reassemble", "fusion", "layernorm", "layer_norm")):
                if n.name:
                    exclude.append(n.name)
        matmuls = [n.name for n in proto.graph.node if n.op_type in ("MatMul", "Gemm") and n.name]
        if len(matmuls) >= 4:
            exclude.extend(matmuls[:2])
            exclude.extend(matmuls[-2:])
    # Deduplicate preserving order
    seen = set()
    return [x for x in exclude if x and not (x in seen or seen.add(x))]


def _prepare_for_quant(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    """Run ORT quant_pre_process (shape inference + symbolic optimization), falling back cleanly."""
    try:
        quant_pre_process(str(src), str(dst), skip_symbolic_shape=False, skip_optimization=False)
        return dst
    except Exception:
        try:
            quant_pre_process(str(src), str(dst), skip_symbolic_shape=True, skip_optimization=False)
            return dst
        except Exception:
            return src


def build_quantized_variants(
    fp32_path: pathlib.Path,
    kind: str,
    calib_feeds: list[dict[str, np.ndarray]],
    work_dir: pathlib.Path,
    reuse: bool = False,
) -> dict[str, dict]:
    """Produce Dynamic INT8, Static INT8 QDQ, and Mixed-Precision INT8 ONNX files."""
    work_dir.mkdir(parents=True, exist_ok=True)
    prep_dst = work_dir / f"{kind}_prep.onnx"
    prep_path = prep_dst if (reuse and prep_dst.exists() and prep_dst.stat().st_size > 0) else _prepare_for_quant(fp32_path, prep_dst)
    sensitive = identify_sensitive_nodes(prep_path, kind)
    variants: dict[str, dict] = {"fp32": {"path": fp32_path, "status": "ok", "excluded_nodes": 0}}

    # 1. Dynamic INT8
    dyn_path = work_dir / f"{kind}_dynamic_int8.onnx"
    dyn_ops = ["MatMul", "Gemm"] if kind in ("da2", "metric3d") else ["Conv", "MatMul", "Gemm"]
    if reuse and dyn_path.exists() and dyn_path.stat().st_size > 0:
        variants["dynamic_int8"] = {"path": dyn_path, "status": "ok", "op_types": dyn_ops}
    else:
        try:
            quantize_dynamic(
                str(prep_path),
                str(dyn_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=dyn_ops,
            )
            variants["dynamic_int8"] = {"path": dyn_path, "status": "ok", "op_types": dyn_ops}
        except Exception as exc:
            variants["dynamic_int8"] = {"path": None, "status": f"error: {exc}"}

    # 2. Static INT8 QDQ (full)
    stat_path = work_dir / f"{kind}_static_qdq_int8.onnx"
    if reuse and stat_path.exists() and stat_path.stat().st_size > 0:
        variants["static_int8_qdq"] = {"path": stat_path, "status": "ok"}
    else:
        try:
            quantize_static(
                str(prep_path),
                str(stat_path),
                calibration_data_reader=ListCalibrationReader(calib_feeds),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            )
            variants["static_int8_qdq"] = {"path": stat_path, "status": "ok"}
        except Exception as exc:
            variants["static_int8_qdq"] = {"path": None, "status": f"error: {exc}"}

    # 3. Mixed-Precision (Static QDQ excluding sensitive head/stem layers)
    mix_path = work_dir / f"{kind}_mixed_qdq_int8.onnx"
    if reuse and mix_path.exists() and mix_path.stat().st_size > 0:
        variants["mixed_precision"] = {"path": mix_path, "status": "ok", "excluded_nodes": len(sensitive)}
    else:
        try:
            quantize_static(
                str(prep_path),
                str(mix_path),
                calibration_data_reader=ListCalibrationReader(calib_feeds),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                nodes_to_exclude=sensitive,
            )
            variants["mixed_precision"] = {
                "path": mix_path,
                "status": "ok",
                "excluded_nodes": len(sensitive),
            }
        except Exception as exc:
            variants["mixed_precision"] = {"path": None, "status": f"error: {exc}"}

    return variants


def evaluate_accuracy(
    fp32_path: pathlib.Path,
    cand_path: pathlib.Path,
    kind: str,
    eval_feeds: list[tuple[str, dict[str, np.ndarray]]],
) -> dict:
    """Compare candidate ONNX outputs against FP32 baseline across eval_feeds."""
    out_names = ["predicted_depth"] if kind == "metric3d" else None
    ref_sess, _ = profile_hw.open_ort_session(fp32_path, intra_threads=os.cpu_count() or 1)
    cand_sess, _ = profile_hw.open_ort_session(cand_path, intra_threads=os.cpu_count() or 1)

    spearmans, maes, rmses, abs_rels, edge_maes = [], [], [], [], []
    for _name, feed in eval_feeds:
        ref_out = ref_sess.run(out_names, feed)[0].squeeze().astype(np.float64)
        cand_out = cand_sess.run(out_names, feed)[0].squeeze().astype(np.float64)
        if kind == "da2":
            r_norm = imaging.normalise(ref_out)
            c_norm = imaging.normalise(cand_out)
            diff = c_norm - r_norm
            maes.append(float(np.mean(np.abs(diff))))
            rmses.append(float(np.sqrt(np.mean(diff**2))))
            # Subsample evenly for fast exact Spearman rank correlation
            flat_r, flat_c = ref_out.ravel()[::16], cand_out.ravel()[::16]
            rho = float(spearmanr(flat_r, flat_c).statistic)
            spearmans.append(rho)
        elif kind == "metric3d":
            ref_pos = np.maximum(ref_out, 1e-3)
            cand_pos = np.maximum(cand_out, 1e-3)
            abs_rels.append(float(np.mean(np.abs(cand_pos - ref_pos) / ref_pos)))
            rmses.append(float(np.sqrt(np.mean((cand_pos - ref_pos) ** 2))))
            flat_r, flat_c = ref_pos.ravel()[::32], cand_pos.ravel()[::32]
            spearmans.append(float(spearmanr(flat_r, flat_c).statistic))
        elif kind == "mep":
            diff = np.abs(cand_out - ref_out)
            maes.append(float(np.mean(diff)))
            rmses.append(float(np.sqrt(np.mean(diff**2))))
            depth = feed["depth"][0, 0]
            sq = np.ones((21, 21), np.uint8)
            gap = cv2.dilate(depth, sq) - cv2.erode(depth, sq)
            band = gap > 0.05
            if band.any():
                edge_maes.append(float(np.mean(diff[band])))
    if kind == "da2":
        return {
            "spearman_mean": round(float(np.mean(spearmans)), 5),
            "spearman_min": round(float(np.min(spearmans)), 5),
            "norm_mae": round(float(np.mean(maes)), 5),
            "norm_rmse": round(float(np.mean(rmses)), 5),
        }
    if kind == "metric3d":
        return {
            "spearman_mean": round(float(np.mean(spearmans)), 5),
            "abs_rel_pct": round(float(np.mean(abs_rels) * 100.0), 3),
            "rmse_m": round(float(np.mean(rmses)), 4),
        }
    return {
        "edge_band_mae": round(float(np.mean(edge_maes)), 5) if edge_maes else None,
        "full_mae": round(float(np.mean(maes)), 5),
        "full_rmse": round(float(np.mean(rmses)), 5),
    }


def benchmark_model_quantization(
    kind: str,
    fp32_path: pathlib.Path,
    photos: list[tuple[str, Image.Image]],
    work_dir: pathlib.Path,
    runs: int = 5,
    warmup: int = 2,
    reuse: bool = False,
) -> dict:
    """Run full quantization & Pareto benchmark for one model."""
    ref_sess, _ = profile_hw.open_ort_session(fp32_path, intra_threads=os.cpu_count() or 1)
    inp_name = ref_sess.get_inputs()[0].name

    eval_feeds: list[tuple[str, dict[str, np.ndarray]]] = []
    if kind == "da2":
        for name, img in photos:
            eval_feeds.append((name, _da2_feed(img, inp_name, short_side=518)))
    elif kind == "metric3d":
        for name, img in photos[:4]:  # 4 diverse photos keep runtime reasonable on CPU
            eval_feeds.append((name, _metric3d_feed(img, inp_name)))
    elif kind == "mep":
        da_path = da_model.fetch()
        da_net = da_model.DepthModel(da_path)
        for name, img in photos:
            raw, _ = da_net.predict(img, "nhanh")
            d01 = imaging.spread(imaging.normalise(raw))
            eval_feeds.append((name, _mep_feed(img, d01, max_side=640)))
    del ref_sess

    # Use up to 6 diverse feeds for static calibration (2 for Metric3D to keep CPU runtime practical)
    calib_limit = 2 if kind == "metric3d" else 6
    calib_feeds = [f for _, f in eval_feeds[:calib_limit]]
    variants = build_quantized_variants(fp32_path, kind, calib_feeds, work_dir, reuse=reuse)

    results = {}
    fp32_size = fp32_path.stat().st_size / (1024.0 * 1024.0)
    fp32_p50 = None

    for vname, vinfo in variants.items():
        if vinfo["status"] != "ok" or vinfo["path"] is None:
            results[vname] = {"status": vinfo["status"]}
            continue
        vpath = pathlib.Path(vinfo["path"])
        try:
            hw = profile_hw.profile_model_isolated(
                vpath,
                kind=kind,
                aspects=["4:3"],
                runs=min(runs, 3) if kind == "metric3d" else runs,
                warmup=min(warmup, 1) if kind == "metric3d" else warmup,
                do_thread_sweep=False,
                do_opt_sweep=False,
            )
            acc = (
                {"spearman_mean": 1.0, "norm_mae": 0.0, "norm_rmse": 0.0}
                if vname == "fp32" and kind == "da2"
                else {"spearman_mean": 1.0, "abs_rel_pct": 0.0, "rmse_m": 0.0}
                if vname == "fp32" and kind == "metric3d"
                else {"edge_band_mae": 0.0, "full_mae": 0.0, "full_rmse": 0.0}
                if vname == "fp32" and kind == "mep"
                else evaluate_accuracy(fp32_path, vpath, kind, eval_feeds)
            )
            size_mb = vpath.stat().st_size / (1024.0 * 1024.0)
            p50 = hw["aspects"]["4:3"]["p50_ms"]
            if vname == "fp32":
                fp32_p50 = p50
            results[vname] = {
                "status": "ok",
                "file_size_mb": round(size_mb, 3),
                "size_ratio": round(size_mb / fp32_size, 3),
                "cold_load_ms": hw["cold_load_ms"],
                "p50_ms": p50,
                "p95_ms": hw["aspects"]["4:3"]["p95_ms"],
                "speedup_vs_fp32": round(fp32_p50 / p50, 3) if fp32_p50 and p50 > 0 else 1.0,
                "peak_rss_mb": hw["peak_rss_mb"],
                "accuracy": acc,
                **{k: v for k, v in vinfo.items() if k not in ("path", "status")},
            }
        except Exception as exc:
            results[vname] = {"status": f"runtime_error: {exc}"}

    return {"eval_count": len(eval_feeds), "variants": results}


def format_markdown(report: dict) -> str:
    lines = ["## Quantization Pareto Results", ""]
    for kind, block in report["models"].items():
        lines.append(f"### `{kind}` ({block['eval_count']} eval images)")
        if kind == "da2":
            lines.append("| Variant | Size (MB) | Ratio | p50 (ms) | Speedup | Peak RSS (MB) | Spearman | Norm MAE | Norm RMSE |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        elif kind == "metric3d":
            lines.append("| Variant | Size (MB) | Ratio | p50 (ms) | Speedup | Peak RSS (MB) | Spearman | AbsRel (%) | RMSE (m) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append("| Variant | Size (MB) | Ratio | p50 (ms) | Speedup | Peak RSS (MB) | Edge MAE | Full MAE | Full RMSE |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for vname, r in block["variants"].items():
            if r.get("status") != "ok":
                lines.append(f"| {vname} | - | - | - | - | - | {r.get('status')} | - | - |")
                continue
            acc = r["accuracy"]
            if kind == "da2":
                tail = f"{acc['spearman_mean']:.5f} | {acc['norm_mae']:.5f} | {acc['norm_rmse']:.5f}"
            elif kind == "metric3d":
                tail = f"{acc['spearman_mean']:.5f} | {acc['abs_rel_pct']:.3f}% | {acc['rmse_m']:.4f}"
            else:
                em = f"{acc['edge_band_mae']:.5f}" if acc["edge_band_mae"] is not None else "-"
                tail = f"{em} | {acc['full_mae']:.5f} | {acc['full_rmse']:.5f}"
            lines.append(
                f"| {vname} | {r['file_size_mb']:.2f} | {r['size_ratio']:.2f}x | "
                f"{r['p50_ms']:.1f} | {r['speedup_vs_fp32']:.2f}x | {r['peak_rss_mb']:.1f} | {tail} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Quantization & compression Pareto lab.")
    parser.add_argument("--models", nargs="+", default=["da2", "mep", "metric3d"], choices=["da2", "mep", "metric3d"])
    parser.add_argument("--work-dir", type=str, default=str(pathlib.Path(tempfile.gettempdir()) / "cv_lab_quant"))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reuse", action="store_true", help="Reuse existing quantized ONNX files in --work-dir.")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    photos = load_eval_photos()
    resolved = profile_hw.resolve_builtin_models(args.models)
    work_dir = pathlib.Path(args.work_dir)
    out_path = pathlib.Path(args.out) if args.out else None
    if out_path and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        report["system"] = profile_hw.system_info()
    else:
        report = {"system": profile_hw.system_info(), "models": {}}

    for _label, (path, kind) in resolved.items():
        print(f"Quantizing & evaluating {kind} ({path.name})...", file=sys.stderr, flush=True)
        report["models"][kind] = benchmark_model_quantization(
            kind, path, photos, work_dir / kind, runs=args.runs, warmup=args.warmup, reuse=args.reuse
        )
        if out_path:
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = format_markdown(report)
    print(md)


if __name__ == "__main__":
    main()
