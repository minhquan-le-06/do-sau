"""Hardware profiling toolkit for ONNX models on CPU-only, memory-constrained machines.

Measures model size, parameter count, cold-start load time, warm latency (p50/p95) across
multiple image aspect ratios (3:4, 4:3, 16:9), isolated Peak RSS RAM (psutil + Linux VmHWM),
ONNX Runtime per-operator execution breakdown, thread-scaling sweep, and GraphOptimizationLevel.

Usage:
    python -m phong_3d.profile_hw --models da2 mep metric3d --out results-hw.json
    python -m phong_3d.profile_hw --onnx path/to/model.onnx --kind da2 --out custom.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import onnx
import onnxruntime as ort
import psutil

from do_sau import metric, model as da_model

ASPECT_PHOTOS = {
    "3:4": (960, 1280),
    "4:3": (1280, 960),
    "16:9": (1280, 720),
}

OPT_LEVELS = {
    "DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "ENABLE_BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def read_vm_hwm_mb() -> float | None:
    """Return Linux /proc/self/status VmHWM (peak resident set size) in MB, or None if unavailable."""
    status = pathlib.Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) / 1024.0
    return None


def rss_mb() -> float:
    """Current process RSS in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def count_onnx_parameters(onnx_path: str | pathlib.Path) -> int:
    """Count total scalar elements across all initializers in an ONNX model."""
    proto = onnx.load(str(onnx_path), load_external_data=False)
    total = 0
    for init in proto.graph.initializer:
        n = 1
        for dim in init.dims:
            n *= int(dim)
        total += n
    return total


def inspect_onnx_meta(onnx_path: str | pathlib.Path) -> dict:
    """Return file size (MB), parameter count, and input/output signatures."""
    path = pathlib.Path(onnx_path)
    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    params = count_onnx_parameters(path)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inputs = [{"name": i.name, "shape": [str(d) for d in i.shape], "type": i.type} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": [str(d) for d in o.shape], "type": o.type} for o in sess.get_outputs()]
    return {
        "path": str(path),
        "file_size_mb": round(size_mb, 3),
        "param_count": params,
        "inputs": inputs,
        "outputs": outputs,
    }


def make_dummy_feed(kind: str, aspect: str, session: ort.InferenceSession, short_side: int = 518) -> tuple[dict, dict]:
    """Create deterministic float32 input tensors matching each model's real preprocessing shape."""
    rng = np.random.default_rng(42)
    w_photo, h_photo = ASPECT_PHOTOS[aspect]
    if kind == "da2":
        in_w, in_h = da_model.input_size(w_photo, h_photo, short_side)
        inp_name = session.get_inputs()[0].name
        feed = {inp_name: rng.standard_normal((1, 3, in_h, in_w)).astype(np.float32)}
        info = {"photo_wh": [w_photo, h_photo], "tensor_hw": [in_h, in_w]}
        return feed, info
    if kind == "mep":
        # mep.onnx pads to multiples of 8 (see do_sau/model.py::edges)
        in_h = h_photo + (-h_photo % 8)
        in_w = w_photo + (-w_photo % 8)
        feed = {
            "photo": rng.random((1, 3, in_h, in_w), dtype=np.float32),
            "depth": rng.random((1, 1, in_h, in_w), dtype=np.float32),
        }
        info = {"photo_wh": [w_photo, h_photo], "tensor_hw": [in_h, in_w]}
        return feed, info
    if kind == "metric3d":
        in_h, in_w = metric.FRAME  # 616 x 1064 canonical frame
        scale = min(in_h / h_photo, in_w / w_photo)
        active_w, active_h = round(w_photo * scale), round(h_photo * scale)
        pad_ratio = 1.0 - (active_w * active_h) / (in_h * in_w)
        inp_name = session.get_inputs()[0].name
        feed = {inp_name: rng.uniform(0.0, 255.0, (1, 3, in_h, in_w)).astype(np.float32)}
        info = {
            "photo_wh": [w_photo, h_photo],
            "tensor_hw": [in_h, in_w],
            "active_wh": [active_w, active_h],
            "padding_waste_pct": round(pad_ratio * 100.0, 2),
        }
        return feed, info
    # Generic single-input fallback
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else (1 if idx == 0 else 64) for idx, d in enumerate(inp.shape)]
    feed = {inp.name: rng.standard_normal(shape).astype(np.float32)}
    return feed, {"photo_wh": [w_photo, h_photo], "tensor_shape": shape}


def summarize_ort_profile(profile_path: str | pathlib.Path, top_k: int = 10) -> dict:
    """Aggregate an ONNX Runtime JSON profiling trace into top-k operator timings."""
    events = json.loads(pathlib.Path(profile_path).read_text(encoding="utf-8"))
    op_us = defaultdict(float)
    op_count = defaultdict(int)
    total_us = 0.0
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        dur = float(ev.get("dur", 0.0))
        op_name = ev.get("args", {}).get("op_name") or ev.get("name", "unknown")
        op_us[op_name] += dur
        op_count[op_name] += 1
        total_us += dur
    ranked = sorted(op_us.items(), key=lambda kv: kv[1], reverse=True)
    top = []
    for op, us in ranked[:top_k]:
        top.append(
            {
                "op": op,
                "total_ms": round(us / 1000.0, 3),
                "share_pct": round(100.0 * us / total_us, 2) if total_us > 0 else 0.0,
                "calls": op_count[op],
            }
        )
    return {"total_node_ms": round(total_us / 1000.0, 3), "top_ops": top}


def open_ort_session(
    onnx_path: str | pathlib.Path,
    intra_threads: int = 0,
    inter_threads: int = 1,
    opt_level: str = "ENABLE_ALL",
    enable_profiling: bool = False,
    profile_prefix: str | None = None,
) -> tuple[ort.InferenceSession, float]:
    """Open an ORT CPU session and return (session, cold_load_ms)."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    opts.graph_optimization_level = OPT_LEVELS[opt_level]
    if enable_profiling:
        opts.enable_profiling = True
        if profile_prefix:
            opts.profile_file_prefix = profile_prefix
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    return sess, load_ms


def measure_latency(
    session: ort.InferenceSession,
    feed: dict,
    output_names: list[str] | None = None,
    warmup: int = 2,
    runs: int = 6,
) -> dict:
    """Measure warm inference latency (p50, p95, mean, min in ms)."""
    for _ in range(warmup):
        session.run(output_names, feed)
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(output_names, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "runs": runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "min_ms": round(float(arr.min()), 2),
    }


def _profile_single_model_in_process(
    onnx_path: str | pathlib.Path,
    kind: str,
    aspects: list[str],
    runs: int,
    warmup: int,
    short_side: int,
    do_thread_sweep: bool,
    do_opt_sweep: bool,
) -> dict:
    """Run full benchmark suite for one ONNX file in the current process."""
    meta = inspect_onnx_meta(onnx_path)
    out_names = ["predicted_depth"] if kind == "metric3d" else None
    max_cores = os.cpu_count() or 1
    default_threads = max_cores

    # 1. Cold-start load + aspect ratio latency
    sess, cold_load_ms = open_ort_session(onnx_path, intra_threads=default_threads, opt_level="ENABLE_ALL")
    aspect_results = {}
    for aspect in aspects:
        feed, info = make_dummy_feed(kind, aspect, sess, short_side=short_side)
        lat = measure_latency(sess, feed, output_names=out_names, warmup=warmup, runs=runs)
        aspect_results[aspect] = {**info, **lat}

    # 2. Operator-level profiling on 4:3
    op_aspect = "4:3" if "4:3" in aspects else aspects[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = str(pathlib.Path(tmpdir) / "ort_prof")
        prof_sess, _ = open_ort_session(
            onnx_path,
            intra_threads=default_threads,
            opt_level="ENABLE_ALL",
            enable_profiling=True,
            profile_prefix=prefix,
        )
        feed, _ = make_dummy_feed(kind, op_aspect, prof_sess, short_side=short_side)
        prof_sess.run(out_names, feed)  # warmup
        prof_sess.run(out_names, feed)  # profiled run
        prof_file = prof_sess.end_profiling()
        op_breakdown = summarize_ort_profile(prof_file, top_k=10)
        del prof_sess

    # 3. Thread scaling sweep on 4:3
    thread_sweep = []
    if do_thread_sweep:
        thread_counts = sorted({t for t in (1, 2, 4, max_cores) if t <= max_cores})
        for t in thread_counts:
            tsess, tload = open_ort_session(onnx_path, intra_threads=t, opt_level="ENABLE_ALL")
            feed, _ = make_dummy_feed(kind, op_aspect, tsess, short_side=short_side)
            lat = measure_latency(tsess, feed, output_names=out_names, warmup=1, runs=max(3, runs // 2))
            thread_sweep.append({"threads": t, "load_ms": round(tload, 2), **lat})
            del tsess

    # 4. GraphOptimizationLevel sweep on 4:3
    opt_sweep = []
    if do_opt_sweep:
        for level in ("DISABLE_ALL", "ENABLE_BASIC", "ENABLE_ALL"):
            osess, oload = open_ort_session(onnx_path, intra_threads=default_threads, opt_level=level)
            feed, _ = make_dummy_feed(kind, op_aspect, osess, short_side=short_side)
            lat = measure_latency(osess, feed, output_names=out_names, warmup=1, runs=max(3, runs // 2))
            opt_sweep.append({"opt_level": level, "load_ms": round(oload, 2), **lat})
            del osess

    peak_vm_hwm = read_vm_hwm_mb()
    current_rss = rss_mb()
    return {
        "kind": kind,
        "meta": meta,
        "cold_load_ms": round(cold_load_ms, 2),
        "peak_rss_mb": round(peak_vm_hwm if peak_vm_hwm is not None else current_rss, 2),
        "current_rss_mb": round(current_rss, 2),
        "aspects": aspect_results,
        "op_profile_aspect": op_aspect,
        "op_breakdown": op_breakdown,
        "thread_sweep": thread_sweep,
        "opt_sweep": opt_sweep,
    }


def profile_model_isolated(
    onnx_path: str | pathlib.Path,
    kind: str,
    aspects: list[str] | None = None,
    runs: int = 6,
    warmup: int = 2,
    short_side: int = 518,
    do_thread_sweep: bool = True,
    do_opt_sweep: bool = True,
) -> dict:
    """Run profiling in a fresh subprocess so Linux VmHWM reflects only this model's peak RAM."""
    aspects = aspects or ["3:4", "4:3", "16:9"]
    cmd = [
        sys.executable,
        "-m",
        "phong_3d.profile_hw",
        "--worker",
        "--onnx",
        str(onnx_path),
        "--kind",
        kind,
        "--aspects",
        *aspects,
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--short-side",
        str(short_side),
    ]
    if not do_thread_sweep:
        cmd.append("--no-thread-sweep")
    if not do_opt_sweep:
        cmd.append("--no-opt-sweep")
    env = os.environ.copy()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    extra_paths = [str(repo_root / "phong-3d"), str(repo_root / "do-sau")]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([existing] if existing else []))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    return json.loads(proc.stdout)


def format_markdown(report: dict) -> str:
    """Format a profiling report dict into concise Markdown tables."""
    lines = [
        f"## Hardware Profile ({report['system']['cpu']}, {report['system']['cpu_count']} cores, {report['system']['ram_gb']} GB RAM)",
        "",
        "| Model | Size (MB) | Params (M) | Cold Load (ms) | Peak RSS (MB) | 3:4 p50/p95 (ms) | 4:3 p50/p95 (ms) | 16:9 p50/p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, res in report["models"].items():
        m = res["meta"]
        a = res["aspects"]
        def fmt_lat(k):
            if k not in a:
                return "-"
            return f"{a[k]['p50_ms']:.1f} / {a[k]['p95_ms']:.1f}"
        lines.append(
            f"| {name} | {m['file_size_mb']:.2f} | {m['param_count']/1e6:.2f} | "
            f"{res['cold_load_ms']:.1f} | {res['peak_rss_mb']:.1f} | "
            f"{fmt_lat('3:4')} | {fmt_lat('4:3')} | {fmt_lat('16:9')} |"
        )
    for name, res in report["models"].items():
        lines.append("")
        lines.append(f"### `{name}` — Top Operators (`{res['op_profile_aspect']}`)")
        lines.append("| Op | Total (ms) | Share (%) | Calls |")
        lines.append("| --- | ---: | ---: | ---: |")
        for op in res["op_breakdown"]["top_ops"][:8]:
            lines.append(f"| {op['op']} | {op['total_ms']:.2f} | {op['share_pct']:.1f}% | {op['calls']} |")
        if res["thread_sweep"]:
            lines.append("")
            lines.append(f"### `{name}` — Thread Scaling (`{res['op_profile_aspect']}`)")
            lines.append("| Threads | p50 (ms) | p95 (ms) | Speedup vs 1T |")
            lines.append("| ---: | ---: | ---: | ---: |")
            base = res["thread_sweep"][0]["p50_ms"]
            for row in res["thread_sweep"]:
                sp = base / row["p50_ms"] if row["p50_ms"] > 0 else 0.0
                lines.append(f"| {row['threads']} | {row['p50_ms']:.1f} | {row['p95_ms']:.1f} | {sp:.2f}x |")
        if res["opt_sweep"]:
            lines.append("")
            lines.append(f"### `{name}` — GraphOptimizationLevel (`{res['op_profile_aspect']}`)")
            lines.append("| Level | Load (ms) | p50 (ms) | p95 (ms) |")
            lines.append("| --- | ---: | ---: | ---: |")
            for row in res["opt_sweep"]:
                lines.append(f"| {row['opt_level']} | {row['load_ms']:.1f} | {row['p50_ms']:.1f} | {row['p95_ms']:.1f} |")
    return "\n".join(lines) + "\n"


def resolve_builtin_models(names: list[str]) -> dict[str, tuple[pathlib.Path, str]]:
    """Resolve named repository models ('da2', 'mep', 'metric3d') to (onnx_path, kind)."""
    resolved = {}
    for name in names:
        if name == "da2":
            resolved["da2-small"] = (da_model.fetch(), "da2")
        elif name == "mep":
            resolved["mep"] = (da_model.EDGES, "mep")
        elif name == "metric3d":
            f = metric.FILES["nho"]
            path = da_model.fetch(url=f.url, sha256=f.sha256, size=f.size, name=f.name)
            resolved["metric3d-small"] = (path, "metric3d")
        else:
            raise ValueError(f"Unknown built-in model: {name}")
    return resolved


def system_info() -> dict:
    return {
        "cpu": da_model.cpu_name(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hardware profiler for ONNX CV models on CPU.")
    parser.add_argument("--models", nargs="+", default=["da2", "mep", "metric3d"], choices=["da2", "mep", "metric3d"])
    parser.add_argument("--onnx", type=str, default=None, help="Profile a custom ONNX file instead of --models.")
    parser.add_argument("--kind", type=str, default="da2", choices=["da2", "mep", "metric3d", "generic"])
    parser.add_argument("--aspects", nargs="+", default=["3:4", "4:3", "16:9"], choices=list(ASPECT_PHOTOS))
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--short-side", type=int, default=518)
    parser.add_argument("--no-thread-sweep", action="store_true")
    parser.add_argument("--no-opt-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path.")
    parser.add_argument("--md", type=str, default=None, help="Optional Markdown summary path.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        res = _profile_single_model_in_process(
            args.onnx,
            args.kind,
            args.aspects,
            args.runs,
            args.warmup,
            args.short_side,
            not args.no_thread_sweep,
            not args.no_opt_sweep,
        )
        print(json.dumps(res))
        return

    if args.onnx:
        targets = {pathlib.Path(args.onnx).stem: (pathlib.Path(args.onnx), args.kind)}
    else:
        targets = resolve_builtin_models(args.models)

    report = {"system": system_info(), "models": {}}
    for label, (path, kind) in targets.items():
        # Metric3D is slower (~4-5s/run), so keep runs practical unless user explicitly asks for more
        model_runs = min(args.runs, 4) if kind == "metric3d" else args.runs
        model_warmup = min(args.warmup, 1) if kind == "metric3d" else args.warmup
        print(f"Profiling {label} ({path.name})...", file=sys.stderr, flush=True)
        report["models"][label] = profile_model_isolated(
            path,
            kind,
            aspects=args.aspects,
            runs=model_runs,
            warmup=model_warmup,
            short_side=args.short_side,
            do_thread_sweep=not args.no_thread_sweep,
            do_opt_sweep=not args.no_opt_sweep,
        )

    md = format_markdown(report)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md:
        pathlib.Path(args.md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
