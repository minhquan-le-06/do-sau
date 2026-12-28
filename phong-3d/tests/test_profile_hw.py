"""Unit tests for phong_3d.profile_hw."""
import json

from do_sau import model as da_model
from phong_3d import profile_hw


def test_inspect_onnx_meta_mep():
    meta = profile_hw.inspect_onnx_meta(da_model.EDGES)
    assert meta["file_size_mb"] > 0.5
    assert meta["param_count"] > 100_000
    names = [i["name"] for i in meta["inputs"]]
    assert names == ["photo", "depth"]


def test_summarize_ort_profile(tmp_path):
    trace = [
        {"cat": "Node", "name": "n1", "dur": 1500, "args": {"op_name": "Conv"}},
        {"cat": "Node", "name": "n2", "dur": 500, "args": {"op_name": "Conv"}},
        {"cat": "Node", "name": "n3", "dur": 1000, "args": {"op_name": "MatMul"}},
        {"cat": "Session", "name": "model_run", "dur": 9999, "args": {}},
    ]
    p = tmp_path / "trace.json"
    p.write_text(json.dumps(trace), encoding="utf-8")
    summary = profile_hw.summarize_ort_profile(p, top_k=5)
    assert summary["total_node_ms"] == 3.0
    assert summary["top_ops"][0]["op"] == "Conv"
    assert summary["top_ops"][0]["calls"] == 2
    assert summary["top_ops"][0]["total_ms"] == 2.0
    assert summary["top_ops"][1]["op"] == "MatMul"


def test_profile_mep_fast_isolated():
    res = profile_hw.profile_model_isolated(
        da_model.EDGES,
        kind="mep",
        aspects=["4:3"],
        runs=2,
        warmup=1,
        do_thread_sweep=False,
        do_opt_sweep=False,
    )
    assert res["kind"] == "mep"
    assert res["cold_load_ms"] > 0
    assert res["peak_rss_mb"] > 0
    assert "4:3" in res["aspects"]
    assert res["aspects"]["4:3"]["p50_ms"] > 0
    assert len(res["op_breakdown"]["top_ops"]) > 0


def test_format_markdown():
    sample = {
        "system": {"cpu": "TestCPU", "cpu_count": 4, "ram_gb": 16.0},
        "models": {
            "mep": {
                "meta": {"file_size_mb": 1.2, "param_count": 300_000},
                "cold_load_ms": 10.0,
                "peak_rss_mb": 200.0,
                "aspects": {"4:3": {"p50_ms": 50.0, "p95_ms": 55.0}},
                "op_profile_aspect": "4:3",
                "op_breakdown": {"top_ops": [{"op": "Conv", "total_ms": 40.0, "share_pct": 80.0, "calls": 10}]},
                "thread_sweep": [{"threads": 1, "p50_ms": 100.0, "p95_ms": 110.0}, {"threads": 4, "p50_ms": 50.0, "p95_ms": 55.0}],
                "opt_sweep": [{"opt_level": "ENABLE_ALL", "load_ms": 10.0, "p50_ms": 50.0, "p95_ms": 55.0}],
            }
        },
    }
    md = profile_hw.format_markdown(sample)
    assert "TestCPU" in md
    assert "| mep |" in md
    assert "2.00x" in md
