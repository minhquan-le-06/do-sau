"""Unit tests for phong_3d.quantize."""
import numpy as np

from do_sau import model as da_model
from phong_3d import quantize


def test_identify_sensitive_nodes_mep():
    nodes = quantize.identify_sensitive_nodes(da_model.EDGES, "mep")
    assert len(nodes) >= 3
    assert len(nodes) == len(set(nodes))


def test_quantize_mep_variants(tmp_path):
    rng = np.random.default_rng(0)
    calib = [
        {
            "photo": rng.random((1, 3, 64, 64), dtype=np.float32),
            "depth": rng.random((1, 1, 64, 64), dtype=np.float32),
        }
        for _ in range(3)
    ]
    variants = quantize.build_quantized_variants(da_model.EDGES, "mep", calib, tmp_path)
    assert variants["fp32"]["status"] == "ok"
    assert variants["static_int8_qdq"]["status"] == "ok"
    assert variants["mixed_precision"]["status"] == "ok"
    assert variants["mixed_precision"]["excluded_nodes"] > 0
    # Verify static & mixed quantized models actually run and produce finite values
    eval_feeds = [("rand", calib[0])]
    acc = quantize.evaluate_accuracy(da_model.EDGES, variants["mixed_precision"]["path"], "mep", eval_feeds)
    assert np.isfinite(acc["full_mae"])
    assert acc["full_mae"] < 0.25
