"""Unit tests for phong_3d.edge_bench."""
import numpy as np
from PIL import Image

from do_sau import model as da_model
from phong_3d import edge_bench


def _synthetic_scene(h=256, w=320):
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    img[64:192, 80:240] = 220
    img = np.clip(img.astype(np.int16) + rng.integers(-8, 9, img.shape), 0, 255).astype(np.uint8)
    depth = np.full((h, w), 0.2, dtype=np.float32)
    depth[64:192, 80:240] = 0.85
    return Image.fromarray(img, mode="RGB"), depth


def test_sparse_tile_matches_dense_on_edge_band():
    photo, depth = _synthetic_scene()
    dense = da_model.edges(photo, depth)
    sparse, stats = edge_bench.edges_sparse_tile(photo, depth, tile_size=128, pad=32)
    assert sparse.shape == dense.shape
    assert stats["active_tiles"] > 0
    band = edge_bench.depth_edge_gap(depth, window=21) > 0.05
    mae = float(np.abs(sparse[band] - dense[band]).mean())
    assert mae < 0.02


def test_sparse_tile_skips_flat_regions():
    photo, depth = _synthetic_scene()
    flat = np.full_like(depth, 0.5)
    out, stats = edge_bench.edges_sparse_tile(photo, flat, tile_size=128, pad=24)
    assert stats["active_tiles"] == 0
    assert np.all(out == 0.5)


def test_fast_guided_filter_edges_range_and_shape():
    photo, depth = _synthetic_scene()
    gf = edge_bench.edges_guided_filter(photo, depth)
    assert gf.shape == depth.shape
    assert gf.dtype == np.float32
    assert float(gf.min()) >= 0.0 and float(gf.max()) <= 1.0
