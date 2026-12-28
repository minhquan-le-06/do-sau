"""Unit tests for A/B 2 (predicted_normal in room.py) and A/B 3 (tiled join.shared)."""
import numpy as np

from do_sau import room as room_mod
from phong_3d import ab_bench, join


def test_tiled_shared_is_bit_exact_with_dense():
    rng = np.random.default_rng(42)
    a = np.abs(rng.standard_normal((800, 128)).astype(np.float32))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.abs(rng.standard_normal((700, 128)).astype(np.float32))
    b[:150] = a[:150] + rng.normal(0.0, 0.02, (150, 128)).astype(np.float32)
    b = np.maximum(b, 0.0)
    b /= np.linalg.norm(b, axis=1, keepdims=True)

    class _V:
        def __init__(self, looks):
            self.at = np.zeros((len(looks), 2), dtype=np.float32)
            self.looks = looks

    ref = ab_bench._dense_shared(a, b)
    for chunk in (64, 256, 512):
        got = join.shared(_V(a), _V(b), chunk=chunk)
        assert np.array_equal(ref, got)


def test_room_walls_with_direct_normals_robust_to_depth_noise():
    import cv2

    z, n_true, true_up = ab_bench.synthetic_room_with_normals(height=240, width=320)
    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 1.0, z.shape).astype(np.float32)
    smooth = cv2.GaussianBlur(raw, (0, 0), 4.0)
    smooth = smooth / max(float(smooth.std()), 1e-6) * 0.015
    z_noisy = np.maximum(z * (1.0 + smooth), 0.1).astype(np.float32)
    w_pn = room_mod.walls(z_noisy, (0.9, 0.9), seed=0, normals=n_true)
    assert len(w_pn) >= 2
    up_pn, _ = room_mod.upright(z_noisy, (0.9, 0.9), w_pn)
    err_deg = float(np.degrees(np.arccos(np.clip(abs(up_pn @ true_up), 0.0, 1.0))))
    assert err_deg < 3.0
