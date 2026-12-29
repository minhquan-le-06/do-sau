"""Unit tests for phong_3d.vit_opt (Masked-Padding Token Drop & Token Merging ToMe)."""
import numpy as np

from phong_3d import vit_opt


def test_tome_merge_and_unmerge_shapes_and_conservation():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 32)).astype(np.float32)
    sizes = np.ones(64, dtype=np.float32)
    merged, new_sizes, trace = vit_opt.tome_bipartite_merge(x, sizes, r=16)
    assert merged.shape == (48, 32)
    assert np.isclose(new_sizes.sum(), 64.0)
    restored = vit_opt.tome_unmerge(merged, [trace])
    assert restored.shape == (64, 32)


def test_tome_exact_on_identical_tokens():
    # Flat wall: all tokens identical -> merging + unmerging must be lossless!
    x = np.tile(np.array([[1.0, -2.0, 0.5, 3.0]], dtype=np.float32), (32, 1))
    sizes = np.ones(32, dtype=np.float32)
    merged, new_sizes, trace = vit_opt.tome_bipartite_merge(x, sizes, r=12)
    assert merged.shape == (20, 4)
    restored = vit_opt.tome_unmerge(merged, [trace])
    assert np.allclose(restored, x, atol=1e-6)


def test_vit_encoder_masked_padding_drop_reduces_flops_and_preserves_shape():
    enc = vit_opt.ViTSmallEncoder(dim=64, num_heads=4, depth=2, seed=1)
    img = np.random.default_rng(1).standard_normal((112, 168, 3)).astype(np.float32)
    tokens, gh, gw = enc.patchify(img, patch=14)  # 8 x 12 = 96 tokens
    mask = np.zeros((gh, gw), dtype=bool)
    mask[:, 3:9] = True  # 50% active
    mask_flat = mask.ravel()

    out_full, info_full = enc.forward(tokens, active_mask=None)
    out_drop, info_drop = enc.forward(tokens, active_mask=mask_flat)

    assert out_drop.shape == out_full.shape == (96, 64)
    assert np.all(out_drop[~mask_flat] == 0.0)
    assert info_drop["tokens_start"] == 48
    assert info_drop["vit_12layer_gflops"] < 0.6 * info_full["vit_12layer_gflops"]


def test_vit_encoder_tome_reduces_tokens_and_flops():
    enc = vit_opt.ViTSmallEncoder(dim=64, num_heads=4, depth=2, seed=2)
    img = np.ones((112, 112, 3), dtype=np.float32) * 0.5
    tokens, _, _ = enc.patchify(img, patch=14)  # 64 tokens
    out0, info0 = enc.forward(tokens, tome_r=0)
    out_r, info_r = enc.forward(tokens, tome_r=12)
    assert out_r.shape == out0.shape == (64, 64)
    assert info_r["tokens_end"] < info0["tokens_end"]
    assert info_r["vit_12layer_gflops"] < info0["vit_12layer_gflops"]
