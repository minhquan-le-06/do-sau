import io
import sys
import zipfile

import numpy as np

from phong_3d import unpack


def test_answers_come_back_and_means_are_in_between(tmp_path, monkeypatch):
    z = np.linspace(0.4, 9, 48 * 64).reshape(48, 64)
    with zipfile.ZipFile(tmp_path / "large.zip", "w") as archive:
        for way, size in (("base", 1.0), ("flip", 1.21), ("snug", 1.0), ("snugflip", 1.0)):
            packed = io.BytesIO()
            np.savez(packed, steps=np.diff(np.round(np.log(z * size) * 2000).astype(np.int16), axis=1, prepend=np.int16(0)))
            archive.writestr(f"{way}/iBims-1/a.npz", packed.getvalue())
    monkeypatch.setattr(sys, "argv", ["unpack", str(tmp_path / "large.zip"), str(tmp_path / "out")])
    unpack.main()
    read = lambda mix: np.load(tmp_path / "out" / f"large-{mix}" / "iBims-1" / "a.npz")["z"]
    assert np.allclose(read("base"), z, rtol=2e-3) and np.allclose(read("base2"), z * 1.1, rtol=2e-3)


def test_what_other_models_said_comes_back(tmp_path, monkeypatch):
    z = np.linspace(0.4, 9, 48 * 64).reshape(48, 64).astype(np.float32)
    with zipfile.ZipFile(tmp_path / "some.zip", "w") as archive:
        for place, said in (("iBims-1/a", {"z": unpack.pack(z), "z-alone": unpack.pack(2 * z)}), ("together/walk-test/7-1", {"z": unpack.pack(3 * z), "turn": np.eye(3), "shift": np.ones(3)})):
            packed = io.BytesIO()
            np.savez_compressed(packed, **said)
            archive.writestr(f"{place}.npz", packed.getvalue())
        archive.writestr("lenses.json", '{"iBims-1/a": 0.9}')
    monkeypatch.setattr(sys, "argv", ["unpack", str(tmp_path / "some.zip"), str(tmp_path / "out")])
    unpack.main()
    read = lambda *path: np.load(tmp_path.joinpath("out", *path))
    assert np.allclose(read("some", "iBims-1", "a.npz")["z"], z, rtol=1e-3)
    assert np.allclose(read("some-alone", "iBims-1", "a.npz")["z"], 2 * z, rtol=1e-3)
    together = read("some-together", "walk-test", "7-1.npz")
    assert np.allclose(together["z"], 3 * z, rtol=1e-3) and together["turn"].shape == (3, 3)
    assert (tmp_path / "out" / "some" / "lenses.json").exists() and not (tmp_path / "out" / "some" / "walk-test").exists()
