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
