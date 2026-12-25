"""The page of the app has its own code for lengths. It must say what the measured code here says."""
import base64
import shutil

import numpy as np
import pytest
from do_sau import metric
from phong_3d import app, geometry, straight
from test_phong_3d import box


@pytest.mark.parametrize("bend", [-0.15, 0, 0.1])
@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_lengths_known_on_the_page(bend, count):
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    true = box(focal=(1.1, 1.1), centre=(0.5, 0.5))
    z = (true * (true / np.median(true)) ** bend * 1.3).astype(np.float32)
    height, width = z.shape
    rng = np.random.default_rng(count)
    calm = np.argwhere(~geometry.edges(true, 0.05, 5))  # not in the corners of the room, where the page may take the nearer of two depths
    ends = calm[rng.integers(0, len(calm), (30, 2))]
    metres = np.linalg.norm(np.subtract(*geometry.points(true, (1.1, 1.1))[ends[..., 0], ends[..., 1]].swapaxes(0, 1)), axis=1)
    found = straight.from_lengths(z, (1.1, 1.1), (0.5, 0.5), ends[:count], metres[:count])
    lengths = np.linalg.norm(np.subtract(*geometry.points(found, (1.1, 1.1))[ends[..., 0], ends[..., 1]].swapaxes(0, 1)), axis=1)
    room = {"width": width, "height": height, "focal": 1.1, "up": [0, -1, 0], "front": [0, 0, -1], "depth": base64.b64encode(metric.pack(z)).decode()}
    places = [[[(x + 0.5) / width, (y + 0.5) / height] for y, x in both] for both in ends.tolist()]
    job = {"room": room, "ends": places, "true": metres.tolist(), "known": [list(range(count))]}
    code = app.page()
    (page,) = app.ask(code, job)
    code.stdin.close()
    assert np.allclose(page, lengths, rtol=2e-3)
    if count >= 3:
        assert np.median(np.abs(page / metres - 1)) < 0.02  # and both are right
