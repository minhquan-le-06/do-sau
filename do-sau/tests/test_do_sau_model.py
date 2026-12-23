import hashlib
import http.server
import threading

import numpy as np
import pytest
from PIL import Image

from do_sau import imaging, model


@pytest.mark.parametrize(
    "photo, short, expected",
    [
        ((1000, 1000), 518, (518, 518)),
        ((4000, 3000), 518, (686, 518)),
        ((3000, 4000), 252, (252, 336)),
        ((6000, 1000), 518, (1036, 168)),
        ((5000, 16), 252, (504, 14)),
    ],
)
def test_input_size_keeps_the_shape_and_stays_bounded(photo, short, expected):
    size = model.input_size(*photo, short)
    assert size == expected and all(side % 14 == 0 for side in size)


CONTENT = bytes(range(256)) * 400


@pytest.fixture
def host():
    """A small file server that can cut the connection, like a bad network."""

    class Handler(http.server.BaseHTTPRequestHandler):
        cuts = 0
        starts = []

        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            Handler.starts.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(CONTENT) - start))
            self.end_headers()
            body = CONTENT[start:]
            if Handler.cuts:
                Handler.cuts -= 1
                body = body[: len(body) // 2]
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    Handler.starts = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.handler = Handler
    server.url = f"http://127.0.0.1:{server.server_port}/model.onnx"
    yield server
    server.shutdown()


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(model.time, "sleep", lambda seconds: None)


GOOD = dict(sha256=hashlib.sha256(CONTENT).hexdigest(), size=len(CONTENT))


def test_download_continues_after_a_cut_and_is_not_repeated(tmp_path, host, quick):
    host.handler.cuts = 1
    seen = []
    path = model.fetch(tmp_path, host.url, progress=seen.append, **GOOD)
    assert path.read_bytes() == CONTENT
    assert host.handler.starts == [0, len(CONTENT) // 2]
    assert seen == sorted(seen) and seen[-1] == 1
    assert model.fetch(tmp_path, host.url, **GOOD) == path
    assert len(host.handler.starts) == 2


def test_wrong_file_is_never_accepted(tmp_path, host, quick):
    with pytest.raises(model.ModelError, match="bị hỏng"):
        model.fetch(tmp_path, host.url, sha256="0" * 64, size=len(CONTENT))
    assert list(tmp_path.iterdir()) == []


def test_no_network_is_explained(tmp_path, quick):
    with pytest.raises(model.ModelError, match="Kiểm tra mạng"):
        model.fetch(tmp_path, "http://127.0.0.1:9/model.onnx", **GOOD)


# Two input sizes in one map


def test_large_input_adds_edges_but_keeps_the_overall_shape():
    y, x = np.mgrid[0:100, 0:150].astype(np.float32)
    broad = y / 100
    fine = np.kron(broad, np.ones((2, 2), np.float32)) * 5 + np.linspace(0, 3, 300, dtype=np.float32)  # wrongly tilted sideways
    fine[90:94] += 2  # a thin thing only the large input can see
    settled = model.settle(fine, broad)
    assert settled.shape == fine.shape
    assert abs(settled[40, 20] - settled[40, 280]) < 0.05
    assert settled[92, 150] - settled[80, 150] > 0.2


def test_large_input_that_disagrees_is_ignored():
    broad = np.tile(np.linspace(0, 1, 60, dtype=np.float32), (40, 1))
    assert np.allclose(model.settle(-broad, broad), broad, atol=1e-5)


# The real model. The first run downloads it (99 MB).


@pytest.fixture(scope="module")
def network():
    return model.DepthModel(model.fetch())


def test_real_model_runs_on_the_cpu_only(network):
    assert network.providers == ["CPUExecutionProvider"]


@pytest.mark.parametrize("detail, enough", [("nhanh", 0.90), ("vua", 0.96), ("ky", 0.96)])
def test_real_model_agrees_with_measured_depth(network, detail, enough):
    """The Middlebury motorcycle comes with laser-like measured disparity, which is inverse depth, as the model's output is."""
    from skimage import data

    photo, _, truth = data.stereo_motorcycle()
    raw, seconds = network.predict(Image.fromarray(photo), detail)
    depth = imaging.fit_to_photo(imaging.normalise(raw), Image.fromarray(photo))
    known = np.isfinite(truth) & (truth > 0)
    ranks = [np.argsort(np.argsort(values[known])) for values in (depth, truth)]
    assert np.corrcoef(*ranks)[0, 1] > enough
    assert seconds > 0


# The network for edges comes with the app


def test_edges_follow_the_photo_where_the_depth_map_is_off():
    """A dark thing before a light wall. The depth map ends six points beside it and soft, as an enlarged one does."""
    x = np.arange(403)
    pixels = np.full((201, 403, 3), 215, np.uint8)
    pixels[:, x < 200] = 45
    photo = Image.fromarray(np.clip(pixels + np.random.default_rng(0).normal(0, 4, pixels.shape), 0, 255).astype(np.uint8))
    depth = np.tile(0.1 + 0.7 * np.clip((210 - x) / 8, 0, 1), (201, 1)).astype(np.float32)
    share = model.edges(photo, depth)
    assert share.shape == depth.shape and 0 <= share.min() and share.max() <= 1
    near_edge = slice(192, 212)
    wrong = np.abs(share - (x < 200))[40:-40, near_edge].mean()
    assert wrong < 0.5 * np.abs((depth - 0.1) / 0.7 - (x < 200))[40:-40, near_edge].mean()


def test_edges_work_when_the_depth_map_is_larger_than_the_photo():
    small = Image.new("RGB", (50, 33), (90, 120, 60))
    assert model.edges(small, np.zeros((66, 100), np.float32)).shape == (66, 100)
