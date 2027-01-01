import io
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from PIL import Image
from starlette.testclient import TestClient

from do_sau import imaging, model, server


class RampModel:
    """Stands in for the network: the bottom of the photo is near, the top is far."""

    providers = ["CPUExecutionProvider"]

    def predict(self, photo, detail="vua"):
        width, height = model.input_size(*photo.size, model.DETAILS[detail])
        return np.repeat(np.linspace(5, 9, height, dtype=np.float32)[:, None], width, 1), 0.01


def client_for(build):
    loader = server.Loader(build)
    loader.start()
    deadline = time.time() + 5
    while loader.state == "loading" and time.time() < deadline:
        time.sleep(0.01)
    return TestClient(server.create_app(loader), base_url="http://127.0.0.1:8756")


@pytest.fixture
def client():
    return client_for(lambda progress: RampModel())


def jpeg(width=300, height=200):
    file = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)).save(file, "JPEG")
    return file.getvalue()


def picture(reply):
    assert reply.status_code == 200, reply.text
    return Image.open(io.BytesIO(reply.content))


def test_page_and_status(client):
    assert "Độ Sâu" in client.get("/").text
    status = client.get("/api/status").json()
    assert status["state"] == "ready" and status["providers"] == ["CPUExecutionProvider"]


def test_from_photo_to_every_picture(client):
    opened = client.post("/api/photos?detail=nhanh", content=jpeg(2000, 1000)).json()
    assert (opened["width"], opened["height"], opened["detail"]) == (2000, 1000, "nhanh")
    assert opened["beyond"] > 0  # what the toys need for real distances
    base = f"/api/photos/{opened['id']}"
    for view in server.VIEWS:
        assert picture(client.get(f"{base}/{view}")).size == (1280, 640)
        assert picture(client.get(f"{base}/{view}?full=1")).size == (2000, 1000)
    depth = np.asarray(picture(client.get(f"{base}/depth")))
    assert depth[0].max() < 5 and depth[-1].min() > 250
    assert np.asarray(picture(client.get(f"{base}/depth16"))).max() == 65535
    # The toys get depth in fine steps, two bytes per point.
    deep = np.asarray(picture(client.get(f"{base}/deep"))).astype(int)
    steps, coarse = deep[..., 0] * 256 + deep[..., 1], np.asarray(picture(client.get(f"{base}/depth"))).astype(int)
    assert deep.shape[:2] == coarse.shape and np.median(np.abs(steps / 257 - coarse)) < 1
    assert len(np.unique(steps)) > 256


def test_the_toys_get_the_edges_with_the_depth(client):
    file = jpeg(1280, 640)
    opened = client.post("/api/photos", content=file).json()
    blue = np.asarray(picture(client.get(f"/api/photos/{opened['id']}/deep"))).astype(int)[..., 2]
    photo, _ = imaging.open_photo(file)
    raw, _ = RampModel().predict(photo)
    share = model.edges(photo, imaging.fit_to_photo(imaging.spread(imaging.normalise(raw)), photo, 1280))
    assert np.ptp(blue) > 100 and np.abs(blue - share * 255).max() <= 1


def test_16_bit_file_keeps_the_spacing_of_the_model():
    class NearTwig(RampModel):
        def predict(self, photo, detail="vua"):
            depth, seconds = super().predict(photo, detail)
            depth[:2, :2] = 30
            return depth, seconds

    client = client_for(lambda progress: NearTwig())
    base = f"/api/photos/{client.post('/api/photos', content=jpeg()).json()['id']}"
    shown, measured = (np.asarray(picture(client.get(f"{base}/{view}"))) for view in ("depth", "depth16"))
    assert abs(measured[-1, -1] / 65535 - (9 - 5) / (30 - 5)) < 0.01
    assert shown[-1, -1] > 0.85 * 255


def test_page_files_are_checked_for_updates(client):
    assert client.get("/app.js").headers["cache-control"] == "no-cache"


def test_second_start_uses_the_app_that_is_already_open(monkeypatch, capsys):
    from do_sau import __main__ as start

    listener = start.listen(0)
    port = listener.getsockname()[1]
    app = server.create_app(server.Loader(lambda progress: RampModel()))
    running = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=running.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        assert start.listen(port) is None
        opened = []
        monkeypatch.setattr(start.webbrowser, "open", opened.append)
        monkeypatch.setattr(start, "create_app", None)  # a second app must not even be made
        start.main(["--port", str(port)])
        assert opened == [f"http://127.0.0.1:{port}/"] and "đã mở sẵn" in capsys.readouterr().out
        monkeypatch.setattr(start, "code_version", lambda: "newer")
        assert not start.already_open(port)
    finally:
        running.should_exit = True
        thread.join(5)


def test_another_program_on_the_port_is_not_taken_for_the_app():
    from do_sau import __main__ as start

    def hang_up():
        connection, _ = other.accept()
        connection.close()

    with socket.create_server(("127.0.0.1", 0)) as other:
        threading.Thread(target=hang_up, daemon=True).start()
        assert not start.already_open(other.getsockname()[1])


def test_a_cutout_is_see_through_and_clean_of_the_old_background(client):
    """A red disc before blue, with a soft edge: no blue is left in the edge."""
    y, x = np.mgrid[0:200, 0:300].astype(np.float32)
    cover = np.clip((60 - np.hypot(x - 150, y - 100)) / 6 + 0.5, 0, 1)
    photo = Image.fromarray((cover[..., None] * (220, 30, 30) + (1 - cover[..., None]) * (30, 30, 220)).astype(np.uint8))
    cut = imaging.cutout(photo, 0.1 + 0.8 * (cover > 0.5).astype(np.float32), cover, 0.5, 1, (0.5, 0.5)).astype(int)
    assert np.abs(cut[..., 3] / 255 - cover).max() < 0.05
    edge = (cut[..., 3] > 60) & (cut[..., 3] < 250)
    assert cut[edge][:, 2].max() < 70 and cut[edge][:, 0].min() > 180


def test_cutout_over_the_network(client):
    base = f"/api/photos/{client.post('/api/photos', content=jpeg()).json()['id']}/cutout"
    near = np.asarray(picture(client.get(f"{base}?low=0.5")))
    assert near.shape[2] == 4 and near[:60, :, 3].max() == 0 and near[-60:, :, 3].min() == 255
    assert np.asarray(picture(client.get(f"{base}?low=0.5&spot=0.5,0.9&ground=0,1,0")))[..., 3].max() == 0  # the ramp is all ground
    for wrong in ("spot=1", "spot=a,b", "spot=0.5,2", "ground=1,2", "ground=nan,0,0", "low=2"):
        assert client.get(f"{base}?{wrong}").status_code == 400


def test_what_is_painted_by_hand_has_the_last_word(client):
    base = f"/api/photos/{client.post('/api/photos', content=jpeg()).json()['id']}/cutout"
    plain, painted = (np.asarray(picture(client.get(f"{base}?low=0.5{more}"))).astype(int) for more in ("", "&marks=1,0.05,0.3,0.1,0.6,0.1;0,0.05,0.5,0.9;0,0.02,0.6,0.1"))
    height, width = plain.shape[:2]
    at = lambda picture, x, y: picture[int(y * height), int(x * width)]  # noqa: E731
    photo = np.asarray(picture(client.get(base)))  # without limits everything stays
    assert at(plain, 0.45, 0.1)[3] == 0 and at(painted, 0.45, 0.1)[3] == 255 and np.abs(at(painted, 0.45, 0.1) - at(photo, 0.45, 0.1)).max() <= 1
    assert at(plain, 0.5, 0.9)[3] == 255 and not at(painted, 0.5, 0.9).any()
    assert at(painted, 0.6, 0.1)[3] == 0 and at(painted, 0.64, 0.1)[3] == 255  # a later stroke goes over an earlier one
    far = np.ones((height, width), bool)
    far[: height // 3] = far[height * 2 // 3 :] = False
    assert np.array_equal(plain[far], painted[far])
    assert client.get(f"{base}?marks=" + ";".join(["1,0.05" + ",0.1234,0.4321" * 249] * 9)).status_code == 200  # a long address too
    for wrong in ("1", "1,0.1,0.5", "2,0.1,0.5,0.5", "1,0.1,0.5,1.5", "1,0.1,nan,0", "a", "1,0.1,0.5,0.5;;,", ";".join(["1,0.1" + ",0.5" * 998] * 6)):
        assert client.get(f"{base}?marks={wrong}").status_code == 400, wrong[:30]


def test_options_change_the_picture(client):
    base = f"/api/photos/{client.post('/api/photos', content=jpeg()).json()['id']}"
    assert client.get(f"{base}/map").content != client.get(f"{base}/map?palette=nhiet").content
    assert client.get(f"{base}/map").content != client.get(f"{base}/map?contours=20").content
    assert client.get(f"{base}/focus?focus=0").content != client.get(f"{base}/focus?focus=1").content


def test_a_small_picture_can_be_had_first(client):
    base = f"/api/photos/{client.post('/api/photos?detail=nhanh', content=jpeg(2000, 1000)).json()['id']}"
    assert picture(client.get(f"{base}/map?draft=1")).size == (800, 400)
    assert picture(client.get(f"{base}/focus?draft=1")).size == (480, 240)
    assert picture(client.get(f"{base}/map?draft=1&full=1")).size == (2000, 1000)  # never what is saved
    full, small = (np.asarray(picture(client.get(f"{base}/focus?focus=0.9{more}")).convert("RGB").resize((60, 30)), float) for more in ("", "&draft=1"))
    assert np.abs(full - small).mean() < 6  # and it is the same picture


def test_same_photo_at_another_detail(client):
    first = client.post("/api/photos", content=jpeg()).json()
    second = client.post(f"/api/photos/{first['id']}/again?detail=ky").json()
    assert second["detail"] == "ky" and second["id"] != first["id"]


@pytest.mark.parametrize("data", [b"", b"hello", jpeg()[:900]], ids=["empty", "text", "truncated"])
def test_a_bad_file_is_explained_and_the_next_photo_still_works(client, data):
    reply = client.post("/api/photos", content=data)
    assert reply.status_code == 400 and reply.json()["error"].endswith(".")
    assert client.post("/api/photos", content=jpeg()).status_code == 200


def test_oversized_upload_is_refused(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD", 1000)
    reply = client.post("/api/photos", content=jpeg())
    assert reply.status_code == 413 and "60 MB" in reply.json()["error"]


@pytest.mark.parametrize(
    "path", ["map?palette=x", "map?contours=nan", "map?contours=9999", "focus?focus=2", "focus?strength=abc"]
)
def test_bad_options_are_refused(client, path):
    key = client.post("/api/photos", content=jpeg()).json()["id"]
    assert client.get(f"/api/photos/{key}/{path}").status_code == 400


def test_only_recent_photos_are_kept(client):
    keys = [client.post("/api/photos", content=jpeg()).json()["id"] for _ in range(server.KEEP + 1)]
    assert client.get(f"/api/photos/{keys[0]}/map").status_code == 404
    assert client.get(f"/api/photos/{keys[-1]}/map").status_code == 200


def test_other_websites_cannot_reach_the_app(client):
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 400
    assert client.post("/api/retry", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/retry", headers={"Origin": "http://127.0.0.1:3000"}).status_code == 403
    assert client.post("/api/retry", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/api/retry", headers={"Origin": "http://127.0.0.1:8756", "Sec-Fetch-Site": "same-origin"}).status_code == 204


def test_concurrent_share_runs_edge_model_once(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    opened = client.post("/api/photos?detail=nhanh", content=jpeg(320, 200)).json()
    real_edges, calls = model.edges, []

    def slow_edges(photo, depth):
        time.sleep(0.05)
        calls.append(1)
        return real_edges(photo, depth)

    monkeypatch.setattr(model, "edges", slow_edges)
    urls = [f"/api/photos/{opened['id']}/{view}" for view in ("deep", "focus", "deep", "focus")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(client.get, urls))
    assert all(r.status_code == 200 for r in replies)
    assert len(calls) == 1


def test_open_photo_with_lens_matches_separate_calls():
    from PIL import ExifTags

    file, exif = io.BytesIO(), Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif[ExifTags.IFD.Exif] = {ExifTags.Base.FocalLengthIn35mmFilm: 28}
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (200, 300, 3), np.uint8)).save(file, "JPEG", exif=exif)
    data = file.getvalue()
    photo, profile, focal = imaging.open_photo_with_lens(data)
    old_photo, old_profile = imaging.open_photo(data)
    assert photo.size == old_photo.size == (200, 300)
    assert profile == old_profile
    assert focal == imaging.lens_of(data) and focal[1] is True


def test_model_problem_is_shown_and_can_be_retried():
    attempts = []

    def build(progress):
        attempts.append(1)
        if len(attempts) == 1:
            raise model.ModelError("Chưa tải được mô hình.")
        return RampModel()

    client = client_for(build)
    assert client.get("/api/status").json()["error"] == "Chưa tải được mô hình."
    assert client.post("/api/photos", content=jpeg()).status_code == 503
    client.post("/api/retry")
    time.sleep(0.2)
    assert client.post("/api/photos", content=jpeg()).status_code == 200
