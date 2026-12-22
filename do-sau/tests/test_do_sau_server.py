import io
import time

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from do_sau import model, server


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
    base = f"/api/photos/{opened['id']}"
    for view in server.VIEWS:
        assert picture(client.get(f"{base}/{view}")).size == (1280, 640)
        assert picture(client.get(f"{base}/{view}?full=1")).size == (2000, 1000)
    depth = np.asarray(picture(client.get(f"{base}/depth")))
    assert depth[0].max() < 5 and depth[-1].min() > 250
    assert np.asarray(picture(client.get(f"{base}/depth16"))).max() == 65535


def test_options_change_the_picture(client):
    base = f"/api/photos/{client.post('/api/photos', content=jpeg()).json()['id']}"
    assert client.get(f"{base}/map").content != client.get(f"{base}/map?palette=nhiet").content
    assert client.get(f"{base}/map").content != client.get(f"{base}/map?contours=20").content
    assert client.get(f"{base}/focus?focus=0").content != client.get(f"{base}/focus?focus=1").content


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
