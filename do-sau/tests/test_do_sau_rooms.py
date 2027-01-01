"""The tab that measures rooms: from the file of a photo to metres."""
import base64
import hashlib
import http.server
import io
import json
import pathlib
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest
from PIL import ExifTags, Image
from starlette.testclient import TestClient

from do_sau import lens, metric, model, room, server
from test_do_sau_server import RampModel

FOCAL = 0.9
STATIC = pathlib.Path(server.__file__).parent / "static"


def box(height=240, width=320, focal=FOCAL, half=2.0, floor=1.4, ceiling=1.3, back=5.0, nod=0.0):
    """Depth of a room seen from inside. `nod`: degrees by which the camera looks down."""
    ray = room.points(np.ones((height, width)), (focal, focal))
    c, s = np.cos(np.radians(nod)), np.sin(np.radians(nod))
    right, down, away = ray[..., 0], c * ray[..., 1] + s * ray[..., 2], c * ray[..., 2] - s * ray[..., 1]
    with np.errstate(divide="ignore"):
        return np.min([half / np.abs(right), np.where(down > 0, floor / down, ceiling / -down), np.where(away > 0, back / away, np.inf)], 0).astype(np.float32)


class BoxModel:
    """Stands in for Metric3D: whatever the photo, it sees that room, through a lens of 1 photo height as MetricModel says it."""

    looks = 0

    def look(self, photo):
        self.looks += 1
        return box(*photo.size[::-1]) / FOCAL, 0.5


def client_for(build):
    loader = server.Loader(lambda progress: RampModel())
    loader.start()
    rooms = server.Rooms(files={kind: metric.File(kind, "http://127.0.0.1:9/none", "0" * 64, 10, {}) for kind in ("nho", "lon")}, build=build)
    client = TestClient(server.create_app(loader, rooms=rooms), base_url="http://127.0.0.1:8756")
    client.rooms = rooms
    return client


def wait(client, kind, until="ready"):
    for _ in range(500):
        status = client.get("/api/room").json()[kind]
        if status["state"] == until:
            return status
        time.sleep(0.01)
    raise AssertionError(status)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(model, "fetch", lambda **given: given["name"])
    made = {}
    client = client_for(lambda path: made.setdefault(path, BoxModel()))
    client.made = made
    return client


def photo(width=320, height=240, mm=None, side=1):
    file, exif = io.BytesIO(), Image.Exif()
    exif[ExifTags.Base.Orientation] = side
    if mm:
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.FocalLengthIn35mmFilm: mm}
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)).save(file, "JPEG", exif=exif)
    return file.getvalue()


def depth_of(answer):
    steps = np.frombuffer(base64.b64decode(answer["depth"]), "<u2").reshape(answer["height"], answer["width"])
    return np.exp((steps.astype(np.float32) - 32768) / 4000)


def opened(client, **given):
    return client.post("/api/photos?detail=nhanh", content=photo(**given)).json()


def test_nothing_is_fetched_before_somebody_asks(client):
    status = client.get("/api/room").json()
    assert {kind: one["state"] for kind, one in status.items()} == {"nho": "idle", "lon": "idle"}
    opened(client)
    assert client.get("/api/room").json() == status and not client.made
    assert client.post(f"/api/photos/{opened(client)['id']}/room").status_code == 503
    assert client.post("/api/room/khac").status_code == 404


def test_a_room_in_metres(client):
    client.post("/api/room/nho")
    wait(client, "nho")
    shot = opened(client, mm=round(FOCAL / lens.equivalent(1, 320, 240)))
    assert shot["lens"]["read"]
    answer = client.post(f"/api/photos/{shot['id']}/room").json()
    true = box(answer["height"], answer["width"])
    assert (answer["width"], answer["height"]) == (640, 480)
    assert np.median(np.abs(depth_of(answer) / true - 1)) < 0.02  # the lens is in whole mm
    assert np.degrees(np.arccos(np.dot(answer["up"], [0, -1, 0]))) < 1
    assert abs(np.dot(answer["up"], answer["front"])) < 1e-6
    # For another lens the model needn't look again, and all depths grow with it.
    wider = client.post(f"/api/photos/{shot['id']}/room?mm={shot['lens']['mm'] / 2}").json()
    assert wider["focal"] == pytest.approx(answer["focal"] / 2, rel=0.01) and client.made["nho"].looks == 1
    assert np.median(depth_of(wider)) < 0.7 * np.median(depth_of(answer))
    # Another detail for the other tabs makes a new photo of it, for which the model needn't look again either.
    again = client.post(f"/api/photos/{shot['id']}/again?detail=vua").json()
    assert again["lens"] == shot["lens"]
    client.post(f"/api/photos/{again['id']}/room")
    assert client.made["nho"].looks == 1


def test_the_lens_of_a_photo(client):
    lying = opened(client, width=320, height=240, mm=26, side=6)  # held upright, kept on its side
    assert (lying["width"], lying["height"]) == (240, 320) and lying["lens"] == {"mm": 26.0, "read": True}
    assert opened(client)["lens"] == {"mm": lens.USUAL, "read": False}
    assert client.post(f"/api/photos/{lying['id']}/room?mm=5").status_code == 400


def test_one_model_at_a_time_is_in_memory(client):
    for kind, other in (("nho", "lon"), ("lon", "nho")):
        client.post(f"/api/room/{kind}")
        wait(client, kind)
        assert client.get("/api/room").json()[other]["state"] == "idle" and client.rooms.loaders[other].model is None


def test_switching_room_model_while_loading_cancels_the_first(monkeypatch):
    monkeypatch.setattr(model, "fetch", lambda **given: given["name"])
    entered, release, done = threading.Event(), threading.Event(), threading.Event()

    def build(path):
        if path == "lon":
            entered.set()
            release.wait(5)
            done.set()
            return BoxModel()
        return BoxModel()

    client = client_for(build)
    client.post("/api/room/lon")
    assert entered.wait(5)
    assert client.get("/api/room").json()["lon"]["state"] == "loading"
    client.post("/api/room/nho")
    wait(client, "nho")
    release.set()
    assert done.wait(5)
    time.sleep(0.05)
    status = client.get("/api/room").json()
    assert status["nho"]["state"] == "ready"
    assert status["lon"]["state"] == "idle" and client.rooms.loaders["lon"].model is None


def test_concurrent_room_requests_run_metric_model_once(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    class SlowBoxModel(BoxModel):
        def look(self, photo):
            time.sleep(0.05)
            return super().look(photo)

    monkeypatch.setattr(model, "fetch", lambda **given: given["name"])
    made = {}
    client = client_for(lambda path: made.setdefault(path, SlowBoxModel()))
    client.post("/api/room/nho")
    wait(client, "nho")
    shot = opened(client, mm=28)
    urls = [f"/api/photos/{shot['id']}/room?mm={mm}" for mm in (24, 28, 35, 50)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(client.post, urls))
    assert all(r.status_code == 200 for r in replies)
    assert made["nho"].looks == 1


def test_a_failed_download_says_so_and_can_be_tried_again(tmp_path, monkeypatch):
    content = bytes(range(256)) * 40

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    host = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=host.serve_forever, daemon=True).start()
    monkeypatch.setattr(model, "FOLDER", tmp_path)
    monkeypatch.setattr(model.fetch, "__defaults__", (tmp_path, *model.fetch.__defaults__[1:]))
    monkeypatch.setattr(model.time, "sleep", lambda seconds: None)
    good = metric.File("nho", f"http://127.0.0.1:{host.server_port}/", hashlib.sha256(content).hexdigest(), len(content), {})
    rooms = server.Rooms(files={"nho": metric.File("nho", good.url, "1" * 64, good.size, {})}, build=lambda path: path.read_bytes())
    rooms.start("nho")
    while rooms.status()["nho"]["state"] == "loading":
        time.sleep(0.01)
    assert rooms.status()["nho"]["state"] == "error" and rooms.status()["nho"]["error"] and not rooms.status()["nho"]["here"]
    rooms = server.Rooms(files={"nho": good}, build=lambda path: path.read_bytes())
    rooms.start("nho")
    while rooms.status()["nho"]["state"] == "loading":
        time.sleep(0.01)
    host.shutdown()
    assert rooms.model("nho") == content and rooms.status()["nho"]["here"]


@pytest.mark.parametrize("every", [0, 2, 4])
@pytest.mark.parametrize("size", [(400, 300), (300, 400), (900, 200), (160, 90), (172, 100), (100, 900)])
def test_the_photo_is_handed_to_the_model_whole_and_in_the_middle(size, every):
    class Session:
        def get_inputs(self):
            return [type("Input", (), {"name": name}) for name in ("pixel_values", *(("keep", "weigh", "back", "grid") if every else ()))]

        def run(self, names, given):
            seen = given["pixel_values"]
            assert seen.shape == (1, 3, *metric.FRAME) and seen.dtype == np.float32
            if not every:
                return [seen[:, 0]]  # as if depth were how red the photo is there
            # The same for the part that it was asked for, which lies where the square in its middle came from.
            down, across = given["grid"]
            middle = given["keep"][given["back"][metric.OWN + down // 2 * across + across // 2]] - metric.OWN
            top, left = middle // (metric.FRAME[1] // metric.PATCH) - down // 2, middle % (metric.FRAME[1] // metric.PATCH) - across // 2
            assert len(given["back"]) == metric.OWN + down * across and len(given["keep"]) == len(given["weigh"])
            return [seen[:, 0, top * metric.PATCH : (top + down) * metric.PATCH, left * metric.PATCH : (left + across) * metric.PATCH]]

    made = metric.MetricModel.__new__(metric.MetricModel)
    made.session, made.every, made.lock = Session(), every, threading.Lock()
    red = np.zeros((size[1], size[0], 3), np.uint8)
    red[..., 0] = np.linspace(20, 220, size[0])[None] * 0.5 + np.linspace(20, 220, size[1])[:, None] * 0.5
    depth, _ = made.look(Image.fromarray(red))
    assert depth.shape[1] / depth.shape[0] == pytest.approx(size[0] / size[1], rel=0.02)
    # The answer is for a lens of 1000 points; this many of the photo's heights fit into that.
    assert depth[0, 0] == pytest.approx(20 * depth.shape[0] / 1000, rel=0.1)
    assert depth[-1, -1] == pytest.approx(220 * depth.shape[0] / 1000, rel=0.03)


@pytest.mark.parametrize("size", [(400, 300), (300, 400), (2048, 1364), (900, 200), (160, 90), (172, 100), (100, 900)])
@pytest.mark.parametrize("every", [2, 4])
def test_the_empty_squares_that_stay_out_are_counted(size, every):
    scale = min(metric.FRAME[0] / size[1], metric.FRAME[1] / size[0])
    width, height = (round(side * scale) for side in size)
    told, _ = metric.squares((metric.FRAME[0] - height) // 2, (metric.FRAME[1] - width) // 2, height, width, every)
    all_squares = metric.FRAME[0] * metric.FRAME[1] // metric.PATCH**2
    assert np.exp(told["weigh"]).sum() == pytest.approx(metric.OWN + all_squares)
    assert np.array_equal(np.unique(told["keep"]), told["keep"]) and told["keep"][-1] < metric.OWN + all_squares
    assert size != (300, 400) or len(told["keep"]) < all_squares * 0.6
    assert (len(told["keep"]) == metric.OWN + all_squares) == (size in ((160, 90), (172, 100)))  # hardly anything is empty


def test_the_fetched_file_is_used_alone_when_the_graph_does_not_open(tmp_path, monkeypatch, capsys):
    class Session:
        def __init__(self, path, hold):
            if broken and "graph" in path.name:
                raise RuntimeError("no such thing here")
            self.name = path.name

        def get_modelmeta(self):
            return type("Meta", (), {"custom_metadata_map": {"every": "4"} if "graph" in self.name else {}})

    monkeypatch.setattr(metric, "GRAPHS", tmp_path / "graphs")
    monkeypatch.setattr(model, "open_session", Session)
    metric.GRAPHS.mkdir()
    (tmp_path / "some.onnx").write_bytes(b"weights")
    broken = False
    made = metric.MetricModel(tmp_path / "some.onnx")
    assert (made.session.name, made.every) == ("some.onnx", 0)
    (metric.GRAPHS / "some.onnx").write_bytes(b"graph")
    made = metric.MetricModel(tmp_path / "some.onnx")
    assert (made.session.name, made.every) == ("some.graph.onnx", 4) and (tmp_path / "some.graph.onnx").read_bytes() == b"graph"
    broken = True
    made = metric.MetricModel(tmp_path / "some.onnx")
    assert (made.session.name, made.every) == ("some.onnx", 0) and "no such thing here" in capsys.readouterr().out


def test_the_fetched_file_takes_over_when_the_graph_fails_at_work(tmp_path, monkeypatch, capsys):
    class Session:
        def __init__(self, path, hold):
            self.name = path.name

        def get_inputs(self):
            return [type("Input", (), {"name": "pixel_values"})]

        def run(self, names, given):
            if "graph" in self.name:
                raise RuntimeError("out of something")
            assert list(given) == ["pixel_values"]
            return [given["pixel_values"][:, 0]]

    monkeypatch.setattr(model, "open_session", Session)
    made = metric.MetricModel.__new__(metric.MetricModel)
    made.path, made.session, made.every, made.lock = tmp_path / "some.onnx", Session(tmp_path / "some.graph.onnx", False), 2, threading.Lock()
    grey = Image.new("RGB", (300, 400), (90, 90, 90))
    depth, _ = made.look(grey)
    assert depth == pytest.approx(90 * depth.shape[0] / 1000) and (made.session.name, made.every) == ("some.onnx", 0)
    assert np.array_equal(made.look(grey)[0], depth) and capsys.readouterr().out.count("out of something") == 1


@pytest.mark.parametrize("kind", metric.FILES)
def test_there_is_a_graph_for_each_file_that_is_fetched(kind):
    file = metric.FILES[kind]
    graph = (metric.GRAPHS / f"{file.path().stem}.onnx").read_bytes()
    assert len(graph) < 2e6 and file.path().name.encode() in graph  # where it looks for the weights


@pytest.mark.parametrize("nod", [-20, 0, 15, 30])
def test_up_is_found_when_the_camera_nods(nod):
    z, up, front = metric.build(box(480, 640, nod=nod) / FOCAL, FOCAL)
    true = np.array([0, -np.cos(np.radians(nod)), -np.sin(np.radians(nod))])
    assert np.degrees(np.arccos(np.clip(up @ true, -1, 1))) < 2
    sideways = abs(front[0])
    assert abs(up @ front) < 1e-6 and (sideways > 0.99 or sideways < 0.05)  # square to one of the walls


def test_a_photo_without_any_wall_counts_as_level():
    noise = np.random.default_rng(0).uniform(1, 9, (60, 80)).astype(np.float32)
    _, up, front = metric.build(noise, FOCAL)
    assert up.tolist() == [0, -1, 0] and front.tolist() == [0, 0, -1]


# The page's own part, run in Node

SCRIPT = """
import { Room, readMetres } from "STATIC/room.js";
import { Space, extent, surface, toGlb } from "STATIC/space.js";
import { readFileSync } from "node:fs";
const answer = JSON.parse(readFileSync(0));
const room = new Room(answer), out = {};
out.typed = ["2,43", " 2.43 m", "2m43", "2m5", "2m05", "2m 43cm", "2m 5cm", "243", "243cm", "2430 mm", "85 cm", "12", "0", "0m0", "0m00", "120m5", "abc", "", "-2", "2,4,3"].map(readMetres);
const floor = [[0.3, 0.9], [0.7, 0.9]], wall = [[0.45, 0.4], [0.55, 0.6]];
out.floor = room.length(floor);
out.point = room.point([0.25, 0.75]);
room.learn([{ ends: floor, true: 2 * out.floor }]);
out.twice = [room.length(floor), room.length(wall), room.bend];
const spots = [[0.1, 0.1], [0.5, 0.5], [0.9, 0.7]];
const it = { room, extent: extent(surface(room), room.up, room.front) };
const views = Space.prototype.views.call(it);
const seen = (view) => spots.map((spot) => Space.prototype.seen.call(it, room.point(spot), Space.prototype.matrix.call(it, view)));
out.spots = spots;
out.same = seen(views.photo);
out.above = Space.prototype.matrix.call(it, views.above).eye;
out.extent = it.extent;
out.plan = [[-1, 1.4, 3], [1, 1.4, 3], [-1, -1, 3]].map((p) => Space.prototype.seen.call(it, p.map((v) => 2 * v), Space.prototype.matrix.call(it, views.above)));
out.wideGrid = Space.prototype.net.call({ room, extent: { ...it.extent, low: [-50, -50], high: [50, 50] } }).length;
out.glb = Buffer.from(toGlb(room, new Uint8Array([255, 216, 255]))).toString("base64");
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def page():
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    z = box(480, 640)
    answer = {"width": 640, "height": 480, "focal": FOCAL, "up": [0, -1, 0], "front": [0, 0, -1], "depth": base64.b64encode(metric.pack(z)).decode()}
    script = SCRIPT.replace("STATIC", STATIC.as_uri())
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(answer), capture_output=True, text=True, check=True, timeout=60).stdout)


def test_what_people_type(page):
    assert page["typed"] == [2.43, 2.43, 2.43, 2.5, 2.05, 2.43, 2.05, 2.43, 2.43, 2.43, 0.85, 12, None, None, None, None, None, None, None, None]


def test_floor_grid_stays_present_with_distant_outliers(page):
    assert page["wideGrid"] > 0


def test_lengths_on_the_page(page):
    away = 1.4 / (0.4 / FOCAL)  # where the floor is at nine tenths of the photo
    assert page["floor"] == pytest.approx(0.4 * 640 / 480 / FOCAL * away, rel=0.005)
    assert page["point"] == pytest.approx([-0.25 * 640 / 480 / FOCAL * 5, 0.25 / FOCAL * 5, 5], rel=0.01)
    twice, wall, bend = page["twice"]
    assert twice == pytest.approx(2 * page["floor"], rel=1e-6) and bend == 0
    assert wall == pytest.approx(2 * np.hypot(0.1 * 640 / 480, 0.2) / FOCAL * 5, rel=0.01)


def test_the_eye_that_took_the_photo_sees_the_photo(page):
    assert np.allclose(page["same"], page["spots"], atol=1e-3)


def test_the_floor_plan(page):
    assert page["extent"]["floor"] == pytest.approx(-2 * 1.4, rel=0.03) and page["extent"]["top"] == pytest.approx(2 * 1.3, rel=0.03)
    assert page["above"][1] < -10  # far over the room
    (left, right, high) = page["plan"]
    assert left[0] < right[0] and left[1] == pytest.approx(right[1], abs=1e-3)
    assert np.allclose(left, high, atol=0.03)  # high and low things stand at the same place, as on a plan


def test_the_file_for_other_programs(page):
    data = base64.b64decode(page["glb"])
    magic, version, length, size, kind = np.frombuffer(data[:20], "<u4")
    assert (data[:4], version, length, data[16:20]) == (b"glTF", 2, len(data), b"JSON")
    told, body = json.loads(data[20 : 20 + size]), data[28 + size :]
    views = told["bufferViews"]
    assert told["buffers"][0]["byteLength"] == len(body) and all(view["byteOffset"] % 4 == 0 for view in views)
    places = np.frombuffer(body, "<f4", told["accessors"][0]["count"] * 3, views[0]["byteOffset"]).reshape(-1, 3)
    faces = np.frombuffer(body, "<u4", told["accessors"][2]["count"], views[2]["byteOffset"]).reshape(-1, 3)
    assert faces.max() < len(places)
    assert np.allclose(places.min(0), told["accessors"][0]["min"]) and np.allclose(places.max(0), told["accessors"][0]["max"])
    # Upright, in metres, the floor at height 0, and every surface faces into the room, so that viewers show it from there.
    assert places[:, 1].min() == pytest.approx(0, abs=0.1) and np.ptp(places[:, 1]) == pytest.approx(2 * 2.7, rel=0.03)
    a, b, c = (places[faces[:, i]] for i in range(3))
    normal, camera = np.cross(b - a, c - a), np.array([0, 2 * 1.4, 0])
    assert (np.einsum("ij,ij->i", normal, camera - a) > 0).all()
