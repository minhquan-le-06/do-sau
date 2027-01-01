"""The local web server. It listens on this computer only and keeps photos in memory, never on disk."""
import base64
import collections
import gc
import hashlib
import pathlib
import secrets
import threading
from urllib.parse import urlsplit

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import imaging, lens, metric, model

STATIC = pathlib.Path(__file__).parent / "static"
MAX_UPLOAD = 60 * 1024 * 1024
KEEP = 4  # photos held in memory
PREVIEW = 1280  # long side of what the page shows; downloads use the full size
MOST_MARKS = 5000  # numbers in all strokes of the brush together
DRAFT = {"map": 800, "focus": 480, "cutout": 640}  # the same for the small pictures that are shown first


def code_version():
    """Changes whenever any file of the app does, so a second start can tell whether the app that is open is the same one."""
    digest = hashlib.sha256()
    for path in sorted(STATIC.parent.rglob("*")):
        if path.is_file() and path.suffix != ".pyc":
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


class PageFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        reply = super().file_response(*args, **kwargs)
        reply.headers["Cache-Control"] = "no-cache"  # ask every time, or the page could mix old and new files after an update
        return reply


class _Cancelled(Exception):
    """Raised inside a download progress callback when the loader is superseded."""


class SameOriginMiddleware:
    """Blocks cross-site state-changing requests (CSRF) against the local server."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            headers = Headers(scope=scope)
            site = headers.get("sec-fetch-site", "").lower()
            origin = headers.get("origin", "")
            host = headers.get("host", "").lower()
            if (site and site not in ("same-origin", "none")) or (origin and urlsplit(origin).netloc.lower() != host):
                reply = JSONResponse({"error": "Yêu cầu từ trang web khác bị từ chối."}, 403)
                await reply(scope, receive, send)
                return
        await self.app(scope, receive, send)


class Loader:
    """Fetches and loads the model in the background, so the page opens at once and can show progress."""

    def __init__(self, build=lambda progress: model.DepthModel(model.fetch(progress=progress))):
        self.build = build
        self.lock = threading.Lock()
        self.model = None
        self.state = "idle"
        self.progress = 0.0
        self.error = ""
        self._generation = 0
        self._cancelled = threading.Event()

    def start(self):
        with self.lock:
            if self.state in ("loading", "ready"):
                return
            self._generation += 1
            generation = self._generation
            cancelled = self._cancelled = threading.Event()
            self.state, self.progress, self.error = "loading", 0.0, ""
        threading.Thread(target=self._run, args=(generation, cancelled), daemon=True).start()

    def forget(self):
        """Give the memory of a model back and cancel any download or load that is still under way."""
        with self.lock:
            self._generation += 1
            self._cancelled.set()
            had = self.model is not None
            self.state, self.model, self.progress, self.error = "idle", None, 0.0, ""
        if had:
            gc.collect()

    def _run(self, generation, cancelled):
        def progress(share):
            if cancelled.is_set():
                raise _Cancelled
            with self.lock:
                if generation == self._generation:
                    self.progress = share

        try:
            loaded = self.build(progress)
            with self.lock:
                if generation != self._generation or cancelled.is_set():
                    loaded = None
                    return
                self.model = loaded
                self.state = "ready"
        except _Cancelled:
            pass
        except model.ModelError as error:
            with self.lock:
                if generation == self._generation and not cancelled.is_set():
                    self.error, self.state = str(error), "error"
        except Exception as error:
            with self.lock:
                if generation == self._generation and not cancelled.is_set():
                    self.error, self.state = f"Không mở được mô hình: {error}", "error"


class Rooms:
    """The models that measure rooms. A file is fetched only when the person asks for it, and one model at a time is in memory."""

    def __init__(self, files=metric.FILES, build=lambda path: metric.MetricModel(path)):
        fetch = lambda file, progress: model.fetch(url=file.url, sha256=file.sha256, size=file.size, name=file.name, progress=progress)
        self.files = files
        self.loaders = {kind: Loader(lambda progress, file=file: build(fetch(file, progress))) for kind, file in files.items()}

    def start(self, kind):
        for other, loader in self.loaders.items():
            if other != kind:
                loader.forget()
        self.loaders[kind].start()

    def status(self):
        return {
            kind: {
                "state": loader.state,
                "here": self.files[kind].here(),
                "progress": loader.progress,
                "error": loader.error,
                "megabytes": round(self.files[kind].size / 1e6),
                "off": self.files[kind].off,
            }
            for kind, loader in self.loaders.items()
        }

    def model(self, kind):
        loader = self.loaders[kind]
        if loader.state != "ready":
            raise HTTPException(503, loader.error or "Mô hình đo phòng đang được chuẩn bị. Đợi một chút rồi thử lại.")
        return loader.model


class Scene:
    """One photo and its depth."""

    def __init__(self, photo, profile, network, detail, focal, metric=None, metric_lock=None):
        self.photo, self.profile, self.focal = photo, profile, focal
        self.metric = {} if metric is None else metric  # what the models for rooms said, by model
        self._metric_lock = threading.Lock() if metric_lock is None else metric_lock
        self._share = None
        self._share_lock = threading.Lock()
        raw, self.seconds = network.predict(photo, detail)
        self.measured = imaging.normalise(raw)
        self.shown = imaging.spread(self.measured)
        self.beyond = imaging.beyond(raw)
        self.preview = imaging.shrink(photo, PREVIEW)

    @property
    def share(self):
        """See edges() in model.py. Only the toys and the refocused picture need it."""
        if self._share is None:
            with self._share_lock:
                if self._share is None:
                    self._share = model.edges(self.preview, imaging.fit_to_photo(self.shown, self.preview, PREVIEW))
        return self._share

    def metric_of(self, kind, network):
        """Run the room model at most once per photo and model, even under concurrent requests."""
        if kind not in self.metric:
            with self._metric_lock:
                if kind not in self.metric:
                    self.metric[kind] = network.look(self.photo)
        return self.metric[kind]


def create_app(loader=None, hosts=("127.0.0.1", "localhost"), rooms=None):
    loader, rooms = loader or Loader(), rooms or Rooms()
    scenes = collections.OrderedDict()
    guard = threading.Lock()
    code = code_version()

    def scene_of(request):
        with guard:
            scene = scenes.get(request.path_params["key"])
        if scene is None:
            raise HTTPException(404, "Ảnh này không còn trong bộ nhớ. Hãy mở lại ảnh.")
        return scene

    def network():
        if loader.state != "ready":
            raise HTTPException(503, loader.error or "Mô hình đang được chuẩn bị. Đợi một chút rồi thử lại.")
        return loader.model

    def add(photo, profile, detail, focal, metric, metric_lock=None):
        scene = Scene(photo, profile, network(), detail, focal, metric, metric_lock)
        key = secrets.token_urlsafe(9)
        with guard:
            scenes[key] = scene
            while len(scenes) > KEEP:
                scenes.popitem(last=False)
        return {
            "id": key,
            "width": photo.width,
            "height": photo.height,
            "detail": detail,
            "seconds": round(scene.seconds, 3),
            "beyond": round(scene.beyond, 4),
            "lens": {"mm": round(focal[0] / lens.equivalent(1, *photo.size), 1), "read": focal[1]},
        }

    async def status(request):
        ready = loader.state == "ready"
        return JSONResponse(
            {
                "app": "do-sau",
                "code": code,
                "state": loader.state,
                "progress": loader.progress,
                "error": loader.error,
                "model": model.NAME,
                "megabytes": round(model.SIZE / 1e6),
                "cpu": model.cpu_name(),
                "providers": loader.model.providers if ready else [],
            }
        )

    async def retry(request):
        loader.start()
        return Response(status_code=204)

    async def open_photo(request):
        network()
        detail = choice(request, "detail", model.DETAILS, "vua")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "Tệp lớn hơn 60 MB. Hãy thu nhỏ rồi mở lại.")
        raw = bytes(data)
        del data
        photo, profile, focal = await run_in_threadpool(imaging.open_photo_with_lens, raw)
        del raw
        return JSONResponse(await run_in_threadpool(add, photo, profile, detail, focal, {}))

    async def again(request):
        """The same photo at another level of detail."""
        old = scene_of(request)
        detail = choice(request, "detail", model.DETAILS, "vua")
        return JSONResponse(await run_in_threadpool(add, old.photo, old.profile, detail, old.focal, old.metric, old._metric_lock))

    async def room_status(request):
        return JSONResponse(rooms.status())

    async def room_start(request):
        kind = request.path_params["kind"]
        if kind not in rooms.files:
            raise HTTPException(404, "Không có mô hình này.")
        rooms.start(kind)
        return Response(status_code=204)

    async def room(request):
        """The room of a photo in metres. The model looks at a photo once; for another lens only the walls are done again."""
        scene = scene_of(request)
        kind = choice(request, "model", rooms.files, "nho")
        focal = lens.equivalent(number(request, "mm", 0, 8, 400), *scene.photo.size) if "mm" in request.query_params else scene.focal[0]
        raw, seconds = await run_in_threadpool(scene.metric_of, kind, rooms.model(kind))
        z, up, front = await run_in_threadpool(metric.build, raw, focal)
        return JSONResponse(
            {
                "model": kind,
                "seconds": round(seconds, 2),
                "width": z.shape[1],
                "height": z.shape[0],
                "focal": focal,
                "up": up.tolist(),
                "front": front.tolist(),
                "depth": base64.b64encode(metric.pack(z)).decode(),
            }
        )

    async def picture(request):
        scene = scene_of(request)
        view = request.path_params["view"]
        full = request.query_params.get("full") == "1"
        options = {
            "palette": choice(request, "palette", imaging.PALETTES, "haido"),
            "contours": round(number(request, "contours", 0, 0, 60)),
            "focus": number(request, "focus", 0.8, 0, 1),
            "strength": number(request, "strength", 0.5, 0, 1),
            "draft": request.query_params.get("draft") == "1",
            "low": number(request, "low", 0, 0, 1),
            "high": number(request, "high", 1, 0, 1),
            "spot": numbers(request, "spot", 2, 0, 1),
            "ground": numbers(request, "ground", 3, -100, 100),
            "marks": strokes(request, "marks"),
        }
        if view not in VIEWS:
            raise HTTPException(404, "Không có kiểu xem này.")
        body = await run_in_threadpool(render, scene, view, full, options)
        headers = {"Cache-Control": "private, max-age=3600"}
        return Response(body, media_type="image/jpeg" if VIEWS[view][0] == "jpg" else "image/png", headers=headers)

    async def on_photo_error(request, error):
        return JSONResponse({"error": str(error)}, 400)

    async def on_http_error(request, error):
        return JSONResponse({"error": error.detail}, error.status_code)

    app = Starlette(
        routes=[
            Route("/api/status", status),
            Route("/api/retry", retry, methods=["POST"]),
            Route("/api/room", room_status),
            Route("/api/room/{kind}", room_start, methods=["POST"]),
            Route("/api/photos", open_photo, methods=["POST"]),
            Route("/api/photos/{key}/again", again, methods=["POST"]),
            Route("/api/photos/{key}/room", room, methods=["POST"]),
            Route("/api/photos/{key}/{view}", picture),
            Mount("/", PageFiles(directory=STATIC, html=True)),
        ],
        # Only this computer's own names: stops other websites from reaching the app through a fake domain or cross-site POST.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=list(hosts)), Middleware(SameOriginMiddleware)],
        exception_handlers={imaging.PhotoError: on_photo_error, HTTPException: on_http_error},
    )
    app.state.loader = loader
    return app


def render(scene, view, full, options):
    kind, draw = VIEWS[view]
    side = DRAFT.get(view, PREVIEW) if options["draft"] and not full else PREVIEW
    photo = scene.photo if full else scene.preview if side == PREVIEW else imaging.shrink(scene.preview, side)
    # The 16-bit file is for other programs, so it holds the model's own spacing.
    # For a small photo the map and the toys get more points than the photo has, or lines and edges would be a few coarse blocks.
    depth = imaging.fit_to_photo(scene.measured if view == "depth16" else scene.shown, photo, side if view in ("map", "deep") else 0)
    pixels, profile = draw(scene, photo, depth, options)
    return imaging.encode(pixels, kind, profile)


# name in the URL: file type and how to draw it
VIEWS = {
    "photo": ("jpg", lambda s, photo, depth, o: (np.asarray(photo), s.profile)),
    "map": ("png", lambda s, photo, depth, o: (imaging.draw_map(depth, o["palette"], o["contours"]), None)),
    "focus": ("jpg", lambda s, photo, depth, o: (imaging.refocus(photo, depth, imaging.fit_to_photo(s.share, photo), o["focus"], o["strength"]), s.profile)),
    "cutout": ("png", lambda s, photo, depth, o: (imaging.cutout(photo, depth, imaging.fit_to_photo(s.share, photo), o["low"], o["high"], o["spot"], o["ground"], o["marks"]), s.profile)),
    "depth": ("png", lambda s, photo, depth, o: (np.round(depth * 255).astype(np.uint8), None)),
    "relief": ("png", lambda s, photo, depth, o: (np.round(imaging.relief(depth) * 255).astype(np.uint8), None)),
    "deep": ("png", lambda s, photo, depth, o: (imaging.for_toys(imaging.cut(depth), imaging.fit_to_photo(s.share, photo, PREVIEW)), None)),
    "depth16": ("png", lambda s, photo, depth, o: (np.round(depth * 65535).astype(np.uint16), None)),
}


def choice(request, name, allowed, default):
    value = request.query_params.get(name, default)
    if value not in allowed:
        raise HTTPException(400, f"Giá trị '{name}' không hợp lệ.")
    return value


def number(request, name, default, low, high):
    try:
        value = float(request.query_params.get(name, default))
    except ValueError:
        value = float("nan")
    if not low <= value <= high:
        raise HTTPException(400, f"Giá trị '{name}' phải từ {low} đến {high}.")
    return value


def strokes(request, name):
    """What was painted on the photo: strokes with ; between them, each as keep (1) or not (0), size of the brush, x, y, x, y, ..."""
    try:
        marks = [[float(value) for value in stroke.split(",")] for stroke in request.query_params.get(name, "").split(";") if stroke]
    except ValueError:
        marks = [[]]
    right = all(len(mark) >= 4 and len(mark) % 2 == 0 and mark[0] in (0, 1) and all(0 <= value <= 1 for value in mark) for mark in marks)
    if not right or sum(map(len, marks)) > MOST_MARKS:
        raise HTTPException(400, f"Giá trị '{name}' không phải là các nét cọ trên ảnh.")
    return marks


def numbers(request, name, count, low, high):
    """Several numbers with commas between them, or None when they aren't given."""
    if name not in request.query_params:
        return None
    try:
        values = [float(value) for value in request.query_params[name].split(",")]
    except ValueError:
        values = []
    if len(values) != count or not all(low <= value <= high for value in values):
        raise HTTPException(400, f"Giá trị '{name}' phải là {count} số từ {low} đến {high}.")
    return values
