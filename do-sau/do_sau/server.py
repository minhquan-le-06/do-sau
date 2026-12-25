"""The local web server. It listens on this computer only and keeps photos in memory, never on disk."""
import base64
import collections
import functools
import hashlib
import pathlib
import secrets
import threading

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import glass, imaging, lens, metric, model

STATIC = pathlib.Path(__file__).parent / "static"
MAX_UPLOAD = 60 * 1024 * 1024
KEEP = 4  # photos held in memory
PREVIEW = 1280  # long side of what the page shows; downloads use the full size
DRAFT = {"map": 800, "focus": 480}  # the same for the small pictures that are shown first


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


class Forgotten(Exception):
    """The person chose another model before this one was open."""


class Loader:
    """Fetches and loads the model in the background, so the page opens at once and can show progress."""

    def __init__(self, build=lambda progress: model.DepthModel(model.fetch(progress=progress))):
        self.build = build
        self.lock = threading.Lock()
        self.model = None
        self.wanted = False
        self.state = "idle"
        self.progress = 0.0
        self.error = ""

    def start(self):
        with self.lock:
            self.wanted = True
            if self.state in ("loading", "ready"):
                return
            self.state, self.progress, self.error = "loading", 0.0, ""
        threading.Thread(target=self._run, daemon=True).start()

    def forget(self):
        """Give the memory of a model back that isn't used now. A file that is still being fetched is fetched to its end."""
        with self.lock:
            self.wanted = False
            if self.state != "ready":
                return
            self.state, self.model = "idle", None
        model.give_back()

    def _run(self):
        def progress(share):
            self.progress = share

        while True:
            made, state, error = None, "idle", ""
            try:
                made, state = self.build(progress), "ready"
            except Forgotten:
                pass
            except model.ModelError as problem:
                state, error = "error", str(problem)
            except Exception as problem:
                state, error = "error", f"Không mở được mô hình: {problem}"
            with self.lock:
                if state == "idle" and self.wanted:
                    continue  # forgotten, and then chosen once more
                if state == "ready" and not self.wanted:
                    made, state = None, "idle"
                self.model, self.state, self.error = made, state, error
            return model.give_back()  # what opening it took besides


class Rooms:
    """The models that measure rooms. A file is fetched only when the person asks for it, and one kind at a time is in memory."""

    def __init__(self, kinds=metric.KINDS, build=metric.open_kind):
        self.kinds, self.build = kinds, build
        self.loaders = {kind: Loader(lambda progress, kind=kind: self._load(kind, progress)) for kind in kinds}
        self.asked = ""
        self.opening = threading.Lock()
        self.fetching = {file: threading.Lock() for kind in kinds.values() for file in kind.files}  # two kinds may need the same file

    def start(self, kind):
        self.asked = kind
        for other, loader in self.loaders.items():
            if other != kind:
                loader.forget()
        self.loaders[kind].start()

    def _load(self, kind, progress):
        missing, paths, done = [file for file in self.kinds[kind].files if not file.here()], [], 0
        total = sum(file.size for file in missing)
        for file in self.kinds[kind].files:
            if self.asked != kind:
                raise Forgotten
            with self.fetching[file]:
                paths.append(model.fetch(url=file.url, sha256=file.sha256, size=file.size, name=file.name, progress=lambda share: progress((done + share * file.size) / total)))
            if file in missing:
                done += file.size
                progress(done / total)
        with self.opening:
            if self.asked != kind:
                raise Forgotten
            return self.build(self.kinds[kind], paths)

    def status(self):
        return {
            kind: {
                "state": loader.state,
                "here": all(file.here() for file in self.kinds[kind].files),
                "progress": loader.progress,
                "error": loader.error,
                "megabytes": round(sum(file.size for file in self.kinds[kind].files if not file.here()) / 1e6),  # that are still missing
                "off": self.kinds[kind].off,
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

    def __init__(self, photo, profile, network, detail, focal):
        self.photo, self.profile, self.focal = photo, profile, focal
        self.metric = {}  # what the models for rooms said, by model
        raw, self.seconds = network.predict(photo, detail)
        self.measured = imaging.normalise(raw)
        self.shown = imaging.spread(self.measured)
        self.beyond = imaging.beyond(raw)
        self.preview = imaging.shrink(photo, PREVIEW)

    @functools.cached_property
    def share(self):
        """See edges() in model.py. Only the toys and the refocused picture need it."""
        return model.edges(self.preview, imaging.fit_to_photo(self.shown, self.preview, PREVIEW))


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

    def add(photo, profile, detail, focal, metric):
        scene = Scene(photo, profile, network(), detail, focal)
        scene.metric = metric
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
        photo, profile = await run_in_threadpool(imaging.open_photo, bytes(data))
        return JSONResponse(await run_in_threadpool(add, photo, profile, detail, imaging.lens_of(bytes(data)), {}))

    async def again(request):
        """The same photo at another level of detail."""
        old = scene_of(request)
        detail = choice(request, "detail", model.DETAILS, "vua")
        return JSONResponse(await run_in_threadpool(add, old.photo, old.profile, detail, old.focal, old.metric))

    async def room_status(request):
        return JSONResponse(rooms.status())

    async def room_start(request):
        kind = request.path_params["kind"]
        if kind not in rooms.kinds:
            raise HTTPException(404, "Không có mô hình này.")
        rooms.start(kind)
        return Response(status_code=204)

    async def room(request):
        """The room of a photo in metres. The model looks at a photo once; for another lens only the walls are done again.
        `glass=1`: with panes where the photo shows glass, and not what is behind them."""
        scene = scene_of(request)
        kind = choice(request, "model", rooms.kinds, "nho")
        focal = lens.equivalent(number(request, "mm", 0, 8, 400), *scene.photo.size) if "mm" in request.query_params else scene.focal[0]
        if kind not in scene.metric:
            scene.metric[kind] = await run_in_threadpool(rooms.model(kind).look, scene.photo)
        raw, seconds = scene.metric[kind]
        if request.query_params.get("glass") == "1":
            if (kind, "glass") not in scene.metric:
                scene.metric[kind, "glass"] = await run_in_threadpool(lambda: glass.put_back(raw, glass.finder().look(scene.photo, raw.shape)))
            raw = scene.metric[kind, "glass"]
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
        # Only this computer's own names: stops other websites from reaching the app through a fake domain.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))],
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
