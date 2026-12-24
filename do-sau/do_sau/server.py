"""The local web server. It listens on this computer only and keeps photos in memory, never on disk."""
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

from . import imaging, model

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


class Loader:
    """Fetches and loads the model in the background, so the page opens at once and can show progress."""

    def __init__(self, build=lambda progress: model.DepthModel(model.fetch(progress=progress))):
        self.build = build
        self.lock = threading.Lock()
        self.model = None
        self.state = "idle"
        self.progress = 0.0
        self.error = ""

    def start(self):
        with self.lock:
            if self.state in ("loading", "ready"):
                return
            self.state, self.progress, self.error = "loading", 0.0, ""
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        def progress(share):
            self.progress = share

        try:
            self.model = self.build(progress)
            self.state = "ready"
        except model.ModelError as error:
            self.error, self.state = str(error), "error"
        except Exception as error:
            self.error, self.state = f"Không mở được mô hình: {error}", "error"


class Scene:
    """One photo and its depth."""

    def __init__(self, photo, profile, network, detail):
        self.photo, self.profile = photo, profile
        raw, self.seconds = network.predict(photo, detail)
        self.measured = imaging.normalise(raw)
        self.shown = imaging.spread(self.measured)
        self.beyond = imaging.beyond(raw)
        self.preview = imaging.shrink(photo, PREVIEW)

    @functools.cached_property
    def share(self):
        """See edges() in model.py. Only the toys and the refocused picture need it."""
        return model.edges(self.preview, imaging.fit_to_photo(self.shown, self.preview, PREVIEW))


def create_app(loader=None, hosts=("127.0.0.1", "localhost")):
    loader = loader or Loader()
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

    def add(photo, profile, detail):
        scene = Scene(photo, profile, network(), detail)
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
        return JSONResponse(await run_in_threadpool(add, photo, profile, detail))

    async def again(request):
        """The same photo at another level of detail."""
        old = scene_of(request)
        detail = choice(request, "detail", model.DETAILS, "vua")
        return JSONResponse(await run_in_threadpool(add, old.photo, old.profile, detail))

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
            Route("/api/photos", open_photo, methods=["POST"]),
            Route("/api/photos/{key}/again", again, methods=["POST"]),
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
