"""How far off are lengths in the finished app? The photos go through the app's own server, and its page's code works the lengths out.

    python -m phong_3d.app DATA app.json --model nho --photos t6 tablet-test

Each photo is handed over as a file with the lens written into it, rounded to whole mm like a phone does. "guessed" is the same photo without that.
The model files are fetched by the app itself. The same lengths and the same known ones as in steps.py.

    python -m phong_3d.app DATA app.json --model lon --kept OUT da3-onnx large-base

takes the depth that predict.py or the kernel kept for each file of that kind instead of running the networks again, which takes hours. All else is as
before, the small network that finds glass too."""
import argparse
import io
import json
import pathlib
import subprocess

import numpy as np
from PIL import ExifTags, Image
from starlette.testclient import TestClient

from do_sau import glass, lens, metric, server

from . import bench, data, measure, steps

COUNTS = 0, 1, 2, 3, 5  # known lengths


class Flat:
    """In place of the model behind the other tabs, which has no part in this."""

    name, model, state, progress, error = "none", None, "ready", 1.0, ""

    def __init__(self):
        self.model = self

    def predict(self, photo, detail):
        return np.random.default_rng(0).random((64, 64), np.float32), 0.0


class Kept:
    """In place of a network for rooms: depth that was worked out before, for a lens of 1 photo height as the networks say it."""

    def look(self, photo):
        return self.depth


def as_file(room):
    """The photo as a phone would save it."""
    exif, width, height = Image.Exif(), *room.photo.size
    exif[ExifTags.IFD.Exif] = {ExifTags.Base.FocalLengthIn35mmFilm: round(room.focal[1] / lens.equivalent(1, width, height))}
    file = io.BytesIO()
    Image.fromarray(np.asarray(room.photo)).save(file, "PNG", exif=exif)
    return file.getvalue()


def page():
    """The page's own code, see app.mjs. Give it one job at a time with `ask`."""
    return subprocess.Popen(["node", str(pathlib.Path(__file__).with_name("app.mjs"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def ask(code, job):
    code.stdin.write(json.dumps(job) + "\n")
    code.stdin.flush()
    return np.array(json.loads(code.stdout.readline()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("result", type=pathlib.Path)
    parser.add_argument("--model", default="nho", choices=tuple(metric.KINDS))
    parser.add_argument("--photos", nargs="+", default=["t6", "tablet-test"])
    parser.add_argument("--every", type=int, default=1, help="only every so many photos, for a try")
    parser.add_argument("--kept", nargs="+", metavar=("OUT", "NAME"))
    parser.add_argument("--through-glass", action="store_true", help="leave the depth in panes of glass as it is, to compare")
    options = parser.parse_args()
    finder = None if options.through_glass else glass.Finder()
    build = lambda kind, paths: metric.RoomModel([file.opens(path) for file, path in zip(kind.files, paths)], finder)
    rooms, kept, names = server.Rooms(build=build), [], []
    if options.kept:
        folder, *names = options.kept
        kept = [Kept() for _ in names]
        assert len(kept) == len(metric.KINDS[options.model].files), "one name for each file"
        rooms.loaders[options.model] = server.Loader(lambda progress: metric.RoomModel(kept, finder))
    client = TestClient(server.create_app(Flat(), rooms=rooms), base_url="http://127.0.0.1")
    client.post(f"/api/room/{options.model}")
    while (status := client.get("/api/room").json()[options.model])["state"] == "loading":
        pass
    assert status["state"] == "ready", status["error"]
    code = page()
    results = json.loads(options.result.read_text()) if options.result.exists() else {}
    for which in options.photos:
        rows, seconds = {}, []
        for job in steps.photos(options.data, which)[:: options.every]:
            room = data.read_room(*job)
            pairs = measure.pick_lengths(room)
            if pairs is None:
                continue
            for one, name in zip(kept, names):
                one.depth = np.load(data.answer(folder, name, *job[:2]))["z"].astype(np.float32) / room.focal[1]
            height, width = room.z.shape
            ends = [[[(x + 0.5) / width, (y + 0.5) / height] for y, x in both] for both in zip(*(p.tolist() for p in pairs[:2]))]
            fit, rng = np.flatnonzero((pairs[2] >= measure.REFERENCE[0]) & (pairs[2] < measure.REFERENCE[1])), np.random.default_rng(3)
            known = [(count, rng.choice(fit, count, replace=False).tolist()) for count in COUNTS for _ in range(steps.DRAWS if count else 1) if len(fit) >= 10]
            photo = client.post("/api/photos?detail=nhanh", content=as_file(room)).json()
            assert photo["lens"]["read"], job
            for way, told in (("read", {}), ("guessed", {"mm": lens.USUAL})):
                answer = client.post(f"/api/photos/{photo['id']}/room", params={"model": options.model, **told}).json()
                seconds.append(answer["seconds"])
                off = np.abs(ask(code, {"room": answer, "ends": ends, "true": pairs[2].tolist(), "known": [some for _, some in known]}) / pairs[2] - 1)
                for row, (_, some) in zip(off, known):
                    row[some] = np.nan
                for count in COUNTS:
                    rows.setdefault((way, count), []).append(bench.spread(off[[c == count for c, _ in known]]))
        results[f"{options.model}, {which}"] = {
            "photos": len(seconds) // 2,
            **({} if options.kept else {"seconds": round(float(np.median(seconds)), 1)}),
            **{way: {str(count): [round(100 * float(x), 2) for x in bench.middle(rows[way, count])] for count in COUNTS} for way in ("read", "guessed")},
        }
        print(options.model, which, results[f"{options.model}, {which}"], flush=True)
        options.result.write_text(json.dumps(results, indent=1) + "\n")
    code.stdin.close()


if __name__ == "__main__":
    main()
