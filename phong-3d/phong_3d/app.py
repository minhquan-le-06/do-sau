"""How far off are lengths in the finished app? The photos go through the app's own server, and its page's code works the lengths out.

    python -m phong_3d.app DATA app.json --model nho --photos t6 tablet-test

Each photo is handed over as a file with the lens written into it, rounded to whole mm like a phone does. "guessed" is the same photo without that.
The model files are fetched by the app itself. The same lengths and the same known ones as in steps.py.

    python -m phong_3d.app DATA app.json --model lon --kept OUT large-base

takes the depth that predict.py or the kernel kept instead of running the model again, which for the large one takes hours. All else is as before."""
import argparse
import io
import json
import pathlib
import subprocess

import numpy as np
from PIL import ExifTags, Image
from starlette.testclient import TestClient

from do_sau import lens, server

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
    """In place of a model for rooms: depth that was worked out before, for a lens of 1 photo height as MetricModel says it."""

    def look(self, photo):
        return self.depth, 0.0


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


def opened(model, kept=None):
    """The app's own server with this model ready, or with `kept` in its place."""
    rooms = server.Rooms()
    if kept:
        rooms.loaders[model] = server.Loader(lambda progress: kept)
    client = TestClient(server.create_app(Flat(), rooms=rooms), base_url="http://127.0.0.1")
    client.post(f"/api/room/{model}")
    while (status := client.get("/api/room").json()[model])["state"] == "loading":
        pass
    assert status["state"] == "ready", status["error"]
    return client


def errors(jobs, model, folder=None, name=None):
    """For each photo: what steps.photos() says of it, the seconds the model took, and how far off its lengths are, by (way the lens was told, known lengths).
    With a folder and a name, the depth that was kept there takes the place of the model."""
    kept = Kept() if folder else None
    client, code = opened(model, kept), page()
    for job in jobs:
        room = data.read_room(*job)
        pairs = measure.pick_lengths(room)
        if pairs is None:
            continue
        if kept:
            kept.depth = np.load(data.answer(folder, name, *job[:2]))["z"].astype(np.float32) / room.focal[1]
        height, width = room.z.shape
        ends = [[[(x + 0.5) / width, (y + 0.5) / height] for y, x in both] for both in zip(*(p.tolist() for p in pairs[:2]))]
        fit, rng = np.flatnonzero((pairs[2] >= measure.REFERENCE[0]) & (pairs[2] < measure.REFERENCE[1])), np.random.default_rng(3)
        known = [(count, rng.choice(fit, count, replace=False).tolist()) for count in COUNTS for _ in range(steps.DRAWS if count else 1) if len(fit) >= 10]
        photo = client.post("/api/photos?detail=nhanh", content=as_file(room)).json()
        assert photo["lens"]["read"], job
        rows, seconds = {}, []
        for way, told in (("read", {}), ("guessed", {"mm": lens.USUAL})):
            answer = client.post(f"/api/photos/{photo['id']}/room", params={"model": model, **told}).json()
            seconds.append(answer["seconds"])
            off = np.abs(ask(code, {"room": answer, "ends": ends, "true": pairs[2].tolist(), "known": [some for _, some in known]}) / pairs[2] - 1)
            for row, (_, some) in zip(off, known):
                row[some] = np.nan
            for count in COUNTS:
                rows[way, count] = bench.spread(off[[c == count for c, _ in known]])
        yield job, seconds, rows
    code.stdin.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("result", type=pathlib.Path)
    parser.add_argument("--model", default="nho", choices=("nho", "lon"))
    parser.add_argument("--photos", nargs="+", default=["t6", "tablet-test"])
    parser.add_argument("--every", type=int, default=1, help="only every so many photos, for a try")
    parser.add_argument("--kept", nargs=2, metavar=("OUT", "NAME"))
    options = parser.parse_args()
    results = json.loads(options.result.read_text()) if options.result.exists() else {}
    for which in options.photos:
        found = list(errors(steps.photos(options.data, which)[:: options.every], options.model, *(options.kept or ())))
        results[f"{options.model}, {which}"] = {
            "photos": len(found),
            **({} if options.kept else {"seconds": round(float(np.median([seconds for _, seconds, _ in found])), 1)}),
            **{way: {str(count): [round(100 * float(x), 2) for x in bench.middle([rows[way, count] for *_, rows in found])] for count in COUNTS} for way in ("read", "guessed")},
        }
        print(options.model, which, results[f"{options.model}, {which}"], flush=True)
        options.result.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
