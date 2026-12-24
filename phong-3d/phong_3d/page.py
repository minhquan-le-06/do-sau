"""Makes the results page: `python -m phong_3d.page DATA OUT results.json page.html SOURCE/NAME=title ...`. The rooms named are the ones to look at in 3D."""
import base64
import io
import json
import pathlib
import sys

import numpy as np
from PIL import Image

from . import data, geometry, measure

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "do-sau"))
WIDE = 144
TEMPLATE = pathlib.Path(__file__).resolve().parents[1] / "page" / "template.html"


def pack(z, rows, columns):
    """A coarse grid of distances as 16-bit numbers, and the metres that one step stands for. 0 means not measured."""
    small = np.nan_to_num(z[np.ix_(rows, columns)], nan=0)
    step = float(small.max() / 65535)
    return {"step": step, "z": base64.b64encode((small / step).round().astype("<u2").tobytes()).decode()}


def one_room(room, out, title):
    raw = np.load(out / "app" / room.source / f"{room.name}.npz")["raw"]
    guess, d = measure.app_distance(raw, room.z.shape)
    best = 1 / (d + geometry.true_shift(d, room.z))
    pairs = measure.pick_lengths(room)
    known = measure.references(pairs)[0]  # the one length a person would have measured: drawn, not chosen
    a, b = (np.array(pairs[k][known]) for k in (0, 1))
    lens, plain, true = (geometry.LENS,) * 2, (0.5, 0.5), (room.focal, room.centre)

    def sized(z, focal, centre):
        p = geometry.points(z, focal, centre)
        return z * pairs[2][known] / np.linalg.norm(p[tuple(a)] - p[tuple(b)])

    p = geometry.points(best, *true)
    ratio = np.median(measure.lengths(p, pairs) / pairs[2])
    shapes = {"true": (room.z, *true), "naive": (sized(guess, lens, plain), lens, plain), "shift": (sized(best, lens, plain), lens, plain), "all": (best / ratio, *true)}
    metric = out / "metric3d" / room.source / f"{room.name}.npz"
    if metric.exists():
        shapes["metric"] = (data.fit(np.load(metric)["z"], room.z.shape), *true)
    height, width = room.z.shape
    tall = round(WIDE * height / width)
    rows, columns = (((np.arange(n) + 0.5) * size / n).astype(int) for n, size in ((tall, height), (WIDE, width)))
    # The length shown first is drawn too: the first long one whose ends the coarse grid holds.
    held = [np.isfinite(room.z[rows[pairs[k][:, 0] * tall // height], columns[pairs[k][:, 1] * WIDE // width]]) for k in (0, 1)]
    long = np.flatnonzero((pairs[2] > 1.2) & held[0] & held[1])[0]
    photo = io.BytesIO()
    room.photo.convert("RGB").resize((640, round(640 * height / width))).save(photo, "JPEG", quality=80)
    at = lambda place: [float((place[1] + 0.5) / width), float((place[0] + 0.5) / height)]
    return {
        "title": title, "marks": [at(pairs[0][long]), at(pairs[1][long])], "name": room.name, "source": room.source, "wide": WIDE, "tall": tall, "aspect": width / height,
        "photo": "data:image/jpeg;base64," + base64.b64encode(photo.getvalue()).decode(),
        "known": [at(a), at(b)], "metres": round(float(pairs[2][known]), 3),
        "views": {name: pack(z, rows, columns) | {"focal": list(map(float, focal)), "centre": list(map(float, centre))} for name, (z, focal, centre) in shapes.items()},
    }


def main():
    root, out, results, target = map(pathlib.Path, sys.argv[1:5])
    places = {f"{s}/{f.name}": (f, s, c) for f, s, c in data.find_rooms(root)}
    rooms = [one_room(data.read_room(*places[name]), out, title or name) for name, _, title in (asked.partition("=") for asked in sys.argv[5:])]
    text = TEMPLATE.read_text()
    for name, value in (("RESULTS", json.loads(results.read_text())), ("ROOMS", rooms)):
        text = text.replace(f"/*{name}*/null", json.dumps(value, separators=(",", ":")).replace("</", "<\\/"))
    target.write_text(text)
    print(target, round(len(text) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
