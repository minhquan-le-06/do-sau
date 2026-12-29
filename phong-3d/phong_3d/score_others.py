"""Scores what the kernel others.py brought back: `python -m phong_3d.score_others DATA OUT ZIPS results-others.json`.

DATA has the photos (photos.zip of the photos kernel), ZIPS the files of the others kernel, OUT gets the unpacked answers and may already hold
those of `predict metric3d` and `predict large-base`, which are then scored the same way on the same photos.

lens      |focal taken / true focal - 1| of each way to know the lens
one photo lengths in one photo, as in steps.py, on the 184 photos (t6) and the 130 iPad photos (tablet-test)
              ("size as the model says" only for models that promise metres; "-alone": the model was not told the lens)
without EXIF  the same depth with the focal length taken from a lens model in the place of EXIF
rooms     16 iPad rooms (walk-test): a length known in another photo of the room, for models that saw all photos at once and for join.py"""
import concurrent.futures
import json
import pathlib
import pickle
import sys
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from . import bench, data, geometry, measure, rooms, steps, unpack

SETS = ("t6", "tablet-test")
ASKED = ("da3-large", "da3-metric", "da3-small", "moge3", "map-anything", "pi3", "anycalib", "geocalib")
CANONICAL = ("metric3d", "large-base", "da3-metric", "da3-metric-756", "da3-metric-1008")  # their metres are for a camera whose focal length they were told, so another lens changes the size
METRES = ("metric3d", "large-base", "da3-metric", "moge", "map-anything")  # the others promise depth only up to a size
LENS_MODELS = ("anycalib", "geocalib", "moge3", "moge2", "map-anything", "da3-large", "pi3")
WAYS = ("exif lens, size as the model says", "exif lens, 3 known", "right angles, bend, 3 known")


def size_of(z, model, focal, true):
    return z * focal / true if model in CANONICAL else z


def one_photo(job):
    """For one photo and one depth model: errors with EXIF, and with every other way to know the lens."""
    folder, source, scene, out, model, lens_answers = job
    room = data.read_room(folder, source, scene)
    pairs = measure.pick_lengths(room)
    if pairs is None:
        return None
    said = data.fit(np.load(data.answer(out, model, folder, source))["z"], room.z.shape)
    label = f"{source}/{data.answer('', '', folder, source).stem}"
    focals = {kind: steps.lens_of(room, kind) for kind in ("exif", "phone", "app")} | {name: found[label] for name, found in lens_answers.items() if label in found}
    result = {}
    for kind, focal in focals.items():
        z = size_of(said, model, focal, room.focal[1])
        found = measure.lengths(geometry.points(z, (focal, focal)), pairs)
        result[f"{kind} lens, 3 known"] = bench.spread(steps.lengths_known(found, pairs[2], *steps.KNOWN["3"]))
        result[f"{kind} lens, size as the model says"] = bench.spread(measure.errors(found, pairs, "none"))
        if kind == "exif":
            square = steps.straight.straighten(z, (focal, focal))
            ratios = steps.straight.lengths_bent(square, (focal, focal), (0.5, 0.5), *pairs[:2]) / pairs[2]
            result["right angles, bend, 3 known"] = bench.spread(steps.lengths_known_bent(ratios, pairs[2], *steps.KNOWN["3"]))
    return scene, label, result


def table(rows, names):
    some = {name: [(scene, r[name]) for scene, _, r in rows if name in r] for name in names}
    return {name: {"photos": len(values)} | bench.summary([r for _, r in values], [scene for scene, _ in values]) for name, values in some.items() if values}


def lens_errors(jobs, lens_answers):
    off = {}
    for folder, source, scene in jobs:
        room = data.read_room(folder, source, scene)
        label = f"{source}/{data.answer('', '', folder, source).stem}"
        focals = {kind: steps.lens_of(room, kind) for kind in ("exif", "phone", "app")} | {name: found[label] for name, found in lens_answers.items() if label in found}
        for name, focal in focals.items():
            off.setdefault(name, []).append(abs(focal / room.focal[1] - 1))
    return {name: {"photos": len(v), "median": round(float(np.median(v)), 4), "p90": round(float(np.percentile(v, 90)), 4)} for name, v in off.items()}


def one_room(job):
    """A room whose photos a model saw at once: the errors as rooms.judge counts them, so that they compare with join.py."""
    root, photos, out, model = job
    seen, views, places, joined = [], [], [], {}
    for folder, source, scene in photos:
        path = data.answer(out, model, folder, source)
        if not path.exists():
            continue
        said, room = np.load(path), data.read_room(folder, source, scene)
        focal = steps.lens_of(room, "exif")
        z = data.fit(said["z"], room.z.shape)
        joined[len(seen)] = (said["turn"], said["shift"], z)
        seen.append(room)
        # "alone" is this model's own depth too, so both sides of rooms.judge are the same shapes; only the "joined" side is kept.
        views.append(rooms.join.View(None, z, (focal, focal)))
        places.append(rooms.true_place(root, folder, source, scene))
    if len(seen) < 2:
        return None
    result = {"scene": photos[0][2], "photos": len(seen), "groups": [len(seen)], "turn": [], "errors": {}}
    rooms.judge(joined, seen, views, places, result)
    result["errors"] = {name: values for name, values in result["errors"].items() if name.startswith("joined")}
    return result


def room_table(found):
    rows = [(r["scene"], {name: values[k] for name, values in r["errors"].items() if k < len(values)}) for r in found for k in range(max(map(len, r["errors"].values())))]
    turns = [t for r in found for t in r["turn"]]
    return {"rooms": len(found), "photos": sum(r["photos"] for r in found), "photos joined": sum(sum(r["groups"]) for r in found),
            "camera turned wrong by, degrees": {"median": round(float(np.median(turns)), 2), "over 10": round(float(np.mean(np.array(turns) > 10)), 3)} if turns else None,
            "errors": steps.table(rows)}


def main():
    root, out, zips, target = map(pathlib.Path, sys.argv[1:5])
    models = []
    for path in sorted(zips.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            unpack.others(archive, path.stem, out)
        models.append(path.stem)
    lenses = {name: json.loads((out / name / "lenses.json").read_text()) for name in LENS_MODELS if (out / name / "lenses.json").exists()}
    photos = {which: steps.photos(root, which) for which in SETS}
    result = {"not run": [name for name in ASKED if name not in models], "lens": {which: lens_errors(photos[which], lenses) for which in SETS}, "one photo": {}, "rooms": {}}
    depths = [m for m in ("metric3d", "large-base", *models, *(f"{m}-alone" for m in models)) if (out / m).is_dir()]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        for which in SETS:
            for model in depths:
                jobs = [(*job, out, model, lenses) for job in photos[which] if data.answer(out, model, job[0], job[1]).exists()]
                if not jobs:
                    continue
                # Kept, so that a run that was cut short goes on where it was. Delete OUT/rows after new answers.
                kept = out / "rows" / f"{which}-{model}-{len(jobs)}-{len(lenses)}.pickle"
                if kept.exists():
                    rows = pickle.loads(kept.read_bytes())
                else:
                    rows = [row for row in pool.map(one_photo, jobs, chunksize=4) if row]
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    kept.write_bytes(pickle.dumps(rows))
                names = sorted({name for *_, r in rows for name in r if model.startswith(METRES) or not name.endswith("size as the model says")})
                result["one photo"].setdefault(which, {})[model] = {"photos": len(rows), "of": len(photos[which]), "errors": table(rows, names)}
                print(which, model, len(rows), flush=True)
        walks = rooms.groups(root, "walk-test")
        for model in (m for m in ("metric3d", "large-base", "da3-metric") if (out / m).is_dir()):
            found = [r for r in pool.map(rooms.one_room, [(root, jobs, out, model) for jobs in walks]) if r]
            if found:
                result["rooms"][f"{model} + join.py"] = rooms.report(found)
        for model in (m for m in models if (out / f"{m}-together").is_dir()):
            found = [r for r in pool.map(one_room, [(root, jobs, out, f"{model}-together") for jobs in walks]) if r]
            if found:
                result["rooms"][f"{model}, all photos at once"] = room_table(found)
    target.write_text(json.dumps(result, indent=1) + "\n")
    print("written", target)


if __name__ == "__main__":
    main()
