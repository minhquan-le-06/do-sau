"""Scores what the kernel others.py brought back: `python -m phong_3d.score_others DATA OUT ZIPS results-others.json`.

DATA has the photos (photos.zip of the photos kernel), ZIPS the files of the others kernel, OUT gets the unpacked answers and may already hold
those of `predict metric3d` and `predict large-base`, which are then scored the same way on the same photos.

lens      |focal taken / true focal - 1| of each way to know the lens
one photo lengths in one photo, as in steps.py, on the 184 photos (t6) and the 130 iPad photos (tablet-test)
              ("size as the model says" only for models that promise metres; "-alone": the model was not told the lens)
without EXIF  the same depth with the focal length taken from a lens model in the place of EXIF
rooms     16 iPad rooms (walk-test): a length known in another photo of the room, for models that saw all photos at once and for join.py
ETH3D rooms  the same on groups of ETH3D photos, from `others NAME DATA NAME.zip --sets none --together ETH3D` with its files in ETH_ZIPS. The
          new models have learnt from ARKitScenes, where the iPad rooms come from, but not from ETH3D
paired    differences on the same photos, with their 95 % range over scenes, against Metric3D Large: below 0 is better. For rooms, the models that
          saw all photos at once are also judged on only those photos that join.py could join"""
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
ABOUT = {"moge3": "run without its refinement steps (refine_steps=0, its default is 3), see others.py"}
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


def paired(one, other, name, other_name=None):
    """`one` against `other` on the photos both have, rows of (scene, photo, {way: errors}): [difference, low, high] of the middle and the 90th percentile."""
    theirs = {label: r for _, label, r in other}
    both = [(scene, r[name], theirs[label][other_name or name]) for scene, label, r in one if label in theirs and name in r and (other_name or name) in theirs[label]]
    a, b, scenes = np.array([a for _, a, _ in both]), np.array([b for *_, b in both]), [scene for scene, *_ in both]
    now = np.percentile(a, [50, 90]) - np.percentile(b, [50, 90])
    again = np.array([np.percentile(a[picked], [50, 90]) - np.percentile(b[picked], [50, 90]) for picked in bench.draws(scenes, 1000)])
    return {"photos": len(both), "median": bench.with_range(now[0], again[:, 0]), "p90": bench.with_range(now[1], again[:, 1])}


def photo_rows(found):
    """The errors of rooms photo by photo, in the order in which rooms.judge met them. `found`: one entry for each room, None for none."""
    return [(r["scene"], f"{i}/{k}", {name: values[k] for name, values in r["errors"].items() if k < len(values)}) for i, r in enumerate(found) if r for k in range(max(map(len, r["errors"].values()), default=0))]


def one_room(job):
    """A room whose photos a model saw at once: the errors as rooms.judge counts them, so that they compare with join.py."""
    root, photos, out, model, groups = job  # `groups`: which photos to judge together, None for all of the room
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
    groups = [list(joined)] if groups is None else groups
    result = {"scene": photos[0][2], "photos": len(seen), "groups": [len(group) for group in groups], "turn": [], "errors": {}}
    for group in groups:
        rooms.judge({i: joined[i] for i in group}, seen, views, places, result)
    result["errors"] = {name: values for name, values in result["errors"].items() if name.startswith("joined")}
    return result


def kept_in(path, make):
    """What `make` gives, kept so that a run that was cut short goes on where it was. Delete OUT/rows after new answers."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))
    return value


def room_table(found):
    some = [r for r in found if r]
    rows = [(scene, r) for scene, _, r in photo_rows(found)]
    turns = [t for r in some for t in r["turn"]]
    return {"rooms": len(some), "photos": sum(r["photos"] for r in some), "photos joined": sum(sum(r["groups"]) for r in some),
            "camera turned wrong by, degrees": {"median": round(float(np.median(turns)), 2), "over 10": round(float(np.mean(np.array(turns) > 10)), 3)} if turns else None,
            "errors": steps.table(rows)}


def score_rooms(pool, root, out, which, together_out, models):
    """join.py with the depth of single photos, and the models that saw all photos at once, on the same rooms. Gives the tables and the
    differences against join.py with Metric3D Large."""
    groups, tables, differences, judged = rooms.groups(root, which), {}, {}, {}
    for model in (m for m in ("metric3d", "large-base", "da3-metric") if (out / m).is_dir()):
        jobs = [(root, room, out, model) for room in groups]
        found = judged[model] = kept_in(out / "rows" / f"rooms-{which}-{model}.pickle", lambda: list(pool.map(rooms.one_room, jobs)))
        if any(found):
            tables[f"{model} + join.py"] = rooms.report([r for r in found if r])
    base = judged.get("large-base", [])
    for model in (m for m in models if (together_out / f"{m}-together" / ("ETH3D" if which == "ETH3D" else which)).is_dir()):
        for same, suffix in ((False, "all photos at once"), (True, "all photos at once, the photos join.py joined")):
            if same and not base:
                continue
            jobs = [(root, room, together_out, f"{model}-together", (base[i]["which"] if base[i] else []) if same else None) for i, room in enumerate(groups)]
            found = kept_in(out / "rows" / f"rooms-{which}-{model}-{'same' if same else 'all'}.pickle", lambda: list(pool.map(one_room, jobs)))
            if not any(found):
                continue
            tables[f"{model}, {suffix}"] = room_table(found)
            if same:
                differences[f"{model} against large-base + join.py"] = paired(photo_rows(found), photo_rows(base), "joined, 3 known in another photo")
    return tables, differences


def main():
    root, out, zips, target = map(pathlib.Path, sys.argv[1:5])
    models = []
    for path in sorted(zips.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            unpack.others(archive, path.stem, out)
        models.append(path.stem)
    lenses = {name: json.loads((out / name / "lenses.json").read_text()) for name in LENS_MODELS if (out / name / "lenses.json").exists()}
    photos = {which: steps.photos(root, which) for which in SETS}
    result = {"about": ABOUT, "not run": [name for name in ASKED if name not in models], "lens": {which: lens_errors(photos[which], lenses) for which in SETS}, "one photo": {}, "rooms": {},
              "paired": {"one photo": {}, "no EXIF, depth of large-base": {}, "rooms": {}}}
    depths = [m for m in ("metric3d", "large-base", *models, *(f"{m}-alone" for m in models)) if (out / m).is_dir()]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        for which in SETS:
            all_rows = {}
            for model in depths:
                jobs = [(*job, out, model, lenses) for job in photos[which] if data.answer(out, model, job[0], job[1]).exists()]
                if not jobs:
                    continue
                rows = all_rows[model] = kept_in(out / "rows" / f"{which}-{model}-{len(jobs)}-{len(lenses)}.pickle", lambda: [row for row in pool.map(one_photo, jobs, chunksize=4) if row])
                names = sorted({name for *_, r in rows for name in r if model.startswith(METRES) or not name.endswith("size as the model says")})
                result["one photo"].setdefault(which, {})[model] = {"photos": len(rows), "of": len(photos[which]), "errors": table(rows, names)}
                print(which, model, len(rows), flush=True)
            if "large-base" in all_rows:
                base, best = all_rows["large-base"], "right angles, bend, 3 known"
                result["paired"]["one photo"][which] = {m: paired(rows, base, best) for m, rows in all_rows.items() if m != "large-base"}
                ways = sorted({n for *_, r in base for n in r if n.endswith(" lens, 3 known")})
                result["paired"]["no EXIF, depth of large-base"][which] = {
                    n.removesuffix(" lens, 3 known"): {f"against {other}": paired(base, base, n, f"{other} lens, 3 known") for other in ("phone", "app", "exif")} for n in ways
                }
        result["rooms"], result["paired"]["rooms"] = score_rooms(pool, root, out, "walk-test", out, models)
        if len(sys.argv) > 5:
            eth = []
            for path in sorted(pathlib.Path(sys.argv[5]).glob("*.zip")):
                with zipfile.ZipFile(path) as archive:
                    unpack.others(archive, path.stem, out / "eth3d")  # apart, or its lenses would take the place of those above
                eth.append(path.stem)
            result["ETH3D rooms"], result["paired"]["ETH3D rooms"] = score_rooms(pool, root, out, "ETH3D", out / "eth3d", eth)
    target.write_text(json.dumps(result, indent=1) + "\n")
    print("written", target)


if __name__ == "__main__":
    main()
