"""Before and after for each change to how a room is made from one photo, on the same photos and the same lengths.

    python -m phong_3d.steps DATA OUT lens.json --photos t6        the 184 photos on which the models were compared before
    python -m phong_3d.steps DATA OUT lens.json --photos tune      the other photos of those four sources: choices are made on these
    python -m phong_3d.steps DATA OUT lens.json --photos tablet-test

Error: |found / true - 1| for all lengths of a photo but the known ones. Every photo has the same weight; the middle and the 90th percentile
are over the lengths of all photos together, as in bench.py. A difference is paired: both ways on the same drawn scenes."""
import argparse
import concurrent.futures
import json
import pathlib

import numpy as np

from . import bench, data, geometry, lens, measure, straight

DRAWS = 100  # choices of the known lengths for each photo
KNOWN = {"1": (1, *measure.REFERENCE), "3": (3, *measure.REFERENCE), "3 long": (3, *measure.ASKED["3 long"][1:]), "5": (5, *measure.REFERENCE)}
LENSES = ("true", "exif", "phone", "app")


def lengths_known(found, true, count, low, high, draws=DRAWS, seed=3):
    """Errors when the size comes from `count` known lengths, the middle one of the sizes they give. Row by row for other known lengths."""
    fit = np.flatnonzero((true >= low) & (true < high))
    if len(fit) < 10:
        return None
    rng, ratio = np.random.default_rng(seed), np.maximum(found, 1e-6) / true
    chosen = np.stack([rng.choice(fit, count, replace=False) for _ in range(draws)])
    off = np.abs(ratio[None] / np.median(ratio[chosen], axis=1)[:, None] - 1)
    np.put_along_axis(off, chosen, np.nan, axis=1)
    return off


def lengths_known_bent(ratios, true, count, low, high, draws=DRAWS, seed=3):
    """The same with the known lengths also telling how much the room is bent. `ratios`: found by true, a row for each of straight.BENDS."""
    fit = np.flatnonzero((true >= low) & (true < high))
    if len(fit) < 10:
        return None
    rng, rows = np.random.default_rng(seed), []
    for _ in range(draws):
        known = rng.choice(fit, count, replace=False)
        ratio = ratios[straight.best_bend(ratios[:, known])]
        rows.append(np.abs(ratio / np.median(ratio[known]) - 1))
        rows[-1][known] = np.nan
    return np.array(rows)


def lens_of(room, kind):
    """The focal length somebody would use, who has the photo but not the calibration."""
    width, height = room.photo.size
    return {
        "true": room.focal[1],
        "exif": lens.as_written(room.focal[1], width, height),
        "phone": lens.equivalent(lens.USUAL, width, height),
        "app": geometry.LENS,
    }[kind]


def one_photo(job):
    folder, source, scene, out, model = job
    room = data.read_room(folder, source, scene)
    pairs = measure.pick_lengths(room)
    if pairs is None:
        return None
    z = data.fit(np.load(data.answer(out, model, folder, source))["z"], room.z.shape)
    result = {}
    for kind in LENSES:
        focal = lens_of(room, kind)
        where = (room.focal, room.centre) if kind == "true" else ((focal, focal), (0.5, 0.5))
        found = measure.lengths(geometry.points(z * focal / room.focal[1], *where), pairs)  # Metric3D's metres go with the focal length it is told
        for name, how in KNOWN.items():
            off = lengths_known(found, pairs[2], *how)
            if off is not None:
                result[f"{kind} lens, {name} known"] = bench.spread(off)
        result[f"{kind} lens, size as the model says"] = bench.spread(measure.errors(found, pairs, "none"))
        result[f"{kind} lens, true size"] = bench.spread(measure.errors(found, pairs, "best"))
    # Ways to mend the shape, all with the lens from EXIF.
    focal = lens_of(room, "exif")
    z = z * focal / room.focal[1]
    square = straight.straighten(z, (focal, focal))
    for way, shape in (("", z), ("right angles, ", square)):
        ratios = straight.lengths_bent(shape, (focal, focal), (0.5, 0.5), *pairs[:2]) / pairs[2]
        for name in ("3", "5"):
            bent = lengths_known_bent(ratios, pairs[2], *KNOWN[name])
            if bent is not None:
                result[f"{way}bend, {name} known"] = bench.spread(bent)
                if way:
                    result[f"right angles, {name} known"] = bench.spread(lengths_known(ratios[len(ratios) // 2] * pairs[2], pairs[2], *KNOWN[name]))
    result["right angles, true size"] = bench.spread(measure.errors(measure.lengths(geometry.points(square, (focal, focal)), pairs), pairs, "best"))
    return scene, result


def photos(root, which):
    if which.startswith("tablet"):
        return [job for job in data.find_tablet_rooms(root) if job[1] == which]
    return [job for i, job in enumerate(data.find_rooms(root, 150)) if (i % 3 == 0) == (which == "t6")]


def choose(root, out, model, which):
    return [(*job, out, model) for job in photos(root, which) if data.answer(out, model, job[0], job[1]).exists()]


def compare(rows, before, after, repeats=1000):
    """How much lower the middle error is, in points, with its 95 % range over scenes."""
    both = [(scene, r[before], r[after]) for scene, r in rows if before in r and after in r]
    one, other, scenes = np.array([b for _, b, _ in both]), np.array([a for *_, a in both]), [scene for scene, *_ in both]
    again = [np.median(other[picked]) - np.median(one[picked]) for picked in bench.draws(scenes, repeats)]
    return {"photos": len(both), "scenes": len(set(scenes)), "before": round(float(np.median(one)), 4), "after": round(float(np.median(other)), 4),
            "difference": bench.with_range(np.median(other) - np.median(one), again)}


def table(rows):
    names = sorted({name for _, r in rows for name in r})
    some = {name: [(scene, r[name]) for scene, r in rows if name in r] for name in names}
    return {name: {"photos": len(some[name])} | bench.summary([r for _, r in some[name]], [scene for scene, _ in some[name]]) for name in names}


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("data", type=pathlib.Path)
    ask.add_argument("out", type=pathlib.Path)
    ask.add_argument("target", type=pathlib.Path)
    ask.add_argument("--photos", choices=("t6", "tune", "tablet-test", "tablet-tune"), default="t6")
    ask.add_argument("--model", default="metric3d")
    ask.add_argument("--against", help="another model, to compare with on the same photos")
    given = ask.parse_args()
    with concurrent.futures.ProcessPoolExecutor() as pool:
        measured = lambda model: [row for row in pool.map(one_photo, choose(given.data, given.out, model, given.photos), chunksize=4) if row]
        rows, others = measured(given.model), measured(given.against) if given.against else []
    results = json.loads(given.target.read_text()) if given.target.exists() else {}
    changes = {"three known lengths and EXIF, against one and the true lens": ("true lens, 1 known", "exif lens, 3 known"),
               "EXIF against the usual phone lens": ("phone lens, 3 known", "exif lens, 3 known"),
               "EXIF against the app's fixed lens": ("app lens, 3 known", "exif lens, 3 known"),
               "right angles": ("exif lens, 3 known", "right angles, 3 known"),
               "bend from the three known lengths": ("exif lens, 3 known", "bend, 3 known"),
               "bend from five known lengths": ("exif lens, 5 known", "bend, 5 known"),
               "both": ("exif lens, 3 known", "right angles, bend, 3 known")}
    results[f"{given.model}, {given.photos}"] = {"errors": table(rows), "changes": {name: compare(rows, *pair) for name, pair in changes.items()}}
    if others:
        if [scene for scene, _ in rows] != [scene for scene, _ in others]:
            raise SystemExit("The two models have not seen the same photos.")
        both = [(scene, {"after": now, "before": then}) for (scene, now), (_, then) in zip(rows, others)]
        results[f"{given.model}, {given.photos}"]["changes"] |= {
            f"{given.model} against {given.against}, {name}": compare([(scene, {way: r[way][name] for way in r if name in r[way]}) for scene, r in both], "before", "after")
            for name in ("exif lens, size as the model says", "exif lens, 3 known", "exif lens, true size", "right angles, bend, 3 known")
        }
    given.target.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results[f"{given.model}, {given.photos}"], indent=1))


if __name__ == "__main__":
    main()
