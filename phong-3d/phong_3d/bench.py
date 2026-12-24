"""Puts the measurements of all photos together: `python -m phong_3d.bench DATA OUT results.json`, after phong_3d.predict.

DATA has the photos, DATA/eth3d_poses the camera positions of ETH3D and DATA/glass the made-up rooms with glass; what is missing is left out."""
import collections
import concurrent.futures
import itertools
import json
import math
import pathlib
import sys

import numpy as np

from . import data, geometry, measure, together

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "do-sau"))
KNOWN = [known for n in range(4) for known in itertools.combinations(measure.PARTS, n)]
METRIC = ("da2-metric", "metric3d", "moge2")


def one_photo(job):
    folder, source, scene, out = job
    room, found = data.read_room(folder, source, scene), {}
    for name in ("app", *METRIC):
        path = pathlib.Path(out) / name / source / f"{room.name}.npz"
        if not path.exists():
            continue
        said = np.load(path)
        found[name] = measure.app_room(room, said["raw"]) if name == "app" else measure.metric_room(room, said["z"], float(said["focal"]) if "focal" in said else None)
    return source, scene, room.name, found


def spread(off):
    """An even sample of one photo's errors, so that every photo weighs the same."""
    off = np.sort(off[np.isfinite(off)])
    return off[np.linspace(0, len(off) - 1, 200).astype(int)]


def middle(rows):
    """Median and 90th percentile over all photos."""
    return np.percentile(np.concatenate(rows), [50, 90])


def draws(scenes, count=300, seed=0):
    """Which photos to take in each repetition of the bootstrap. Whole scenes are drawn, and in each source for itself."""
    rng = np.random.default_rng(seed)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, scene in enumerate(scenes):
        groups[scene.split("/")[0]][scene].append(i)
    for _ in range(count):
        yield [i for scenes_ in groups.values() for k in rng.integers(0, len(scenes_), len(scenes_)) for i in list(scenes_.values())[k]]


def with_range(value, repeats):
    low, high = np.percentile(repeats, [2.5, 97.5])
    return [round(float(x), 4) for x in (value, low, high)]


def shares(table, picked):
    """How much of the middle error goes away with each truth, on average over every order in which they can be put in (Shapley values)."""
    value = {known: float(np.median(table[known][picked])) for known in KNOWN}
    parts, n = {}, len(measure.PARTS)
    for part in measure.PARTS:
        rest = [p for p in measure.PARTS if p != part]
        parts[part] = sum(
            math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (value[some] - value[tuple(p for p in measure.PARTS if p in (*some, part))])
            for k in range(n)
            for some in itertools.combinations(rest, k)
        )
    parts["rest"] = value[measure.PARTS]
    return parts


def summary(rows, scenes, repeats=300):
    """Median and 90th percentile error with their ranges."""
    table = np.array(rows)
    again = np.array([np.percentile(table[picked], [50, 90]) for picked in draws(scenes, repeats)])
    now = np.percentile(table, [50, 90])
    return {"median": with_range(now[0], again[:, 0]), "p90": with_range(now[1], again[:, 1])}


def flat(values):
    return [x for value in values for x in value]


def app_part(rows):
    scenes = [scene for _, scene, _, _ in rows]
    found = [r["app"] for *_, r in rows]
    table = {known: np.array([spread(r["errors"][known]) for r in found]) for known in (*KNOWN, "no bend")}
    again = [shares(table, picked) for picked in draws(scenes)]
    now = shares(table, slice(None))
    out = {
        "photos": len(rows),
        "scenes": len(set(scenes)),
        "lengths": {"+".join(known) if isinstance(known, tuple) else known: summary(table[known], scenes) for known in table},
        "shares": {part: with_range(now[part], [a[part] for a in again]) for part in now},
        "walls": {}, "corners": {}, "places": {},
    }
    for name in ("measured", "naive", "focal", "shift", "both"):
        bends = [r["walls"][name] for r in found]
        turned = [r["corners"][name] for r in found]
        out["walls"][name] = with_range(np.median(flat(bends)), [np.median(flat([bends[i] for i in picked])) for picked in draws(scenes)])
        if name != "measured":
            out["corners"][name] = with_range(np.median(flat(turned)), [np.median(flat([turned[i] for i in picked])) for picked in draws(scenes)])
    out["walls"]["count"], out["corners"]["count"] = len(flat(r["walls"]["naive"] for r in found)), len(flat(r["corners"]["naive"] for r in found))
    for place in ("near", "middle", "far", "edge"):
        some = [r["places"][place] for r in found if place in r["places"]]
        out["places"][place] = {"median": round(float(np.median([s[0] for s in some])), 4), "mean": round(float(np.mean([s[1] for s in some])), 4), "share": round(float(np.mean([s[2] for s in some])), 3)}
    out["references"] = {name: round(float(np.nanmedian([r["references"][name] for r in found])), 4) for name in measure.ASKED}
    out["drawn"] = {}
    for close in (0.0, 1.0):
        some = [r["drawn"][close] for r in found if close in r["drawn"]]
        if some:
            other = {known: np.array([spread(r[known]) for r in some]) for known in KNOWN}
            parts = {part: round(x, 4) for part, x in shares(other, slice(None)).items()}
            out["drawn"][f"{close:.0%} close"] = {"photos": len(some), "median": round(float(np.median(other[()])), 4), "shares": parts}
    # Photos in which the app has nothing to guess the shift from, against the others.
    without = np.array([r["no hint"] for r in found])
    out["no hint"] = {"share": round(float(without.mean()), 3)} | {
        name: {"naive": round(float(np.median(table[()][some])), 4), "true shift": round(float(np.median(table["shift",][some])), 4), "shift needed": round(float(np.median([r["shift"][0] for r, s in zip(found, some) if s])), 3)}
        for name, some in (("without", without), ("with", ~without))
        if some.any()
    }
    # By length, with everything known but the scale: which ones go wrong?
    out["spans"] = {}
    for low, high in itertools.pairwise(measure.SPANS):
        off = [r["errors"]["focal", "shift", "scale"][0][(r["true"] >= low) & (r["true"] < high)] for r in found]
        out["spans"][f"{low}-{high}"] = round(float(np.median(np.concatenate(off))), 4)
    return out


def metric_part(rows, name):
    rows = [r for r in rows if r[3].get(name)]
    if not rows:
        return None
    scenes = [scene for _, scene, _, _ in rows]
    found = [r[name] for *_, r in rows]
    out = {"photos": len(rows), "lengths": {}}
    for key in found[0]["errors"]:
        out["lengths"]["+".join(key)] = summary([spread(r["errors"][key]) for r in found], scenes)
    out["walls"] = round(float(np.median(flat(r["walls"]["both"] for r in found))), 4)
    out["corners"] = round(float(np.median(flat(r["corners"]["both"] for r in found))), 2)
    size = np.log([r["ratio"] for r in found])
    out["size"] = {"median factor": round(float(np.exp(np.median(size))), 3), "off by, median": round(float(np.exp(np.median(np.abs(size))) - 1), 3)}
    return out


def one_scene(job):
    """How far apart the photos of one ETH3D scene put the same points, for every way to make the distances."""
    root, out, scene = job
    rooms = [data.read_room(f, s, c) for f, s, c in data.find_rooms(root) if c == f"ETH3D/{scene}" and (out / "app" / s / f"{f.name}.npz").exists()]
    poses, found = together.read_poses(root / "eth3d_poses" / scene / "images.txt"), []
    for one, other, places in together.pairs_of_photos(rooms, poses):
        depths, both = {"measured": (one.z, other.z)}, []
        for room in (one, other):
            raw = np.load(out / "app" / room.source / f"{room.name}.npz")["raw"]
            guess, d = measure.app_distance(raw, room.z.shape)
            both.append([z * np.nanmedian(room.z / z) for z in (guess, 1 / (d + geometry.true_shift(d, room.z)))])
        depths["app, true size"] = both[0][0], both[1][0]
        depths["app, true size and shift"] = both[0][1], both[1][1]
        for name in METRIC:
            files = [out / name / room.source / f"{room.name}.npz" for room in (one, other)]
            if all(file.exists() for file in files):
                z = [data.fit(np.load(file)["z"], room.z.shape) for file, room in zip(files, (one, other))]
                depths[f"{name}, as it is"] = tuple(z)
                depths[f"{name}, true size"] = tuple(a * np.nanmedian(room.z / a) for a, room in zip(z, (one, other)))
        for name, (z_one, z_other) in depths.items():
            found.append((name, scene, *together.disagreement(one, other, z_one, z_other, poses[one.name], poses[other.name], places)))
    return found


def rooms_together(root, out, pool):
    """ETH3D only: the others have no camera positions."""
    scenes = [scene for scene in data.ETH3D_INDOOR if (root / "eth3d_poses" / scene / "images.txt").exists()]
    each, result = collections.defaultdict(list), {}
    for name, *row in flat(pool.map(one_scene, [(root, out, scene) for scene in scenes])):
        each[name].append(row)
    for name, rows in each.items():
        off, scenes = np.array([r[1] for r in rows]), [f"ETH3D/{r[0]}" for r in rows]
        by_scene = {scene: round(float(np.median([r[1] for r in rows if r[0] == scene])), 4) for scene in sorted({r[0] for r in rows})}
        result[name] = {
            "pairs": len(rows),
            "apart": with_range(np.median(off), [np.median(off[picked]) for picked in draws(scenes)]),
            "sizes differ": round(float(np.exp(np.median([r[2] for r in rows])) - 1), 4),
            "by scene": by_scene,
        }
    return result


def glass(root, out):
    from do_sau import imaging

    result = collections.defaultdict(list)
    for key, _, first, last in together.read_glass(root / "glass" / "validation-0.parquet", GLASS):
        for name in ("app", *METRIC):
            path = out / name / "glass" / f"{key}.npz"
            if not path.exists():
                continue
            said = np.load(path)
            d = imaging.normalise(said["raw"] if name == "app" else 1 / np.maximum(said["z"], 0.05))
            found = together.through_glass(data.fit(d, first.shape), first, last)
            if found:
                result[name].append(found)
    return glass_table(result)


def glass_table(result):
    """For each model: the share of points on glass put nearer to what is behind than to the glass, on average over the pictures."""
    table = {}
    for name, rows in result.items():
        behind = np.array([np.mean(r["where"] > 0.5) for r in rows])
        rng = np.random.default_rng(0)
        again = [behind[rng.integers(0, len(behind), len(behind))].mean() for _ in range(1000)]
        table[name] = {
            "pictures": len(rows),
            "points put nearer to what is behind": with_range(behind.mean(), again),
            "distance error on the pane": round(float(np.median([r["off glass"] for r in rows])), 4),
            "distance error elsewhere": round(float(np.median([r["off clear"] for r in rows])), 4),
        }
    return table


GLASS = 80


def main():
    root, out, target = map(pathlib.Path, sys.argv[1:4])
    jobs = [(f, s, c, out) for f, s, c in data.find_rooms(root) if (out / "app" / s / f"{f.name}.npz").exists()]
    if not jobs:
        sys.exit("No photo has an answer of the app's model. Run phong_3d.predict first.")
    with concurrent.futures.ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(one_photo, jobs, chunksize=4) if r[3].get("app")]
        shared = rooms_together(root, out, pool) if (root / "eth3d_poses").exists() else {}
    results = {"photos asked": len(jobs), "app": {"all": app_part(rows)}, "metric": {}}
    for source in sorted({r[0] for r in rows}):
        results["app"][source] = app_part([r for r in rows if r[0] == source])
    for name in METRIC:
        results["metric"][name] = {"all": metric_part(rows, name)} | {source: metric_part([r for r in rows if r[0] == source], name) for source in sorted({r[0] for r in rows})}
    # The slow models saw only some of the photos, so all are compared on those.
    common = [r for r in rows if all(r[3].get(name) for name in METRIC)]
    if common:
        results["same photos"] = {
            kind: {"app": app_part(some)["lengths"]} | {name: metric_part(some, name) for name in METRIC}
            for kind, some in {"all": common, **{s: [r for r in common if r[0] == s] for s in sorted({r[0] for r in common})}}.items()
        }
    results["together"] = shared
    if (root / "glass").exists():
        results["glass"] = glass(root, out)
    target.write_text(json.dumps(results, indent=1) + "\n")
    each = {f"{s}/{n}": {"scene": c, "naive": round(float(np.nanmedian(r["app"]["errors"][()])), 4), "known": round(float(np.nanmedian(r["app"]["errors"][measure.PARTS])), 4), "focal": round(r["app"]["focal"], 3), "shift": [round(x, 3) for x in r["app"]["shift"]], "corners": [round(float(x), 1) for x in r["app"]["corners"]["both"]]} for s, c, n, r in rows}
    target.with_name(target.stem + "-photos.json").write_text(json.dumps(each) + "\n")
    print(json.dumps(results["app"]["all"], indent=1))


if __name__ == "__main__":
    main()
