"""Is a room from several photos better than each photo alone? On the same photos and the same lengths.

    python -m phong_3d.rooms DATA OUT join.json --photos walk-test

The photos of a room are joined by join.py, which is not told where the camera stood. The true places are only used to judge the result.
Photos that could not be joined are counted, and left out of both sides."""
import argparse
import concurrent.futures
import json
import pathlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import bench, data, geometry, join, lens, measure, steps, together

GROUP = 10  # photos of one room that are joined at once


def groups(root, which):
    """Lists of photos of one room, each photo with its true place: room to camera."""
    root, found = pathlib.Path(root), {}
    if which == "ETH3D":
        for folder, source, scene in data.find_rooms(root, 150):
            if source == "ETH3D":
                found.setdefault(scene, []).append((folder, source, scene))
        # Photos of a scene were taken along a path, so those that follow each other overlap.
        cut = {}
        for scene, jobs in found.items():
            for start in range(0, len(jobs) - 3, GROUP):
                cut[f"{scene} {start // GROUP}"] = jobs[start : start + GROUP]
        return list(cut.values())
    for job in data.find_tablet_rooms(root, (which,)):
        found.setdefault(job[2], []).append(job)
    return [jobs for jobs in found.values() if len(jobs) > 1]


def true_place(root, folder, source, scene):
    if source == "ETH3D":
        return together.read_poses(pathlib.Path(root) / "eth3d_poses" / scene.split("/")[1] / "images.txt")[pathlib.Path(folder).name]
    said = json.loads((pathlib.Path(folder) / "meta.json").read_text())["world_from_camera"]
    turn = Rotation.from_quat(said["quaternion_xyzw"]).as_matrix().T
    return turn, -turn @ np.array(said["translation"])


def one_room(job):
    root, jobs, out, model = job
    rooms, views, places = [], [], []
    for folder, source, scene in jobs:
        path = data.answer(out, model, folder, source)
        if not path.exists():
            continue
        room = data.read_room(folder, source, scene)
        width, height = room.photo.size
        focal = lens.as_written(room.focal[1], width, height)
        z = data.fit(np.load(path)["z"], room.z.shape) * focal / room.focal[1]
        views.append(join.View(cv2.cvtColor(np.asarray(room.photo), cv2.COLOR_RGB2GRAY), z, (focal, focal)))
        rooms.append(room)
        places.append(true_place(root, folder, source, scene))
    if len(rooms) < 2:
        return None
    joined = join.join(views)
    result = {"scene": jobs[0][2], "photos": len(rooms), "groups": [len(group) for group in joined], "which": [sorted(group) for group in joined], "turn": [], "errors": {}}
    for group in joined:
        judge(group, rooms, views, places, result)
    return result


def judge(joined, rooms, views, places, result):
    """Adds the errors of one group of joined photos to the result."""
    order, errors = sorted(joined), result["errors"]
    picked = {i: measure.pick_lengths(rooms[i]) for i in order}
    found = {way: {i: measure.lengths(geometry.points(z[i], views[i].focal), picked[i]) for i in order if picked[i]} for way, z in (("alone", {i: views[i].z for i in order}), ("joined", {i: joined[i][2] for i in order}))}
    for i in found["alone"]:
        true = picked[i][2]
        for way in found:
            # With three lengths known in this photo.
            off = steps.lengths_known(found[way][i], true, *steps.KNOWN["3"])
            if off is not None:
                errors.setdefault(f"{way}, 3 known in the photo", []).append(bench.spread(off))
            errors.setdefault(f"{way}, true size", []).append(bench.spread(measure.errors(found[way][i], picked[i], "best")))
            # With three lengths known in another photo of the group, and none here.
            rng, rows = np.random.default_rng(4), []
            for other in found[way]:
                fit = np.flatnonzero((picked[other][2] > steps.KNOWN["3"][1]) & (picked[other][2] < steps.KNOWN["3"][2]))
                if other == i or len(fit) < 10:
                    continue
                for _ in range(10):
                    known = rng.choice(fit, 3, replace=False)
                    rows.append(np.abs(found[way][i] / true / np.median(found[way][other][known] / picked[other][2][known]) - 1))
            if rows:
                errors.setdefault(f"{way}, 3 known in another photo", []).append(bench.spread(np.concatenate(rows)))
    first = order[0]
    for i in order[1:]:
        turn = joined[i][0] @ joined[first][0].T
        result["turn"].append(float(np.degrees(Rotation.from_matrix(turn @ (places[i][0] @ places[first][0].T).T).magnitude())))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("data", type=pathlib.Path)
    ask.add_argument("out", type=pathlib.Path)
    ask.add_argument("target", type=pathlib.Path)
    ask.add_argument("--photos", choices=("ETH3D", "walk-test", "walk-tune", "tablet-test", "tablet-tune"), default="walk-test")
    ask.add_argument("--model", default="metric3d")
    given = ask.parse_args()
    jobs = [(given.data, jobs, given.out, given.model) for jobs in groups(given.data, given.photos)]
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        found = [r for r in pool.map(one_room, jobs) if r]
    results = json.loads(given.target.read_text()) if given.target.exists() else {}
    results[f"{given.model}, {given.photos}"] = now = report(found)
    given.target.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(now, indent=1))


def report(found):
    rows = [(r["scene"], {name: values[k] for name, values in r["errors"].items() if k < len(values)}) for r in found for k in range(max(map(len, r["errors"].values()), default=0))]
    turns = [t for r in found for t in r["turn"]]
    some = {"rooms": len(found), "photos": sum(r["photos"] for r in found), "photos joined": sum(sum(r["groups"]) for r in found), "of them in the largest group of the room": sum(max(r["groups"], default=0) for r in found), "rooms with none joined": sum(not r["groups"] for r in found)}
    if turns:
        some["camera turned wrong by, degrees"] = {"median": round(float(np.median(turns)), 2), "over 10": round(float(np.mean(np.array(turns) > 10)), 3)}
    if rows:
        some["errors"] = steps.table(rows)
        some["changes"] = {name: steps.compare(rows, f"alone, {name}", f"joined, {name}") for name in ("3 known in the photo", "3 known in another photo", "true size") if f"alone, {name}" in some["errors"]}
    return some


if __name__ == "__main__":
    main()
