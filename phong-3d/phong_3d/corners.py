"""How deep is the edge of a thing? People measure from edge to edge, and there a model's depth slides from the thing to what is behind it.

    python -m phong_3d.corners DATA OUT --model large-base --photos t6

A person aims at a point of a thing that lies beside a jump of the true depth, and misses it by up to two points of 640. Error of the depth
the app then takes against the true depth of the point aimed at: "as it is" in the depth map, and "nearer side" as in static/room.js.
"elsewhere": the same for places without any jump near them, where the second should change nothing."""
import argparse
import base64
import json
import pathlib

import cv2
import numpy as np

from do_sau import metric

from . import app, data, geometry, steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--model", default="metric3d")
    parser.add_argument("--photos", default="tune")
    options = parser.parse_args()
    code, rng, square = app.page(), np.random.default_rng(0), np.ones((7, 7), np.uint8)
    errors = {where: {"as it is": [], "nearer side": []} for where in ("at edges", "elsewhere")}
    for folder, source, scene in steps.photos(options.data, options.photos):
        answer = data.answer(options.out, options.model, folder, source)
        if not answer.exists():
            continue
        true = data.read_room(folder, source, scene).z
        found = data.fit(np.load(answer)["z"], true.shape)
        height, width = true.shape
        known = np.isfinite(true) & (true > 0)
        near = cv2.erode(np.where(known, true, 1e6).astype(np.float32), square)
        far = cv2.dilate(np.where(known, true, 0).astype(np.float32), square)
        calm = ~geometry.edges(true)
        places = {"at edges": np.argwhere(cv2.erode(known.astype(np.uint8), square).astype(bool) & (far > 1.15 * near) & (true < 1.02 * near)), "elsewhere": np.argwhere(calm)}
        if min(map(len, places.values())) < 200:
            continue
        found = found / np.median(found[calm] / true[calm])
        room = {"width": width, "height": height, "focal": 1, "up": [0, -1, 0], "front": [0, 0, -1], "depth": base64.b64encode(metric.pack(found)).decode()}
        for where, some in places.items():
            aimed = some[rng.choice(len(some), 200, replace=False)]
            hit = np.clip(aimed + (rng.integers(-2, 3, aimed.shape) if where == "at edges" else 0), 0, [height - 1, width - 1])
            depth = app.ask(code, {"room": room, "places": [[(x + 0.5) / width, (y + 0.5) / height] for y, x in hit.tolist()]})
            for way, z in (("as it is", found[hit[:, 0], hit[:, 1]]), ("nearer side", depth)):
                errors[where][way].append(np.abs(z / true[aimed[:, 0], aimed[:, 1]] - 1))
    table = {where: {way: [round(100 * float(x), 1) for x in np.percentile(np.concatenate(rows), [50, 90])] for way, rows in ways.items()} for where, ways in errors.items()}
    print(json.dumps({f"{options.model}, {options.photos}": {"photos": len(errors["elsewhere"]["as it is"]), **table}}))


if __name__ == "__main__":
    main()
