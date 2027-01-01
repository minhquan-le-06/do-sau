"""Metric3D without the work on the empty frame around a photo.

Metric3D was trained on pictures of 616 x 1064 points, so a photo of another shape is put in the middle of such a frame, and the rest is filled with
one colour. The network then spends as much on that colour as on the photo: 56 % of the frame for an upright phone photo. Here the ONNX file is
changed, its weights are not: the picture is cut into patches and every patch gets the place it has in the whole frame, then

  1. only the patches of the photo, and as many of the empty ones as asked, go through the transformer (input `keep`);
  2. each empty patch that stays counts in the attention for all those it stands for (input `weigh`, added before the softmax): ln of how many;
  3. the part that turns patches into depth sees only the photo and a margin around it (inputs `back` and `grid`).

    python -m phong_3d.lean make FULL.onnx LEAN.onnx
    python -m phong_3d.lean predict FULL.onnx LEAN.onnx DATA OUT --name small --photos tune --ways full drop every4     as predict.py keeps its answers
    python -m phong_3d.lean speed FULL.onnx LEAN.onnx speed.json --name small"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

from . import data, predict

PATCH = 14
OWN = 5  # tokens that belong to no patch: one for the whole picture and four registers
TOKENS = "/depth_model/encoder/Concat_8_output_0"  # what goes into the first block of the transformer
LAST = "/depth_model/encoder/norm/Add_1_output_0"  # what comes out of it
SIDES = "/depth_model/encoder/Div_output_0", "/depth_model/encoder/Div_1_output_0"  # patches down and across


def make(full, lean):
    """Write the file that takes `keep`, `weigh`, `back` and `grid`."""
    import onnx
    from onnx import TensorProto, helper

    net = onnx.load(str(full))
    graph = net.graph
    made = {o for n in graph.node for o in n.output}
    if not {TOKENS, LAST, *SIDES} <= made:
        raise ValueError(f"{full} is not the Metric3D file this was written for")
    blocks, nodes, users = 0, [], {TOKENS: 0, LAST: 0, **dict.fromkeys(SIDES, 0)}
    fresh = {TOKENS: "lean/tokens", LAST: "lean/last", SIDES[0]: "lean/down", SIDES[1]: "lean/across"}
    for node in graph.node:
        decoder = not node.name.startswith("/depth_model/encoder")
        for i, name in enumerate(node.input):
            if name in fresh and (decoder or name == TOKENS):
                node.input[i] = fresh[name]
                users[name] += 1
        if node.op_type == "Softmax" and not decoder:
            nodes.append(helper.make_node("Add", [node.input[0], "weigh"], [f"{node.name}/weighed"], f"{node.name}/weigh"))
            node.input[0] = f"{node.name}/weighed"
            blocks += 1
        nodes.append(node)
        if TOKENS in node.output:
            nodes.append(helper.make_node("Gather", [TOKENS, "keep"], [fresh[TOKENS]], "lean/keep", axis=1))
        if LAST in node.output:
            nodes.append(helper.make_node("Gather", [LAST, "back"], [fresh[LAST]], "lean/back", axis=1))
    if not all(users.values()) or not blocks:
        raise ValueError(f"nothing uses {[name for name, count in users.items() if not count]}, {blocks} blocks")
    zero, one = (helper.make_tensor(f"lean/{name}", TensorProto.INT64, [], [value]) for name, value in (("zero", 0), ("one", 1)))
    graph.initializer.extend([zero, one])
    nodes[:0] = [helper.make_node("Gather", ["grid", at.name], [fresh[side]], f"{fresh[side]}/take", axis=0) for side, at in zip(SIDES, (zero, one))]
    del graph.node[:]
    graph.node.extend(nodes)
    graph.input.extend([helper.make_tensor_value_info("keep", TensorProto.INT64, ["kept"]), helper.make_tensor_value_info("weigh", TensorProto.FLOAT, ["kept"]), helper.make_tensor_value_info("back", TensorProto.INT64, ["seen"]), helper.make_tensor_value_info("grid", TensorProto.INT64, [2])])
    onnx.save(net, str(lean))


def chosen(box, frame=predict.TRAINED, every=0, margin=None, weighed=False):
    """The four extra inputs, and the part of the frame (top, left, down, across, in patches) that the answer covers.

    `box`: top, left, height and width of the photo in the frame, in points. `every`: keep one empty patch of each square of so many by so many;
    0 keeps none and 1 all. `weighed`: these count for all the empty ones they are closest to. `margin`: patches around the photo that the last part of the network sees; None: the whole frame.
    Where a patch was left out, the last part gets what came out for the closest empty patch that was kept, or without any, for the closest one of the photo."""
    down, across = (side // PATCH for side in frame)
    top, left, height, width = box
    rows, columns = np.arange(down), np.arange(across)
    inside = np.outer((rows * PATCH < top + height) & ((rows + 1) * PATCH > top), (columns * PATCH < left + width) & ((columns + 1) * PATCH > left))
    kept = inside.copy()
    if every:
        kept |= np.outer(rows % every == every // 2, columns % every == every // 2)
    y, x = np.nonzero(kept)
    part = 0, 0, down, across
    if margin is not None:
        ins = np.argwhere(inside)
        low, high = np.maximum(ins.min(0) - margin, 0) // 2 * 2, np.minimum((ins.max(0) + 1 + margin + 1) // 2 * 2, (down, across))  # the last part halves what it gets once more
        part = (*low.tolist(), *(high - low).tolist())
    yy, xx = np.mgrid[part[0] : part[0] + part[2], part[1] : part[1] + part[3]]
    place = np.full(kept.shape, -1)
    place[kept] = np.arange(len(y))
    if not kept.all():
        empty = ~inside[y, x]
        from_, lost = np.flatnonzero(empty) if empty.any() else np.arange(len(y)), np.argwhere(~kept)
        place[~kept] = from_[((lost[:, None] - np.stack([y[from_], x[from_]], 1)) ** 2).sum(2).argmin(1)]
    back = place[yy, xx]
    weigh = np.ones(OWN + len(y), np.float32)
    if weighed:
        weigh[OWN:] = np.where(inside[y, x], 1, np.bincount(place[~inside], minlength=len(y)).clip(1))
    own = np.arange(OWN)
    feed = {"keep": np.concatenate([own, OWN + y * across + x]), "back": np.concatenate([own, OWN + back.ravel()]), "grid": np.array(part[2:])}
    return {name: value.astype(np.int64) for name, value in feed.items()} | {"weigh": np.log(weigh)}, part


WAYS = {"full": None, "same": {"every": 1}, "drop": {}} | {f"every{n}": {"every": n} for n in (2, 4, 8)} | {f"weigh{n}": {"every": n, "weighed": True} for n in (2, 4, 8, 16)}
WAYS |= {f"{name}-crop{margin}": {**how, "margin": margin} for name, how in WAYS.items() if how is not None for margin in (0, 2, 4)}


def framed(photo, frame=predict.TRAINED):
    """The photo in the middle of the frame, and where it lies. As in predict.ask_metric3d."""
    import cv2

    high, wide = frame
    scale = min(high / photo.shape[0], wide / photo.shape[1])
    size = round(photo.shape[1] * scale), round(photo.shape[0] * scale)
    top, left = (high - size[1]) // 2, (wide - size[0]) // 2
    filled = np.broadcast_to(np.array([123.675, 116.28, 103.53], np.float32), (high, wide, 3)).copy()
    filled[top : top + size[1], left : left + size[0]] = cv2.resize(photo, size, interpolation=cv2.INTER_LINEAR)
    return filled.transpose(2, 0, 1)[None], (top, left, size[1], size[0])


def ask(net, photo, focal, way):
    """Metres for a photo of a camera with this focal length in heights, the way predict.ask_metric3d gives them, and the seconds the network took."""
    picture, box = framed(photo)
    feed, part = ({}, (0, 0, *(side // PATCH for side in predict.TRAINED))) if WAYS[way] is None else chosen(box, **WAYS[way])
    began = time.perf_counter()
    out = net.run(["predicted_depth"], {"pixel_values": picture, **feed})[0].squeeze()
    took = time.perf_counter() - began
    points = out.shape[0] / (part[2] * PATCH)  # of the answer for each of the frame
    top, left = box[0] - part[0] * PATCH, box[1] - part[1] * PATCH
    cut = np.s_[int(top * points) : int((top + box[2]) * points), int(left * points) : int((left + box[3]) * points)]
    return out[cut].astype(np.float32) * focal * box[2] / 1000, took


def session(path, threads=0):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level, options.intra_op_num_threads = 3, threads
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


SHAPES = {"upright 3:4": (1440, 1080), "wide 4:3": (1080, 1440), "wide 16:9": (1080, 1920)}


def timed(path, way, shape, runs):
    """In a process of its own, so that the memory is that of one file and one way."""
    import resource

    from PIL import Image

    net, photo = session(path), np.asarray(Image.open(pathlib.Path(__file__).resolve().parents[2] / "do-sau" / "phong.jpg").convert("RGB").resize(SHAPES[shape][::-1]))
    ask(net, photo, 1.0, way)
    took = [ask(net, photo, 1.0, way)[1] for _ in range(runs)]
    return {"seconds": round(float(np.median(took)), 3), "peak MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}


def main():
    ask_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask_.add_argument("do", choices=("make", "predict", "speed", "timed"))
    ask_.add_argument("full", type=pathlib.Path)
    ask_.add_argument("lean", type=pathlib.Path)
    ask_.add_argument("more", nargs="*")
    ask_.add_argument("--name", default="small")
    ask_.add_argument("--photos", default="tune", choices=("t6", "tune", "tablet-test", "tablet-tune"))
    ask_.add_argument("--ways", nargs="+", choices=WAYS, default=("full", "drop"))
    ask_.add_argument("--every", type=int, default=1, help="only every so many photos")
    ask_.add_argument("--part", default="0/1")
    ask_.add_argument("--threads", type=int, default=0)
    ask_.add_argument("--runs", type=int, default=5)
    given = ask_.parse_args()
    if given.do == "make":
        make(given.full, given.lean)
    elif given.do == "timed":
        way, shape = given.more
        print(json.dumps(timed(given.full if way == "full" else given.lean, way, shape, given.runs)))
    elif given.do == "speed":
        target = pathlib.Path(given.more[0])
        found = json.loads(target.read_text()) if target.exists() else {}
        for shape in SHAPES:
            for way in given.ways:
                run = subprocess.run([sys.executable, "-m", "phong_3d.lean", "timed", given.full, given.lean, way, shape, "--runs", str(given.runs)], check=True, capture_output=True, text=True)
                found.setdefault(given.name, {}).setdefault(shape, {})[way] = json.loads(run.stdout.splitlines()[-1])
                print(given.name, shape, way, found[given.name][shape][way], flush=True)
                target.write_text(json.dumps(found, indent=1) + "\n")
    else:
        from . import steps

        root, out = map(pathlib.Path, given.more)
        nets, (index, parts) = {}, map(int, given.part.split("/"))
        for folder, source, scene in steps.photos(root, given.photos)[:: given.every][index::parts]:
            room = None
            for way in given.ways:
                target = data.answer(out, f"{given.name}-{way}", folder, source)
                if target.exists():
                    continue
                room = room or data.read_room(folder, source, scene)
                path = given.full if way == "full" else given.lean
                nets[path] = nets.get(path) or session(path, given.threads)
                z, _ = ask(nets[path], np.asarray(room.photo), room.focal[1], way)
                if max(z.shape) > data.WIDTH:
                    z = data.fit(z, [round(side * data.WIDTH / max(z.shape)) for side in z.shape])
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, z=z)
        print("done", given.photos, given.part, flush=True)


if __name__ == "__main__":
    main()
