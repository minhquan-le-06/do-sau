"""Metric3D without the work on the empty frame around a photo.

Metric3D was trained on pictures of 616 x 1064 points, so a photo of another shape is put in the middle of such a frame, and the rest is filled with
one colour. The network then spends as much on that colour as on the photo: 56 % of the frame for an upright phone photo. Here the ONNX file is
changed, its weights are not: the picture is cut into patches and every patch gets the place it has in the whole frame, then

  1. only the patches of the photo, and as many of the empty ones as asked, go through the transformer (input `keep`);
  2. each empty patch that stays counts in the attention for all those it stands for (input `weigh`, added before the softmax): ln of how many;
  3. the part that turns patches into depth sees only the photo and a margin around it (inputs `back` and `grid`).

The file that is written holds no weights: it says where each of them lies in the original, which has to be in the same folder.

    python -m phong_3d.lean make FULL.onnx LEAN.onnx
    python -m phong_3d.lean predict FULL.onnx LEAN.onnx DATA OUT --name small --photos tune --ways full drop every4     as predict.py keeps its answers
    python -m phong_3d.lean unpack large-lean.zip OUT       what kernel/lean.py brought back, as if predict had been run here
    python -m phong_3d.lean agree DATA OUT results-lean.json --name small --photos tune --ways drop every4      how far each way is from the full answer
    python -m phong_3d.lean choose DATA OUT results-lean.json --name small --photos tune --ways weigh2 weigh4   what that does to lengths
    python -m phong_3d.lean score DATA OUT results-lean.json --name small --photos t6 --ways weigh2        lengths through the app, as app.py
    python -m phong_3d.lean speed FULL.onnx LEAN.onnx results-lean.json --name small"""
import argparse
import io
import json
import math
import pathlib
import subprocess
import sys
import time
import zipfile

import numpy as np

from . import data, predict

PATCH = 14
FEW = 1 / 8  # with less of the frame than this empty there is nothing to win, and all of it stays
OWN = 5  # tokens that belong to no patch: one for the whole picture and four registers
TOKENS = "/depth_model/encoder/Concat_8_output_0"  # what goes into the first block of the transformer
LAST = "/depth_model/encoder/norm/Add_1_output_0"  # what comes out of it
SIDES = "/depth_model/encoder/Div_output_0", "/depth_model/encoder/Div_1_output_0"  # patches down and across


def make(full, lean, every=None):
    """Write the file that takes `keep`, `weigh`, `back` and `grid`. `every` is written into it for the app, see chosen()."""
    import mmap

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    net = onnx.load(str(full))
    graph = net.graph
    made = {o for n in graph.node for o in n.output}
    if not {TOKENS, LAST, *SIDES} <= made:
        raise ValueError(f"{full} is not the Metric3D file this was written for")
    maker = {o: n for n in graph.node for o in n.output}
    constants = {n.output[0]: n.attribute[0].t for n in graph.node if n.op_type == "Constant"} | {weight.name: weight for weight in graph.initializer}
    scales, blocks, nodes, users = set(), 0, [], {TOKENS: 0, LAST: 0, **dict.fromkeys(SIDES, 0)}
    fresh = {TOKENS: "lean/tokens", LAST: "lean/last", SIDES[0]: "lean/down", SIDES[1]: "lean/across"}
    for node in graph.node:
        decoder = not node.name.startswith("/depth_model/encoder")
        for i, name in enumerate(node.input):
            if name in fresh and (decoder or name == TOKENS):
                node.input[i] = fresh[name]
                users[name] += 1
        if node.op_type == "Softmax" and not decoder:
            # query x key + ln(how many) is the same as one more number in each query, 1, and in each key, ln(how many). Adding it afterwards would
            # take one more table of all patches by all patches.
            queries = maker[maker[node.input[0]].input[0]]
            keys = maker[maker[node.input[0]].input[1]]
            if (queries.op_type, keys.op_type) != ("Mul", "Transpose"):
                raise ValueError(f"{node.name} is not fed as it was in the files this was written for")
            for user, more in ((queries, "lean/ones"), (keys, "lean/weigh")):
                nodes.insert(nodes.index(user), helper.make_node("Concat", [user.input[0], more], [f"{user.name}/more"], f"{user.name}/concat", axis=3))
                user.input[0] = f"{user.name}/more"
            scales.add(float(numpy_helper.to_array(constants[queries.input[1]])))
            blocks += 1
        nodes.append(node)
        if TOKENS in node.output:
            nodes.append(helper.make_node("Gather", [TOKENS, "keep"], [fresh[TOKENS]], "lean/keep", axis=1))
        if LAST in node.output:
            nodes.append(helper.make_node("Gather", [LAST, "back"], [fresh[LAST]], "lean/back", axis=1))
    if not all(users.values()) or not blocks:
        raise ValueError(f"nothing uses {[name for name, count in users.items() if not count]}, {blocks} blocks")
    (scale,) = scales  # 1 by the root of the numbers in a query
    wide = next(math.prod(weight.dims) // 3 for weight in graph.initializer if weight.name.endswith("blocks.0.0.attn.qkv.bias"))
    for name, kind, dims, values in (("zero", TensorProto.INT64, [], [0]), ("one", TensorProto.INT64, [], [1]), ("column", TensorProto.INT64, [4], [1, 1, -1, 1]), ("heads", TensorProto.INT64, [4], [1, round(wide * scale**2), 1, 1]),
                                     ("none", TensorProto.FLOAT, [], [0]), ("unscaled", TensorProto.FLOAT, [], [1 / scale])):
        graph.initializer.append(helper.make_tensor(f"lean/{name}", kind, dims, values))
    first = [("Gather", ["grid", "lean/zero"], fresh[SIDES[0]]), ("Gather", ["grid", "lean/one"], fresh[SIDES[1]]), ("Reshape", ["weigh", "lean/column"], "lean/once"), ("Expand", ["lean/once", "lean/heads"], "lean/weigh"),
             ("Mul", ["lean/weigh", "lean/none"], "lean/nothing"), ("Add", ["lean/nothing", "lean/unscaled"], "lean/ones")]
    nodes[:0] = [helper.make_node(kind, takes, [gives], f"{gives}/make") for kind, takes, gives in first]
    del graph.node[:]
    graph.node.extend(nodes)
    graph.input.extend([helper.make_tensor_value_info("keep", TensorProto.INT64, ["kept"]), helper.make_tensor_value_info("weigh", TensorProto.FLOAT, ["kept"]), helper.make_tensor_value_info("back", TensorProto.INT64, ["seen"]), helper.make_tensor_value_info("grid", TensorProto.INT64, [2])])
    with open(full, "rb") as file:
        whole, at = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ), 0
        for weight in graph.initializer:
            if len(raw := weight.raw_data) < 1024:
                continue
            at = whole.find(raw, at)  # they lie in the order in which they are listed
            if at < 0:
                raise ValueError(f"{weight.name} is not in {full} where it should be")
            weight.ClearField("raw_data")
            weight.data_location = TensorProto.EXTERNAL
            for key, value in {"location": pathlib.Path(full).name, "offset": at, "length": len(raw)}.items():
                weight.external_data.add(key=key, value=str(value))
    if every:
        net.metadata_props.add(key="every", value=str(every))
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
    if every > 1 and (~inside).mean() < FEW:
        kept[:], margin = True, None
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


def session(path, threads=0, gpu=False, pool=True):
    """`pool`: keep memory for the next photo, as the runtime does unless told otherwise. Without, it goes back after each step."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = pool
    options.log_severity_level, options.intra_op_num_threads = 3, threads
    if not gpu:
        return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    onnxruntime.preload_dlls(directory="")  # the CUDA libraries installed with it, not those of torch
    net = onnxruntime.InferenceSession(str(path), options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    net.disable_fallback()  # better no answer than one from the CPU after hours
    if net.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("The GPU is not used")
    return net


def pack(out, target, name):
    """All answers of one model in one file, in steps of 0.025 %, as differences from point to point: those are small, so they pack well."""
    with zipfile.ZipFile(target, "w") as archive:
        for file in sorted(out.glob(f"{name}-*/*/*.npz")):
            steps, packed = np.round(np.log(np.maximum(np.load(file)["z"], 1e-3)) * 4000).astype(np.int16), io.BytesIO()
            np.savez_compressed(packed, steps=np.diff(steps, axis=1, prepend=np.int16(0)))
            archive.writestr(file.relative_to(out).as_posix(), packed.getvalue())


def unpack(source, out):
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, z=np.exp(np.cumsum(np.load(io.BytesIO(archive.read(name)))["steps"].astype(np.int32), axis=1) / 4000).astype(np.float32))
    return len(archive.namelist())


SHAPES = {"upright 3:4": (1440, 1080), "wide 4:3": (1080, 1440), "wide 16:9": (1080, 1920)}


def timed(path, way, shape, runs, pool):
    """In a process of its own, so that the memory is that of one file and one way."""
    import resource

    from PIL import Image

    net, photo = session(path, pool=pool), np.asarray(Image.open(pathlib.Path(__file__).resolve().parents[2] / "do-sau" / "phong.jpg").convert("RGB").resize(SHAPES[shape][::-1]))
    ask(net, photo, 1.0, way)
    took = [ask(net, photo, 1.0, way)[1] for _ in range(runs)]
    return {"seconds": round(float(np.median(took)), 3), "runs": runs, "peak MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}


def agree(root, out, name, which, ways):
    """How far each way is from the answer of the whole frame, photo by photo: in depth, and in shape, which is once the size is made equal.
    In percent, for the middle photo and for the worst one."""
    from . import steps

    files = [data.answer(out, f"{name}-full", folder, source) for folder, source, _ in steps.photos(root, which)]
    files = [file for file in files if file.exists()]
    found = {}
    for way in ways:
        rows, strays = {"upright": [], "wide": []}, []
        for file in files:
            other = out / f"{name}-{way}" / file.relative_to(out / f"{name}-full")
            if other.exists():
                before, after = (np.load(each)["z"] for each in (file, other))
                ratio = data.fit(after, before.shape) / before
                off, rim = np.abs(ratio - 1), np.ones(ratio.shape, bool)
                rim[6:-6, 6:-6] = False
                strays.append((off > 0.3, rim))
                rows["upright" if before.shape[0] > before.shape[1] else "wide"].append([np.median(off), np.percentile(off, 99), np.median(np.abs(ratio / np.median(ratio) - 1))])
        found[way] = {shape: {"photos": len(some), **{what: [round(100 * float(x), 2) for x in (np.median(column), np.max(column))] for what, column in zip(("depth", "depth, 99th of 100 points", "shape"), np.transpose(some))}} for shape, some in rows.items() if some}
        found[way]["points off by more than 30"] = round(100 * float(np.mean([far.mean() for far, _ in strays])), 3)
        found[way]["of these in the outer 6 rows"] = round(100 * float(sum((far & rim).sum() for far, rim in strays) / max(1, sum(far.sum() for far, _ in strays))), 1)
    return found


def choose(root, out, name, which, ways):
    """Lengths of the photos for choosing, as in steps.py with 3 known lengths and all that the app does to the shape: each way against the whole frame, paired, in points of a percent."""
    from . import steps

    what = "right angles, bend, 3 known"
    told = {way: [steps.one_photo(job) for job in steps.choose(root, out, f"{name}-{way}", which)] for way in ("full", *ways)}
    found = {}
    for way in ways:
        rows = [(one[0], {"before": one[1][what], "after": other[1][what]}) for one, other in zip(told["full"], told[way], strict=True) if one and what in one[1]]
        both = steps.compare(rows, "before", "after")
        found[way] = {"photos": both["photos"], "scenes": both["scenes"], **{key: round(100 * both[key], 2) for key in ("before", "after")}, "difference": [round(100 * x, 2) for x in both["difference"]]}
    return found


def score(root, out, name, which, ways):
    """Lengths through the app for the whole frame and for each way, and the paired difference with its 95 % range over scenes. In percent.
    Upright photos also by themselves: most is left out of these, and they are the smaller part."""
    from . import app, bench, steps

    jobs, model = steps.photos(root, which), {"small": "nho", "large": "lon"}[name]
    told = {way: list(app.errors(jobs, model, out, f"{name}-{way}")) for way in ("full", *ways)}
    shapes = [np.load(data.answer(out, f"{name}-full", *job[:2]))["z"].shape for job, *_ in told["full"]]
    found = {}
    for way in ways:
        assert [job for job, *_ in told["full"]] == [job for job, *_ in told[way]]
        for some, fits in (("all", lambda high, wide: True), ("upright", lambda high, wide: high > wide), ("wide", lambda high, wide: high <= wide)):
            part = {}
            for lens in ("read", "guessed"):
                for count in app.COUNTS:
                    rows = [(job[2], {"before": one[lens, count], "after": other[lens, count]}) for (job, _, one), (*_, other), shape in zip(told["full"], told[way], shapes) if fits(*shape)]
                    if not rows:
                        continue
                    both = steps.compare(rows, "before", "after")
                    tails = [round(100 * float(bench.middle([row[key] for _, row in rows])[1]), 2) for key in ("before", "after")]
                    part[f"{lens} lens, {count} known"] = {"photos": both["photos"], "scenes": both["scenes"], **{key: round(100 * both[key], 2) for key in ("before", "after")}, "difference": [round(100 * x, 2) for x in both["difference"]], "90th percentile": tails}
            if part:
                found.setdefault(way, {})[some] = part
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("do", choices=("make", "predict", "pack", "unpack", "agree", "choose", "score", "speed", "timed"))
    parser.add_argument("more", nargs="+")
    parser.add_argument("--name", default="small", choices=("small", "large"))
    parser.add_argument("--photos", default="tune", choices=("t6", "tune", "tablet-test", "tablet-tune"))
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=("full", "drop"))
    parser.add_argument("--every", type=int, default=1, help="only every so many photos; for make: what the app is to use, 4 for small and 2 for large")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--no-pool", action="store_true", help="for speed: give memory back after each step")
    parser.add_argument("--runs", type=int, default=5)
    given = parser.parse_args()
    if given.do in ("agree", "choose", "score", "speed"):
        target = pathlib.Path(given.more.pop())
        results = json.loads(target.read_text()) if target.exists() else {}
        part = results.setdefault(given.do, {})
        keep = lambda: target.write_text(json.dumps(results, indent=1) + "\n")
    if given.do == "make":
        make(*given.more, every=given.every if given.every > 1 else None)
    elif given.do == "pack":
        pack(*map(pathlib.Path, given.more), given.name)
    elif given.do == "unpack":
        print(unpack(*map(pathlib.Path, given.more)), "answers")
    elif given.do == "timed":
        full, lean, way, shape = given.more
        print(json.dumps(timed(full if way == "full" else lean, way, shape, given.runs, not given.no_pool)))
    elif given.do == "speed":
        for shape in SHAPES:
            for way in given.ways:
                run = subprocess.run([sys.executable, "-m", "phong_3d.lean", "timed", *given.more, way, shape, "--runs", str(given.runs), *(["--no-pool"] if given.no_pool else [])], check=True, capture_output=True, text=True)
                name = f"{way}, memory given back" if given.no_pool else way
                part.setdefault(given.name, {}).setdefault(shape, {})[name] = json.loads(run.stdout.splitlines()[-1])
                print(given.name, shape, name, part[given.name][shape][name], flush=True)
                keep()
    elif given.do in ("agree", "choose", "score"):
        part[f"{given.name}, {given.photos}"] = {"agree": agree, "choose": choose, "score": score}[given.do](*map(pathlib.Path, given.more), given.name, given.photos, given.ways)
        print(json.dumps(part[f"{given.name}, {given.photos}"], indent=1))
        keep()
    else:
        from . import steps

        full, lean, root, out = map(pathlib.Path, given.more)
        nets, (index, parts) = {}, map(int, given.part.split("/"))
        for folder, source, scene in steps.photos(root, given.photos)[:: given.every][index::parts]:
            room = None
            for way in given.ways:
                target = data.answer(out, f"{given.name}-{way}", folder, source)
                if target.exists():
                    continue
                room = room or data.read_room(folder, source, scene)
                path = full if way == "full" else lean
                nets[path] = nets.get(path) or session(path, given.threads, given.gpu)
                z, _ = ask(nets[path], np.asarray(room.photo), room.focal[1], way)
                if max(z.shape) > data.WIDTH:
                    z = data.fit(z, [round(side * data.WIDTH / max(z.shape)) for side in z.shape])
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, z=z)
        print("done", given.photos, given.part, flush=True)


if __name__ == "__main__":
    main()
