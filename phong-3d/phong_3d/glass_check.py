"""How much of the glass is still seen through after its pane was put back: told where the glass is, and with a model that looks for it.
`python -m phong_3d.glass_check DATA OUT results.json [network.onnx ...]`, after `predict metric3d DATA OUT --glass`. Needs tokenizers.
Networks taught by glass_train.py are judged beside CLIPSeg, on the same pictures.

The pictures are rooms made by computer (LayeredDepth-Syn), the only ones here in which both the pane and what is behind it are known.
The finder is CLIPSeg (Apache 2.0), a small open model that marks what a few words name."""
import json
import pathlib
import sys

import cv2
import numpy as np

from . import bench, data, geometry, glass, together

WORDS = ("glass", "a window pane", "a glass cabinet")
SURE = 0.2  # picked from 0.1 to 0.5 on every second picture, from the first on, where they do about equally badly; the result is over the others
BEHIND = 0.15  # a pane counts when what is behind it is this much farther, as in together.through_glass


def finder():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    name = "Xenova/clipseg-rd64-refined"
    net = onnxruntime.InferenceSession(hf_hub_download(name, "onnx/model.onnx"), providers=["CPUExecutionProvider"])
    words = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json")).compile()
    rows = [words.encode(word).ids for word in WORDS]
    longest = max(map(len, rows))
    ids = np.array([row + [row[-1]] * (longest - len(row)) for row in rows])
    seen = np.array([[1] * len(row) + [0] * (longest - len(row)) for row in rows])

    def find(photo, shape):
        x = (np.asarray(photo.resize((352, 352))).astype(np.float32) / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        x = np.repeat(x.astype(np.float32).transpose(2, 0, 1)[None], len(WORDS), 0)
        said = net.run(["logits"], {"input_ids": ids, "attention_mask": seen, "pixel_values": x})[0].max(0)
        return 1 / (1 + np.exp(-cv2.resize(said, shape[::-1]))) > SURE

    return find


def taught(path):
    """A network from glass_train.py. It gets the photo with a long side of 512, both sides divisible by 32, as 0 to 255."""
    import onnxruntime

    net = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def find(photo, shape):
        scale = 512 / max(photo.size)
        x = np.asarray(photo.resize(tuple(max(32, round(side * scale / 32) * 32) for side in photo.size))).astype(np.float32)
        said = net.run(["glass"], {"photo": x.transpose(2, 0, 1)[None]})[0][0, 0]
        return cv2.resize(said, shape[::-1]) > 0  # logits: over 0 is more likely glass than not

    return find


def seen_through(z, first, last, pane):
    """The share of points of the pane that are put nearer to what is behind it. The size comes from the points without glass."""
    known = np.where((first > 0) & (np.abs(last / np.maximum(first, 1e-6) - 1) < 0.01) & ~geometry.edges(np.where(first > 0, first, np.nan)), first, np.nan)
    z = z * np.nanmedian(known / z)
    where = (1 / first[pane] - 1 / z[pane]) / (1 / first[pane] - 1 / last[pane])
    return float((where > 0.5).mean()), float(np.nanmedian(np.abs(z / known - 1)))


def main():
    root, out, target = map(pathlib.Path, sys.argv[1:4])
    finders = {"CLIPSeg": finder()} | {path.stem: taught(path) for path in map(pathlib.Path, sys.argv[4:])}
    rows = {name: [] for name in ("as the model says", "told where the glass is", *(f"glass found by {name}" for name in finders))}
    overlap, count = {name: [] for name in finders}, 0
    for number, (key, photo, first, last) in enumerate(together.read_glass(root / "glass" / "validation-0.parquet", bench.GLASS)):
        if number % 2 == 0:
            continue
        path = out / "metric3d" / "glass" / f"{key}.npz"
        pane = (first > 0) & (last > first * (1 + BEHIND))
        clear = (first > 0) & (np.abs(last / np.maximum(first, 1e-6) - 1) < 0.01)
        if not path.exists() or pane.sum() < 500 or clear.sum() < 5000:
            continue
        z = data.fit(np.load(path)["z"], first.shape)
        found = {name: find(photo, first.shape) for name, find in finders.items()}
        for name, mask in found.items():
            overlap[name].append((mask & pane).sum() / (mask | pane).sum())
        count += 1
        for name, shape in zip(rows, (z, glass.put_back(z, pane), *(glass.put_back(z, mask) for mask in found.values()))):
            rows[name].append(seen_through(shape, first, last, pane))
    rng, result = np.random.default_rng(0), {"pictures": count, "overlap of the glass found with the true glass": {name: round(float(np.mean(values)), 3) for name, values in overlap.items()}}
    for name, values in rows.items():
        through, elsewhere = np.array(values).T
        again = [through[rng.integers(0, len(through), len(through))].mean() for _ in range(1000)]
        result[name] = {"points seen through": bench.with_range(through.mean(), again), "distance error elsewhere": round(float(np.median(elsewhere)), 4)}
    # Picture by picture against CLIPSeg, with the range over pictures: below 0 is less seen through.
    old = np.array(rows["glass found by CLIPSeg"]).T[0]
    for path in map(pathlib.Path, sys.argv[4:]):
        off = np.array(rows[f"glass found by {path.stem}"]).T[0] - old
        result[f"{path.stem} against CLIPSeg"] = bench.with_range(off.mean(), [off[rng.integers(0, len(off), len(off))].mean() for _ in range(1000)])
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
