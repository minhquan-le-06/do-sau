"""How much of the glass is still seen through after its pane was put back: told where the glass is, and with networks that look for it.
`python -m phong_3d.glass_check DATA OUT results.json [other.onnx ...]`, after `predict metric3d DATA OUT --glass`. Needs tokenizers and pyarrow.

The finders are the app's own network, others from glass_train.py if named, and CLIPSeg (Apache 2.0), a small open model that marks what a few words name.
Whether a pane is seen through is told on rooms made by computer (LayeredDepth-Syn), the only ones here in which both the pane and what is behind it are
known. How well glass is found is told on real photos, too: the test part of GSD, in which people marked it. None of the networks learnt from either."""
import io
import json
import pathlib
import sys

import cv2
import numpy as np
from do_sau import glass
from PIL import Image

from . import bench, data, geometry, together

WORDS = ("glass", "a window pane", "a glass cabinet")
SURE = 0.2  # picked from 0.1 to 0.5 on every second picture, from the first on, where they do about equally badly; the result is over the others
BEHIND = 0.15  # a pane counts when what is behind it is this much farther, as in together.through_glass


def clipseg():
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


def seen_through(z, first, last, pane):
    """The share of points of the pane that are put nearer to what is behind it. The size comes from the points without glass."""
    known = np.where((first > 0) & (np.abs(last / np.maximum(first, 1e-6) - 1) < 0.01) & ~geometry.edges(np.where(first > 0, first, np.nan)), first, np.nan)
    z = z * np.nanmedian(known / z)
    where = (1 / first[pane] - 1 / z[pane]) / (1 / first[pane] - 1 / last[pane])
    return float((where > 0.5).mean()), float(np.nanmedian(np.abs(z / known - 1)))


def photos(path, finders, step=5):
    """Overlap of the glass found with what people marked, the mean over photos and over all their points, and the share of points wrongly marked. Every fifth photo is enough for that."""
    import pyarrow.parquet

    counts, number = {name: [] for name in finders}, 0
    for batch in pyarrow.parquet.ParquetFile(path).iter_batches(20, columns=["image", "mask"]):
        for row in batch.to_pylist():
            number += 1
            if number % step:
                continue
            photo, true = (Image.open(io.BytesIO(row[key]["bytes"])) for key in ("image", "mask"))
            photo, true = photo.convert("RGB"), np.asarray(true.convert("L")) > 127
            for name, find in finders.items():
                found = find(photo, true.shape)
                counts[name].append([(found & true).sum(), (found | true).sum(), (found & ~true).sum(), (~true).sum()])
    result = {}
    for name, rows in counts.items():
        both, either, wrong, clear = np.array(rows, float).T
        result[name] = {"photos": len(rows), "overlap": round((both / np.maximum(either, 1)).mean(), 3), "overlap of all points": round(both.sum() / either.sum(), 3), "wrongly marked": round(wrong.sum() / clear.sum(), 3)}
    return result


def main():
    root, out, target, *others = map(pathlib.Path, sys.argv[1:])
    own = {"the app": glass.Finder().look, **{path.stem: glass.Finder(path).look for path in others}}
    finders = {**own, "CLIPSeg": clipseg()}
    rows = {"as the model says": [], "told where the glass is": [], **{f"glass found by {name}": [] for name in finders}}
    overlaps = {name: [] for name in finders}
    for number, (key, photo, first, last) in enumerate(together.read_glass(root / "glass" / "validation-0.parquet", bench.GLASS)):
        if number % 2 == 0:
            continue
        path = out / "metric3d" / "glass" / f"{key}.npz"
        pane = (first > 0) & (last > first * (1 + BEHIND))
        clear = (first > 0) & (np.abs(last / np.maximum(first, 1e-6) - 1) < 0.01)
        if not path.exists() or pane.sum() < 500 or clear.sum() < 5000:
            continue
        z = data.fit(np.load(path)["z"], first.shape)
        rows["as the model says"].append(seen_through(z, first, last, pane))
        rows["told where the glass is"].append(seen_through(glass.put_back(z, pane), first, last, pane))
        for name, find in finders.items():
            found = find(photo, first.shape)
            overlaps[name].append((found & pane).sum() / (found | pane).sum())
            rows[f"glass found by {name}"].append(seen_through(glass.put_back(z, found), first, last, pane))
    rng, result = np.random.default_rng(0), {"pictures": len(rows["as the model says"])}
    for name, values in rows.items():
        through, elsewhere = np.array(values).T
        again = [through[rng.integers(0, len(through), len(through))].mean() for _ in range(1000)]
        result[name] = {"points seen through": bench.with_range(through.mean(), again), "distance error elsewhere": round(float(np.median(elsewhere)), 4)}
    for name, values in overlaps.items():
        result[f"glass found by {name}"]["overlap"] = round(float(np.mean(values)), 3)
    if (root / "glass" / "gsd-test.parquet").exists():
        result["real photos"] = photos(root / "glass" / "gsd-test.parquet", own)
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
