"""Score the app's own code on DA-2K, the photos the authors of Depth Anything V2 use: which of two marked points is nearer?

    python tests/score_da2k.py <the unpacked DA-2K folder> [nhanh|vua|ky] [only every n-th photo]

Get DA-2K.zip from https://huggingface.co/datasets/depth-anything/DA-2K. Its photos don't belong in this repository.
Published for this model (Small): 95.3 % (arXiv 2406.09414, table 3)."""
import collections
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from do_sau import imaging, model


def main(folder, detail="vua", every=1):
    folder = Path(folder)
    net = model.DepthModel(model.fetch())
    right, pairs_of = collections.Counter(), collections.Counter()
    for name, pairs in list(json.loads((folder / "annotations.json").read_text()).items())[:: int(every)]:
        if not (folder / name).exists():
            print("missing:", name)
            continue
        photo, _ = imaging.open_photo((folder / name).read_bytes())
        raw, _ = net.predict(photo, detail)
        depth = cv2.resize(imaging.normalise(raw), photo.size, interpolation=cv2.INTER_CUBIC)
        height, width = cv2.imread(str(folder / name)).shape[:2]  # the points are given in the file's own size
        for pair in pairs:
            first, second = (depth[min(y * photo.height // height, photo.height - 1), min(x * photo.width // width, photo.width - 1)]
                             for y, x in (pair["point1"], pair["point2"]))
            kind = name.split("/")[1]
            pairs_of[kind] += 1
            right[kind] += (first > second) == (pair["closer_point"] == "point1")
    for kind in sorted(pairs_of):
        print(f"{kind:12} {right[kind] / pairs_of[kind]:6.1%} of {pairs_of[kind]}")
    print(f"{'all':12} {right.total() / pairs_of.total():6.1%} of {pairs_of.total()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
