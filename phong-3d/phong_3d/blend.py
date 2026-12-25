"""Several models together: `python -m phong_3d.blend OUT NAME SIZE OTHER... --data DATA --photos tune tablet-tune` keeps the middle way as OUT/NAME/.

SIZE and OTHER are folders in OUT with answers from predict.py, unpack.py or `da3-onnx` below. SIZE says how large the room is. The app does the same
with `mean` in metric.py. Then steps.py measures NAME like any single model.

    python -m phong_3d.blend OUT da3-onnx FILE.onnx --data DATA --photos t6 tablet-test

asks the file of Depth Anything 3 that the app fetches, with the app's own code; about 4 seconds a photo."""
import argparse
import pathlib

import numpy as np
from do_sau import metric

from . import data, steps


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("out", type=pathlib.Path)
    ask.add_argument("name")
    ask.add_argument("models", nargs="+")
    ask.add_argument("--data", type=pathlib.Path, required=True)
    ask.add_argument("--photos", nargs="+", default=["tune", "tablet-tune"])
    given = ask.parse_args()
    network = metric.DepthAnything3(given.models[0]) if given.models[0].endswith(".onnx") else None
    for which in given.photos:
        for folder, source, scene in steps.photos(given.data, which):
            target = pathlib.Path(data.answer(given.out, given.name, folder, source))
            if target.exists():
                continue
            if network:
                shot = data.read_room(folder, source, scene)
                z = network.look(shot.photo) * shot.focal[1]
            else:
                z = metric.mean([np.load(data.answer(given.out, model, folder, source))["z"].astype(np.float32) for model in given.models])
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, z=z.astype(np.float16))


if __name__ == "__main__":
    main()
