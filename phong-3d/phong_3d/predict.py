"""Runs depth models over the photos once and keeps what they say, so that measuring can be repeated in a minute.

    python -m phong_3d.predict app DATA OUT        the model of the Độ Sâu app, through the app's own code
    python -m phong_3d.predict da2-metric DATA OUT Depth Anything V2 Metric Indoor Small, Apache 2.0
    python -m phong_3d.predict metric3d DATA OUT   Metric3D v2 Small, BSD 2-Clause. It is told the true focal length
    python -m phong_3d.predict moge2 DATA OUT      MoGe-2 Small. Its weights may not be used commercially (CC BY-NC-SA 4.0)

The last three need torch, transformers, onnxruntime or the code of github.com/microsoft/MoGe; the app's model only needs what the app needs."""
import argparse
import functools
import pathlib
import sys
import time

import numpy as np

from . import data

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "do-sau"))


def app():
    from do_sau import model

    net = model.DepthModel(model.fetch())
    return lambda room: {"raw": net.predict(room.photo, "vua")[0]}


def da2_metric():
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    ready, net = AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).eval()

    def run(room):
        with torch.inference_mode():
            return {"z": net(**ready(images=room.photo, return_tensors="pt")).predicted_depth[0].numpy()}

    return run


def metric3d():
    import cv2
    import onnxruntime
    from huggingface_hub import hf_hub_download

    net = onnxruntime.InferenceSession(hf_hub_download("onnx-community/metric3d-vit-small", "onnx/model.onnx"), providers=["CPUExecutionProvider"])
    mean = np.array([123.675, 116.28, 103.53], np.float32)  # only for the frame: this file takes 0 to 255 and does the rest inside
    high, wide = 616, 1064  # the size it was trained on; the rest of the frame is filled with the mean colour

    def run(room):
        photo = np.asarray(room.photo)
        scale = min(high / photo.shape[0], wide / photo.shape[1])
        size = round(photo.shape[1] * scale), round(photo.shape[0] * scale)
        frame = np.broadcast_to(mean, (high, wide, 3)).copy()
        top, left = (high - size[1]) // 2, (wide - size[0]) // 2
        frame[top : top + size[1], left : left + size[0]] = cv2.resize(photo, size, interpolation=cv2.INTER_LINEAR)
        out = net.run(None, {net.get_inputs()[0].name: frame.transpose(2, 0, 1)[None]})[0].squeeze()
        part = np.s_[top * out.shape[0] // high : (top + size[1]) * out.shape[0] // high, left * out.shape[1] // wide : (left + size[0]) * out.shape[1] // wide]
        return {"z": out[part] * room.focal[1] * size[1] / 1000}  # it answers for a camera with a focal length of 1000 pixels

    return run


def moge2():
    import torch
    from moge.model.v2 import MoGeModel

    net = MoGeModel.from_pretrained("microsoft/moge-2-vits-normal").eval()

    def run(room):
        photo = torch.from_numpy(np.asarray(data.Image.Image.copy(room.photo)).copy()).permute(2, 0, 1).float() / 255
        out = net.infer(photo, apply_mask=False, use_fp16=False)
        return {"z": out["depth"].numpy(), "focal": out["intrinsics"].numpy()[1, 1]}

    return run


MODELS = {"app": app, "da2-metric": da2_metric, "metric3d": metric3d, "moge2": moge2}


def photos(root, most, glass):
    """Source and name of each photo, and a function that reads it."""
    if not glass:
        for folder, source, scene in data.find_rooms(root, most):
            yield source, folder.name, functools.partial(data.read_room, folder, source, scene)
        return
    from . import bench, together

    for key, photo, first, _ in together.read_glass(root / "glass" / "validation-0.parquet", bench.GLASS):
        # The set doesn't tell the camera. Only Metric3D asks for it, and glass is judged after the best scale, so any will do.
        yield "glass", key, functools.partial(data.Room, "glass", key, key, photo, first, (1.0, 1.0), (0.5, 0.5))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("model", choices=MODELS)
    ask.add_argument("data", type=pathlib.Path)
    ask.add_argument("out", type=pathlib.Path)
    ask.add_argument("--most", type=int, default=150, help="photos of each source")
    ask.add_argument("--glass", action="store_true", help="the made-up rooms with glass instead")
    ask.add_argument("--part", default="0/1", help="0/2 and 1/2 are the two halves, to run them side by side")
    given = ask.parse_args()
    index, parts = map(int, given.part.split("/"))
    run, began, done = MODELS[given.model](), time.time(), 0
    for source, name, read in list(photos(given.data, given.most, given.glass))[index::parts]:
        target = given.out / given.model / source / f"{name}.npz"
        if target.exists():
            continue
        answer = run(read())
        if "z" in answer and max(answer["z"].shape) > data.WIDTH:
            height, width = answer["z"].shape
            answer["z"] = data.fit(answer["z"], (round(height * data.WIDTH / max(height, width)), round(width * data.WIDTH / max(height, width))))
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **{key: np.asarray(value, np.float32) for key, value in answer.items()})
        done += 1
        if done % 50 == 0:
            print(done, f"{(time.time() - began) / done:.1f} s each", flush=True)
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
