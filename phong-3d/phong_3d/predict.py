"""Runs depth models over the photos once and keeps what they say, so that measuring can be repeated in a minute.

    python -m phong_3d.predict app DATA OUT        the model of the Độ Sâu app, through the app's own code
    python -m phong_3d.predict da2-metric DATA OUT Depth Anything V2 Metric Indoor Small, Apache 2.0
    python -m phong_3d.predict metric3d DATA OUT   Metric3D v2 Small, BSD 2-Clause. It is told the true focal length
    python -m phong_3d.predict large-base DATA OUT The large one of Metric3D, named as in unpack.py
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


TRAINED = 616, 1064  # height and width of the pictures Metric3D was trained on


def ask_metric3d(net, photo, focal, frame=TRAINED, flip=False, half=False):
    """What a Metric3D ONNX file says about a photo (an array of 0 to 255) of a camera with this focal length in heights: metres, and for each
    point the direction its surface faces (right, down, away from the camera). `frame`: the picture it gets, filled up with the mean colour. `half`: for files with numbers of 16 bits."""
    import cv2

    mean = np.array([123.675, 116.28, 103.53], np.float32)  # only for the frame: these files take 0 to 255 and do the rest inside
    high, wide = frame
    photo = photo[:, ::-1] if flip else photo
    scale = min(high / photo.shape[0], wide / photo.shape[1])
    size = round(photo.shape[1] * scale), round(photo.shape[0] * scale)
    filled = np.broadcast_to(mean, (high, wide, 3)).copy()
    top, left = (high - size[1]) // 2, (wide - size[0]) // 2
    filled[top : top + size[1], left : left + size[0]] = cv2.resize(photo, size, interpolation=cv2.INTER_LINEAR)
    said = dict(zip((o.name for o in net.get_outputs()), net.run(None, {net.get_inputs()[0].name: filled.transpose(2, 0, 1)[None].astype(np.float16 if half else np.float32)})))
    out, faces = said["predicted_depth"].squeeze().astype(np.float32), said["predicted_normal"].squeeze().transpose(1, 2, 0).astype(np.float32)
    part = np.s_[top * out.shape[0] // high : (top + size[1]) * out.shape[0] // high, left * out.shape[1] // wide : (left + size[0]) * out.shape[1] // wide]
    out, faces = out[part] * focal * size[1] / 1000, faces[part]  # it answers for a camera with a focal length of 1000 pixels
    return (out[:, ::-1], faces[:, ::-1] * np.array([-1, 1, 1], np.float32)) if flip else (out, faces)


def snug(width, height, area=TRAINED[0] * TRAINED[1]):
    """A frame of the photo's own shape with as many points as the one it was trained on. Its sides are multiples of 28, as the network cuts them."""
    side = (area * height / width) ** 0.5
    return max(28, round(side / 28) * 28), max(28, round(area / side / 28) * 28)


def metric3d(size="small"):
    import onnxruntime
    from huggingface_hub import hf_hub_download

    net = onnxruntime.InferenceSession(hf_hub_download(f"onnx-community/metric3d-vit-{size}", "onnx/model.onnx"), providers=["CPUExecutionProvider"])
    return lambda room: {"z": ask_metric3d(net, np.asarray(room.photo), room.focal[1])[0]}


def moge2():
    import torch
    from moge.model.v2 import MoGeModel

    net = MoGeModel.from_pretrained("microsoft/moge-2-vits-normal").eval()

    def run(room):
        photo = torch.from_numpy(np.asarray(data.Image.Image.copy(room.photo)).copy()).permute(2, 0, 1).float() / 255
        out = net.infer(photo, apply_mask=False, use_fp16=False)
        return {"z": out["depth"].numpy(), "focal": out["intrinsics"].numpy()[1, 1]}

    return run


MODELS = {"app": app, "da2-metric": da2_metric, "metric3d": metric3d, "large-base": functools.partial(metric3d, "large"), "moge2": moge2}


def photos(root, most, glass, tablet=()):
    """Source and name of each photo, and a function that reads it."""
    if tablet:
        for folder, source, scene in data.find_tablet_rooms(root, tablet):
            yield source, data.answer("", "", folder, source).stem, functools.partial(data.read_room, folder, source, scene)
        return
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
    ask.add_argument("--tablet", nargs="+", default=(), choices=("tablet-test", "tablet-tune", "walk-test", "walk-tune"), help="photos from tablet.py instead")
    ask.add_argument("--part", default="0/1", help="0/2 and 1/2 are the two halves, to run them side by side")
    given = ask.parse_args()
    index, parts = map(int, given.part.split("/"))
    run, began, done = MODELS[given.model](), time.time(), 0
    for source, name, read in list(photos(given.data, given.most, given.glass, given.tablet))[index::parts]:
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
