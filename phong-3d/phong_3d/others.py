"""Other open models that tell depth or the lens from one photo, asked with the code of their authors, in PyTorch.

`load(name, device)` gives a function: photo (height x width x 3, 0 to 255) and the true focal length in heights (down) -> {"z": depth, "focal": what the model
itself takes the lens for}. Either can be missing. Depth is in metres only where the model promises that. Models that take several photos of a room
have `.together(photos)`: for each photo also how its camera stood (turn, shift: room to camera, in the unit of z). The code is expected on the path:

    da3-*         github.com/ByteDance-Seed/Depth-Anything-3     Apache 2.0 (mono, metric, base, small); weights of large CC BY-NC 4.0
    moge2, moge3  github.com/microsoft/MoGe                      code MIT, weights CC BY-NC-SA 4.0
    map-anything  github.com/facebookresearch/map-anything       Apache 2.0 (the "apache" weights)
    pi3           github.com/yyfz/Pi3                            code BSD 3-Clause, weights CC BY-NC 4.0
    anycalib      github.com/javrtg/AnyCalib                     Apache 2.0
    geocalib      github.com/cvg/GeoCalib                        code Apache 2.0, weights CC BY 4.0

`python -m phong_3d.others NAME DATA NAME.zip --sets bench tablet-test` asks one of them about all those photos, see unpack.py for the file."""
import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import pathlib
import time
import zipfile

import cv2
import numpy as np
import torch

from . import data
from .unpack import pack

if not hasattr(torch.jit, "script"):  # gone from the newest PyTorch, but some of the code still names it
    torch.jit.script = lambda function: function
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def sized(photo, longest=None, area=None, step=14):
    """The photo with sides that are multiples of `step`, near this long side or this number of points."""
    height, width = photo.shape[:2]
    scale = longest / max(height, width) if longest else math.sqrt(area / (height * width))
    size = [max(step, round(side * scale / step) * step) for side in (width, height)]
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def tensor(photo, normal=True):
    values = torch.from_numpy(np.array(photo)).permute(2, 0, 1).float() / 255
    return (values - MEAN) / STD if normal else values


def faster(device):
    return torch.autocast("cuda", torch.float16) if device.startswith("cuda") else contextlib.nullcontext()


def da3(name, longest, device):
    from safetensors.torch import load_file
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from huggingface_hub import hf_hub_download

    preset, repo = {
        "mono": ("da3mono-large", "DA3MONO-LARGE"),
        "metric": ("da3metric-large", "DA3METRIC-LARGE"),
        "large": ("da3-large", "DA3-LARGE-1.1"),
        "base": ("da3-base", "DA3-BASE"),
        "small": ("da3-small", "DA3-SMALL"),
    }[name]
    net = create_object(load_config(MODEL_REGISTRY[preset]))
    weights = {key.removeprefix("model."): value for key, value in load_file(hf_hub_download(f"depth-anything/{repo}", "model.safetensors")).items()}
    lost = net.load_state_dict(weights, strict=False)
    lacking = [key for key in lost.missing_keys if "output_conv2_aux" not in key]  # the file leaves out layers that are never asked
    if lacking:
        raise ValueError(f"{repo}: {lacking[:5]} missing")
    net = net.to(device).eval()

    def ask(photo, focal):
        x = tensor(sized(photo, longest)).to(device)
        with torch.inference_mode(), faster(device):
            said = net(x[None, None])
        z = said["depth"].float().reshape(x.shape[-2:]).cpu().numpy()
        if name == "metric":
            z = z * focal * x.shape[-2] / 300
        answer = {"z": z}
        if "intrinsics" in said:
            answer["focal"] = float(said["intrinsics"].float().reshape(3, 3)[1, 1]) / x.shape[-2]
        return answer

    def together(photos):
        x = torch.stack([tensor(sized(photo, longest)) for photo in photos]).to(device)
        with torch.inference_mode(), faster(device):
            said = net(x[None])
        camera, lens = said["extrinsics"].double()[0].cpu().numpy(), said["intrinsics"].double()[0].cpu().numpy()
        return [{"z": z, "turn": c[:3, :3], "shift": c[:3, 3], "focal": f[1, 1] / x.shape[-2]} for z, c, f in zip(said["depth"].float()[0].cpu().numpy(), camera, lens)]

    ask.together = together
    return ask


def moge(version, device):
    import importlib
    import sys
    from unittest import mock

    if version == 3:  # its last step sharpens details with a library that has to be built for the graphics card; the shape of the room comes before that
        sys.modules.update({name: mock.MagicMock() for name in ("flex_gemm", "flex_gemm.nn", "flex_gemm.ops") if name not in sys.modules})
    net = importlib.import_module(f"moge.model.v{version}").MoGeModel.from_pretrained(f"microsoft/moge-{version}-vitl" + ("-normal" if version == 2 else "")).to(device).eval()

    def ask(photo, focal):
        photo = sized(photo, max(photo.shape[:2]) if max(photo.shape[:2]) < 1024 else 1024, step=2)
        x = tensor(photo, False).to(device)
        height, width = photo.shape[:2]
        more = {"use_fp16": device.startswith("cuda"), "apply_mask": False, **({"refine_steps": 0} if version == 3 else {})}
        with torch.inference_mode():
            told = net.infer(x, fov_x=math.degrees(2 * math.atan(width / height / 2 / focal)), **more)
            alone = net.infer(x, **more)
        return {"z": told["depth"].float().cpu().numpy(), "z-alone": alone["depth"].float().cpu().numpy(), "focal": float(alone["intrinsics"][1, 1])}

    return ask


def map_anything(device):
    from mapanything.models import MapAnything

    net = MapAnything.from_pretrained("facebook/map-anything-apache-v1").to(device).eval()

    def ask(photo, focal):
        photo = sized(photo, area=518 * 392)
        height, width = photo.shape[:2]
        lens = torch.tensor([[focal * height, 0, width / 2], [0, focal * height, height / 2], [0, 0, 1]], dtype=torch.float32)
        view = {"img": tensor(photo)[None].to(device), "data_norm_type": ["dinov2"]}
        answers = []
        for more in ({"intrinsics": lens[None].to(device)}, {}):
            with torch.inference_mode():
                answers.append(net.infer([{**view, **more}], use_amp=device.startswith("cuda"), amp_dtype="fp16", apply_mask=False, mask_edges=False)[0])
        told, alone = answers
        return {"z": told["depth_z"][0, ..., 0].float().cpu().numpy(), "z-alone": alone["depth_z"][0, ..., 0].float().cpu().numpy(), "focal": float(alone["intrinsics"][0, 1, 1]) / height}

    return ask


def pi3(device):
    from pi3.models.pi3 import Pi3

    net = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()

    def ask(photo, focal):
        (said,) = together([photo])
        return {"z": said["z"], "focal": said["focal"]}

    def together(photos):
        x = torch.stack([tensor(sized(photo, area=255000), False) for photo in photos]).to(device)
        with torch.inference_mode(), faster(device):
            said = net(x[None])
        camera = np.linalg.inv(said["camera_poses"].double()[0].cpu().numpy())
        return [{"z": p[..., 2], "turn": c[:3, :3], "shift": c[:3, 3], "focal": opening(p)} for p, c in zip(said["local_points"].float()[0].cpu().numpy(), camera)]

    def opening(p):
        height, width = p.shape[:2]
        down = ((np.arange(height) + 0.5) / height - 0.5)[:, None]
        across = (((np.arange(width) + 0.5) / width - 0.5) * width / height)[None]
        place = np.stack([p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]])
        view = np.stack(np.broadcast_arrays(across, down))
        return float(np.median(np.abs(view)[np.abs(view) > 0.1] / np.maximum(np.abs(place)[np.abs(view) > 0.1], 1e-6)))

    ask.together = together
    return ask


def anycalib(device):
    from anycalib import AnyCalib

    net = AnyCalib(model_id="anycalib_pinhole").to(device).eval()

    def ask(photo, focal):
        height = photo.shape[0]
        with torch.inference_mode():
            return {"focal": float(net.predict(tensor(photo, False).to(device), cam_id="simple_pinhole")["intrinsics"][0]) / height}

    return ask


def geocalib(device):
    from geocalib import GeoCalib

    net = GeoCalib().to(device)

    def ask(photo, focal):
        with torch.inference_mode():
            said = net.calibrate(tensor(photo, False).to(device))
        return {"focal": float(said["camera"].f[0, 1]) / photo.shape[0], "gravity": said["gravity"].vec3d[0].cpu().numpy()}

    return ask


MODELS = {
    "da3-mono": lambda device: da3("mono", 504, device),
    "da3-mono-756": lambda device: da3("mono", 756, device),
    "da3-mono-1008": lambda device: da3("mono", 1008, device),
    "da3-metric": lambda device: da3("metric", 504, device),
    "da3-metric-756": lambda device: da3("metric", 756, device),
    "da3-metric-1008": lambda device: da3("metric", 1008, device),
    "da3-large": lambda device: da3("large", 504, device),
    "da3-large-756": lambda device: da3("large", 756, device),
    "da3-base": lambda device: da3("base", 504, device),
    "da3-small": lambda device: da3("small", 504, device),
    "moge2": lambda device: moge(2, device),
    "moge3": lambda device: moge(3, device),
    "map-anything": map_anything,
    "pi3": pi3,
    "anycalib": anycalib,
    "geocalib": geocalib,
}


def load(name, device="cpu"):
    return MODELS[name](device)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("model", choices=MODELS)
    ask.add_argument("data", type=pathlib.Path)
    ask.add_argument("target", type=pathlib.Path)
    ask.add_argument("--sets", nargs="+", default=["bench"], help="bench, and names of folders with photos from tablet.py")
    ask.add_argument("--together", nargs="*", default=(), help="folders whose photos of one room are also shown together")
    ask.add_argument("--device", default="cpu")
    ask.add_argument("--few", action="store_true", help="only a handful, to try it")
    given = ask.parse_args()
    began, look = time.time(), load(given.model, given.device)
    jobs = data.find_rooms(given.data, 150) if "bench" in given.sets else []
    jobs += data.find_tablet_rooms(given.data, [name for name in given.sets if name != "bench"])
    rooms, lenses = {}, {}
    for job in data.find_tablet_rooms(given.data, [name for name in given.together if name != "ETH3D"]):
        rooms.setdefault(job[2], []).append(job)
    rooms = {scene: some for scene, some in rooms.items() if len(some) > 1}
    if "ETH3D" in given.together:  # no video frames of a tablet, so these are photos that no model here has learnt from
        from .rooms import groups

        rooms |= {f"ETH3D {k}": some for k, some in enumerate(groups(given.data, "ETH3D"))}
    if given.few:
        jobs, rooms = jobs[:: max(1, len(jobs) // 6)][:6], dict(list(rooms.items())[:1])

    def write(archive, folder, source, prefix, answer):
        label = f"{prefix}{source}/{data.answer('', '', folder, source).stem}"
        depths = [key for key in answer if key.startswith("z")]
        if any(not np.isfinite(answer[key]).all() for key in depths):
            print(given.model, label, "has points that are not a number", flush=True)
        some = {key: pack(np.nan_to_num(answer[key])) if key in depths else np.asarray(answer[key]) for key in answer if key != "focal"}
        if some:
            packed = io.BytesIO()
            np.savez_compressed(packed, **some)
            archive.writestr(f"{label}.npz", packed.getvalue())
        if "focal" in answer:
            lenses[label] = round(float(answer["focal"]), 5)

    with zipfile.ZipFile(given.target, "w") as archive, concurrent.futures.ThreadPoolExecutor(2) as readers:
        started, ahead = time.time(), [readers.submit(data.read_room, *job) for job in jobs[:4]]
        for number, (folder, source, _) in enumerate(jobs):
            room = ahead.pop(0).result()
            if number + 4 < len(jobs):
                ahead.append(readers.submit(data.read_room, *jobs[number + 4]))
            write(archive, folder, source, "", look(np.asarray(room.photo), room.focal[1]))
        single = (time.time() - started) / max(1, len(jobs))
        for some in rooms.values():
            answers = look.together([np.asarray(data.read_room(*job).photo) for job in some])
            for (folder, source, _), answer in zip(some, answers):
                write(archive, folder, source, "together/", answer)
        archive.writestr("lenses.json", json.dumps(lenses))
    print(given.model, f"{len(jobs)} photos, {single:.2f} s each; {time.time() - began:.0f} s in all", flush=True)


if __name__ == "__main__":
    main()
