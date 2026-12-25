"""Teaches a small network to mark glass in photos of rooms. Runs in a kernel, see kernel/glass_train.py; needs torch and timm.

    python -m phong_3d.glass_train gather FOLDER --shards 24        fetches the pictures and keeps them small
    python -m phong_3d.glass_train learn FOLDER made OUT.onnx       from rooms made by computer alone (LayeredDepth-Syn, BSD 3-Clause)
    python -m phong_3d.glass_train learn FOLDER made+photos OUT.onnx  and from photos marked by people (GSD CC BY-NC 4.0, GSD-S non-commercial)
    python -m phong_3d.glass_train shrink OUT.onnx kinh.onnx        half the size, for the app; needs onnx

What it is measured on while it learns are pictures that neither the learning nor the final test sees."""
import argparse
import concurrent.futures
import io
import math
import pathlib
import time

import cv2
import numpy as np
from PIL import Image

SIDE = 512  # pictures are kept in a square of this size, the photo at the top left, the rest marked as unknown
CROP = 448  # the network sees this much of it while it learns
UNKNOWN = 255
BEHIND = 0.15  # a pane counts when what is behind it is this much farther, as in glass_check.py
HUB = "https://huggingface.co/datasets/{}/resolve/{}/data/{}"
MADE = "princeton-vl/LayeredDepth-Syn", "78fd900929879332e60d7190d9bd423b8432669b"
MARKED = {
    "gsd": ("garrying/GSD", "f8897574bbc2632a440efa1de021fd2b02f89f51", ["train-00000-of-00001.parquet"]),
    "gsd-s": ("garrying/GSD-S", "2912aa98108efda1ba67268152db11b8034be9a0", ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]),
    "gsd-extra": ("garrying/GSD", "f8897574bbc2632a440efa1de021fd2b02f89f51", ["extra-00000-of-00001.parquet"]),
}
CHOICE = ("made-choice", "gsd-extra")  # never learnt from


def small(image, mask):
    """Both at SIDE along the long side, in the corner of a square."""
    scale = SIDE / max(image.shape[:2])
    size = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
    picture, marks = np.zeros((SIDE, SIDE, 3), np.uint8), np.full((SIDE, SIDE), UNKNOWN, np.uint8)
    picture[: size[1], : size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    marks[: size[1], : size[0]] = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return picture, marks


def picture_of(cell):
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])))


def made(row):
    """A pane is where the first surface has something clearly farther behind it. Unknown where there is something just a little farther."""
    layers = [picture_of(row[f"depth_{k}.png"]).astype(np.float32)[::2, ::2] / 1000 for k in range(1, 9)]
    first, last = layers[0], layers[0].copy()
    for layer in layers[1:]:
        last = np.where((layer > 0) & (layer < 60), layer, last)
    mask = (last > first * (1 + BEHIND)).astype(np.uint8)
    mask[(first <= 0) | ((last > first * 1.01) & (mask == 0))] = UNKNOWN
    image = np.asarray(Image.open(io.BytesIO(row["image.png"]["bytes"])).convert("RGB"))
    return small(image, cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST))


def marked(row):
    image = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))
    mask = np.asarray(Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L"))
    return small(image, (cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8))


def shard(job):
    """One file of the hub, small. The file itself is thrown away again."""
    import urllib.request

    import pyarrow.parquet

    repo, revision, name, how = job
    data = io.BytesIO(urllib.request.urlopen(HUB.format(repo, revision, name)).read())
    rows = (row for batch in pyarrow.parquet.ParquetFile(data).iter_batches(10) for row in batch.to_pylist())
    pairs = [{"made": made, "marked": marked}[how](row) for row in rows]
    return np.stack([picture for picture, _ in pairs]), np.stack([marks for _, marks in pairs])


def gather(folder, shards, few):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = {"made": [(*MADE, f"train-{i:05}-of-00056.parquet", "made") for i in range(1 if few else shards)], "made-choice": [(*MADE, "validation-00001-of-00002.parquet", "made")]}
    jobs |= {name: [(repo, revision, file, "marked") for file in files] for name, (repo, revision, files) in MARKED.items()}
    with concurrent.futures.ProcessPoolExecutor() as pool:
        for name, some in jobs.items():
            started = time.time()
            parts = list(pool.map(shard, some))
            for what, k in (("pictures", 0), ("marks", 1)):
                np.save(folder / f"{name}-{what}.npy", np.concatenate([part[k] for part in parts]))
            print(name, sum(len(part[0]) for part in parts), f"{time.time() - started:.0f} s", flush=True)


def network():
    import timm
    import torch
    from torch import nn
    from torch.nn import functional as F

    def block(before, after, size=3):
        return nn.Sequential(nn.Conv2d(before, after, size, padding=size // 2, bias=False), nn.BatchNorm2d(after), nn.ReLU(inplace=True))

    class Finder(nn.Module):
        """MobileNetV4 (Apache 2.0, learnt on ImageNet), and a decoder that goes back up to a quarter of the size."""

        def __init__(self, width=96):
            super().__init__()
            self.trunk = timm.create_model("mobilenetv4_conv_medium.e500_r256_in1k", pretrained=True, features_only=True)
            _, *sizes, last = self.trunk.feature_info.channels()
            self.whole = block(last, width, 1)
            self.top = block(last + width, width, 1)
            self.sides = nn.ModuleList(nn.Conv2d(size, width, 1) for size in sizes)
            self.mix = nn.ModuleList(block(width, width) for _ in sizes)
            self.out = nn.Sequential(block(width * 2, width), nn.Conv2d(width, 1, 1))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
            self.register_buffer("spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

        def forward(self, x):
            """`x`: 0 to 255, sides that 32 divides. Out come logits at a quarter of the size."""
            _, *sides, last = self.trunk((x - self.mean) / self.spread)
            whole = self.whole(last.mean((2, 3), keepdim=True)).expand(-1, -1, last.shape[2], last.shape[3])
            up = lambda y, like: F.interpolate(y, size=like.shape[2:], mode="bilinear", align_corners=False)
            y = deep = self.top(torch.cat([last, whole], 1))
            for side, narrow, mix in zip(reversed(sides), reversed(self.sides), reversed(self.mix)):
                y = mix(up(y, side) + narrow(side))
            return self.out(torch.cat([y, up(deep, y)], 1))

    return Finder()


def changed(pictures, marks, torch, F):
    """Other cuts, sizes, tilts, sides, light and sharpness of the same pictures, on the graphics chip."""
    count, device = len(pictures), pictures.device
    random = lambda low, high: torch.rand(count, device=device) * (high - low) + low
    zoom, tilt, flip = torch.exp(random(math.log(0.45), math.log(1.15))), random(-0.12, 0.12), (torch.rand(count, device=device) < 0.5).float() * 2 - 1
    stretch = torch.exp(random(-0.15, 0.15))
    known = (marks != UNKNOWN).float()
    wide, high = known.amax(1).mean(1), known.amax(2).mean(1)  # of the square, taken up by the photo
    inside = lambda part: (random(0, 1) * 2 - 1) * (part - zoom).clamp(min=0) + part - 1
    turn = torch.stack([torch.stack([flip * zoom * torch.cos(tilt) * stretch, -zoom * torch.sin(tilt), inside(wide)], 1), torch.stack([flip * zoom * torch.sin(tilt), zoom * torch.cos(tilt) / stretch, inside(high)], 1)], 1)
    grid = F.affine_grid(turn, (count, 3, CROP, CROP), align_corners=False)
    x = F.grid_sample(pictures.permute(0, 3, 1, 2).float(), grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(marks[:, None].float() + 1, grid, mode="nearest", align_corners=False)[:, 0] - 1  # -1 outside the square
    y = torch.where((y < 0) | (y > 1), torch.full_like(y, UNKNOWN), y)
    colour = lambda low, high: torch.exp(random(low, high)).view(-1, 1, 1, 1)
    x = 255 * (x / 255).clamp(1e-4) ** colour(-0.4, 0.4)
    x = x * colour(-0.3, 0.3) * torch.exp(torch.rand(count, 3, 1, 1, device=device) * 0.3 - 0.15)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * colour(-0.8, 0.3)
    if torch.rand(()) < 0.3:
        x = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="area"), size=(CROP, CROP), mode="bilinear", align_corners=False)
    return (x + torch.randn_like(x) * random(0, 8).view(-1, 1, 1, 1)).clamp(0, 255), y


def judge(net, folder, device, torch, F, sure=0.5):
    """Overlap of the glass found with the true glass over all points, and the share of points wrongly marked, for each choice set."""
    result = {}
    for name in CHOICE:
        pictures, marks = (np.load(folder / f"{name}-{what}.npy", mmap_mode="r") for what in ("pictures", "marks"))
        both = either = wrong = clear = 0
        for start in range(0, len(pictures), 32):
            x = torch.from_numpy(pictures[start : start + 32].copy()).to(device).permute(0, 3, 1, 2).float()
            y = torch.from_numpy(marks[start : start + 32].copy()).to(device)
            with torch.inference_mode(), torch.autocast(device, torch.float16, enabled=device == "cuda"):
                said = F.interpolate(net(x).float(), size=y.shape[1:], mode="bilinear", align_corners=False)[:, 0].sigmoid() > sure
            known, true = y != UNKNOWN, y == 1
            both, either = both + int((said & true).sum()), either + int(((said | true) & known).sum())
            wrong, clear = wrong + int((said & known & ~true).sum()), clear + int((known & ~true).sum())
        result[name] = {"overlap": round(both / max(1, either), 3), "wrongly marked": round(wrong / max(1, clear), 3)}
    return result


def learn(folder, kind, target, minutes, batch, device):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    names = {"made": ["made"], "photos": ["gsd", "gsd-s"], "made+photos": ["made", "gsd", "gsd-s"]}[kind]
    sets = [tuple(np.load(folder / f"{name}-{what}.npy", mmap_mode="r") for what in ("pictures", "marks")) for name in names]
    # Made pictures and photos take the same share of the time, however many there are.
    weight = {"made": 0.5, "gsd": 0.25, "gsd-s": 0.25}
    share = np.array([weight[name] for name in names]) / sum(weight[name] for name in names)
    net = network().to(device)
    steady = network().to(device).eval()  # the mean of the last weights, which is what is kept
    steady.load_state_dict(net.state_dict())
    slow, fast = list(net.trunk.parameters()), [p for name, p in net.named_parameters() if not name.startswith("trunk.")]
    learner = torch.optim.AdamW([{"params": slow, "lr": 3e-4}, {"params": fast, "lr": 1.5e-3}], weight_decay=0.03)
    highest, scaler = [group["lr"] for group in learner.param_groups], torch.amp.GradScaler(device, enabled=device == "cuda")
    started, step, said = time.time(), 0, time.time()
    while (passed := (time.time() - started) / 60 / minutes) < 1:
        rate = min(1, passed / 0.03) * (0.5 + 0.5 * math.cos(math.pi * passed)) + 0.01
        for group, high in zip(learner.param_groups, highest):
            group["lr"] = high * rate
        counts = rng.multinomial(batch, share)
        picked = [(pictures[some], marks[some]) for (pictures, marks), count in zip(sets, counts) if count for some in [np.sort(rng.choice(len(pictures), count, replace=False))]]
        x, y = (torch.from_numpy(np.concatenate([pair[k] for pair in picked])).to(device, non_blocking=True) for k in (0, 1))
        x, y = changed(x, y, torch, F)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            out = net(x)
        out = F.interpolate(out.float(), size=y.shape[1:], mode="bilinear", align_corners=False)[:, 0]
        known, true = (y != UNKNOWN).float(), (y == 1).float()
        points = (F.binary_cross_entropy_with_logits(out, true, reduction="none") * known).sum() / known.sum().clamp(min=1)
        p = out.sigmoid() * known
        dice = 1 - (2 * (p * true).sum((1, 2)) + 200) / (p.sum((1, 2)) + (true * known).sum((1, 2)) + 200)
        learner.zero_grad(set_to_none=True)
        scaler.scale(points + 0.5 * dice.mean()).backward()
        scaler.unscale_(learner)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        scaler.step(learner)
        scaler.update()
        step += 1
        keep = min(0.998, step / (step + 10))
        with torch.no_grad():
            for a, b in zip(steady.state_dict().values(), net.state_dict().values()):
                a.lerp_(b, 1 - keep) if a.dtype.is_floating_point else a.copy_(b)
        if time.time() - said > 60 * minutes / 8:
            said = time.time()
            print(kind, f"{passed:.0%}, step {step}, loss {points.item():.3f} + {dice.mean().item():.3f}", judge(steady, folder, device, torch, F), flush=True)
    print(kind, step, "steps", judge(steady, folder, device, torch, F), flush=True)
    steady = steady.cpu().float()
    axes = {"photo": {2: "height", 3: "width"}, "glass": {2: "high", 3: "wide"}}
    torch.onnx.export(steady, torch.zeros(1, 3, 384, 512), str(target), input_names=["photo"], output_names=["glass"], dynamic_axes=axes, opset_version=17, dynamo=False)
    print(kind, "kept", target.stat().st_size, "bytes", flush=True)


def shrink(source, target):
    """Keeps the numbers with 16 bits. The network turns them back into 32 when it is opened, so it runs as fast as before."""
    import onnx
    from onnx import numpy_helper

    network = onnx.load(source)
    graph, kept, back = network.graph, [], []
    for numbers in graph.initializer:
        values = numpy_helper.to_array(numbers)
        if values.dtype == np.float32 and values.size > 64:
            kept.append(numpy_helper.from_array(values.astype(np.float16), f"{numbers.name}_16"))
            back.append(onnx.helper.make_node("Cast", [f"{numbers.name}_16"], [numbers.name], to=onnx.TensorProto.FLOAT))
        else:
            kept.append(numbers)
    nodes = back + list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(nodes)
    onnx.checker.check_model(network)
    onnx.save(network, target)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ways = ask.add_subparsers(dest="way", required=True)
    one = ways.add_parser("gather")
    one.add_argument("folder", type=pathlib.Path)
    one.add_argument("--shards", type=int, default=24)
    one.add_argument("--few", action="store_true")
    two = ways.add_parser("learn")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("kind", choices=("made", "photos", "made+photos"))
    two.add_argument("target", type=pathlib.Path)
    two.add_argument("--minutes", type=float, default=40)
    two.add_argument("--batch", type=int, default=24)
    two.add_argument("--device", default="cuda")
    three = ways.add_parser("shrink")
    three.add_argument("source", type=pathlib.Path)
    three.add_argument("target", type=pathlib.Path)
    given = ask.parse_args()
    if given.way == "shrink":
        shrink(given.source, given.target)
    elif given.way == "gather":
        gather(given.folder, given.shards, given.few)
    else:
        learn(given.folder, given.kind, given.target, given.minutes, given.batch, given.device)


if __name__ == "__main__":
    main()
