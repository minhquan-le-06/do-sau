"""Trains do_sau/static/mep.onnx, the small network that finds the edges of things (see edges() in model.py).

It learns from photos with a hand-made matte: people (P3M-10k) and animals (AM-2k), both released under the MIT licence by
Jizhizi Li and others. The depth of each photo is made exactly as the app makes it, and only edges that this depth sees count.
The photos of P3M_500_NP, with which the app's edges are measured, are in another file and never seen here.

Needs a GPU, about 15 GB of downloads and torch, transformers, opencv, pyarrow, huggingface_hub, onnx and onnxscript:
    python tests/train_edges.py mep.onnx
    python tests/train_edges.py mep.onnx --try     a run of seconds, to see that everything works
"""
import io
import itertools
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from transformers import AutoModelForDepthEstimation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from do_sau import imaging, model  # noqa: E402

SOURCES = [("nobg/am2k-rgba", f"data/train-{i:05d}-of-00018.parquet") for i in range(18)]
SOURCES += [("nobg/P3M-10K", f"data/train-{i:05d}-of-00011.parquet") for i in range(8)]
CROP, PER_PHOTO, SEEN = 192, 4, 160  # points a side, crops of each photo, and the part of a crop used at a time
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# The network


class Block(nn.Module):
    """Look around, then mix the channels."""

    def __init__(self, channels, spread=1):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 5, padding=2 * spread, dilation=spread, groups=channels)
        self.b = nn.Conv2d(channels, 2 * channels, 1)
        self.c = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        return x + self.c(F.relu(self.b(self.a(x))))


def highest(x, reach):
    """The highest value within `reach` points, first along the rows and then along the columns."""
    return F.max_pool2d(F.max_pool2d(x, (1, 2 * reach + 1), 1, (0, reach)), (2 * reach + 1, 1), 1, (reach, 0))


def lowest(x, reach):
    return -highest(-x, reach)


class Edges(nn.Module):
    """Photo and depth, 0..1, sides multiples of 8 -> share of the nearer side in every point."""

    def __init__(self, a=24, b=56, c=96):
        super().__init__()
        self.enter = nn.Conv2d(22, a, 3, padding=1)
        self.down1 = nn.Conv2d(a, b, 3, 2, 1)
        self.mid1 = nn.Sequential(Block(b), Block(b))
        self.down2 = nn.Conv2d(b, c, 3, 2, 1)
        self.mid2 = nn.Sequential(Block(c), Block(c, 2), Block(c, 3), Block(c))
        self.up2 = nn.Conv2d(c, b, 1)
        self.mid3 = nn.Sequential(Block(b), Block(b))
        self.up1 = nn.Conv2d(b, a, 1)
        self.last = nn.Conv2d(a, a, 3, padding=1)
        self.out = nn.Conv2d(a, 4, 3, padding=1)
        self.trust = nn.Parameter(torch.tensor(4.0))  # in the depth map alone

    def forward(self, photo, depth):
        # Four points become one with four times the channels. Depth goes in as where it lies between the farthest and the nearest
        # around it, within 10 points and within 24, and how far apart those two are.
        near, far = highest(F.max_pool2d(depth, 2), 5), -highest(F.max_pool2d(-depth, 2), 5)
        near2, far2 = highest(near, 7), lowest(far, 7)
        points = F.pixel_unshuffle(depth, 2)
        at, at2 = (points - far) / (near - far + 0.02), (points - far2) / (near2 - far2 + 0.02)
        x = torch.cat([F.pixel_unshuffle(photo, 2) - 0.5, at - 0.5, at2 - 0.5, near - far, near2 - far2], 1)
        x1 = F.relu(self.enter(x))
        x2 = self.mid1(F.relu(self.down1(x1)))
        x3 = self.mid2(F.relu(self.down2(x2)))
        y = self.mid3(x2 + F.interpolate(self.up2(x3), scale_factor=2.0, mode="nearest"))
        y = x1 + F.interpolate(self.up1(y), scale_factor=2.0, mode="nearest")
        y = self.out(F.relu(self.last(F.relu(y)))) + self.trust * (at - 0.5)
        return torch.sigmoid(F.pixel_shuffle(y, 2))


# What it learns from


class DepthModel(model.DepthModel):
    """The app's own steps around the same network, which runs in torch here to use the GPU."""

    def __init__(self):
        self.net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(DEVICE).eval()
        self.lock, self.session, self.input_name = threading.Lock(), self, "photo"

    def run(self, _, feed):
        with torch.no_grad():
            return [self.net(torch.from_numpy(feed["photo"]).to(DEVICE)).predicted_depth.cpu().numpy()]


def crops(job, network):
    """Crops around the edges of one photo: colours, depth, matte, and the points where the matte's edge is one that the depth sees."""
    number, photo, matte = job
    rng = np.random.default_rng(number)
    photo, matte = Image.open(io.BytesIO(photo)).convert("RGB"), Image.open(io.BytesIO(matte)).convert("L")
    if number % 5 == 0:  # a small photo, which the app enlarges for the toys
        photo = imaging.shrink(photo, int(rng.integers(500, 900)))
    small = imaging.shrink(photo, 1280)
    raw, _ = network.predict(photo, "vua")
    depth = imaging.fit_to_photo(imaging.spread(imaging.normalise(raw)), small, 1280)
    height, width = depth.shape
    colours = np.asarray(small.resize((width, height), Image.Resampling.BILINEAR))
    if number % 2:
        coded = cv2.imencode(".jpg", colours, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])[1]
        colours = cv2.imdecode(coded, cv2.IMREAD_COLOR)
    matte = np.asarray(matte.resize((width, height), Image.Resampling.LANCZOS), np.float32) / 255

    def total(x):
        return cv2.boxFilter(x.astype(np.float32), -1, (31, 31), normalize=False)

    front, back = matte > 0.95, matte < 0.05
    fronts, backs = total(front), total(back)
    step = total(front * depth) / np.maximum(fronts, 1) - total(back * depth) / np.maximum(backs, 1)
    square = np.ones((21, 21), np.uint8)
    gap = cv2.dilate(depth, square) - cv2.erode(depth, square)
    valid = (fronts > 8) & (backs > 8) & (gap > 0.05) & (step > np.maximum(0.05, 0.45 * gap))
    line = cv2.morphologyEx((matte > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    line |= ((matte > 0.05) & (matte < 0.95)).astype(np.uint8)
    places = np.flatnonzero(valid & (cv2.dilate(line, np.ones((9, 9), np.uint8)) > 0))
    if len(places) < 500 or min(height, width) < CROP:
        return []
    found = []
    for place in rng.choice(places, PER_PHOTO):
        top = int(np.clip(place // width - rng.integers(40, CROP - 40), 0, height - CROP))
        left = int(np.clip(place % width - rng.integers(40, CROP - 40), 0, width - CROP))
        part = np.s_[top : top + CROP, left : left + CROP]
        whole = np.round(depth[part] * 32767).astype(np.int16), np.round(matte[part] * 255).astype(np.uint8)
        found.append((colours[part].copy(), *whole, valid[part].copy()))
    return found


def photos(few):
    numbers = itertools.count()
    for repository, name in SOURCES[: 1 if few else None]:
        file = parquet.ParquetFile(hf_hub_download(repository, name, repo_type="dataset"))
        for rows in file.iter_batches(16, columns=["image", "mask"]):
            for row in rows.to_pylist():
                yield next(numbers), row["image"]["bytes"], row["mask"]["bytes"]


def gather(few):
    network, found = DepthModel(), []
    jobs = itertools.islice(photos(few), 16 if few else None)
    with ThreadPoolExecutor(8) as pool:
        while chunk := list(itertools.islice(jobs, 64)):
            found += itertools.chain.from_iterable(pool.map(lambda job: crops(job, network), chunk))
    return [torch.from_numpy(np.stack(part)) for part in zip(*found)]


def prepare(rows, change):
    """Numbers from 0 to 1 from what gather() packed. `change`: another light, other colours, noise, less depth, turned over."""
    colours, depth, matte, valid = rows
    colours = colours.permute(0, 3, 1, 2).float() / 255
    depth, matte, valid = depth[:, None].float() / 32767, matte[:, None].float() / 255, valid[:, None].float()
    if not change:
        return colours, depth, matte, valid

    def some(low, high, channels=1):
        return torch.rand(len(colours), channels, 1, 1, device=colours.device) * (high - low) + low

    colours = (colours - 0.5) * some(0.7, 1.25) * some(0.9, 1.1, 3) + 0.5 + some(-0.12, 0.12)
    colours = (colours + torch.randn_like(colours) * some(-0.03, 0.03).clamp(min=0)).clamp(0, 1)
    top, left = torch.randint(0, CROP - SEEN + 1, (2,)).tolist()
    parts = [x[..., top : top + SEEN, left : left + SEEN] for x in (colours, depth * some(0.4, 1), matte, valid)]
    if torch.rand(1) < 0.5:
        parts = [x.flip(3) for x in parts]
    if torch.rand(1) < 0.3:
        parts = [x.flip(2) for x in parts]
    if torch.rand(1) < 0.3:
        parts = [x.transpose(2, 3) for x in parts]
    return parts


# Training


def loss_of(share, depth, matte, valid):
    off = (share - matte).abs()
    weight = valid * (1 + ((matte > 0.03) & (matte < 0.97)))
    detail = 0
    for way in (2, 3):  # neighbours should differ as they do in the matte
        both = valid.narrow(way, 1, SEEN - 1) * valid.narrow(way, 0, SEEN - 1)
        detail = detail + ((share.diff(dim=way) - matte.diff(dim=way)).abs() * both).sum()
    # Edges the matte says nothing about, such as an arm before the chest: follow the depth map, but only a little.
    with torch.no_grad():
        far = lowest(depth, 10)
        gap = highest(depth, 10) - far
        rest = (1 - valid) * (gap > 0.1)
        side = (((depth - far) / (gap + 1e-3) - 0.5) * 3 + 0.5).clamp(0, 1)
    known = ((off * weight).sum() + 0.5 * detail) / valid.sum().clamp(min=1)
    return known + 0.05 * ((share - side).abs() * rest).sum() / rest.sum().clamp(min=1)


def train(data, steps, size):
    torch.manual_seed(0)
    net = Edges().to(DEVICE)
    slow = {name: value.clone() for name, value in net.state_dict().items()}  # a running average, steadier than the last step
    optimiser = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    scale = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-3, steps, pct_start=0.1)
    began = time.time()
    for step in range(steps):
        picked = torch.randint(0, len(data[0]), (size,), device=DEVICE)
        colours, depth, matte, valid = prepare([part[picked] for part in data], True)
        with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
            share = net(colours, depth)
        loss = loss_of(share.float(), depth, matte, valid)
        optimiser.zero_grad()
        scale.scale(loss).backward()
        scale.unscale_(optimiser)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scale.step(optimiser)
        scale.update()
        plan.step()
        keep = min(0.999, (step + 1) / (step + 10))
        with torch.no_grad():
            for name, value in net.state_dict().items():
                slow[name].mul_(keep).add_(value, alpha=1 - keep)
        if step % max(1, steps // 20) == 0:
            print(step, round(loss.item(), 4), f"{time.time() - began:.0f} s", flush=True)
    net.load_state_dict(slow)
    return net.eval()


def error(net, data):
    """Mean error of the share over the points that count."""
    off = []
    with torch.no_grad():
        for i in range(0, len(data[0]), 64):
            colours, depth, matte, valid = prepare([part[i : i + 64].to(DEVICE) for part in data], False)
            wrong = ((net(colours, depth) - matte).abs() * valid).sum((1, 2, 3))
            off.append(wrong / valid.sum((1, 2, 3)).clamp(min=1))
    return torch.cat(off).mean().item()


def save(net, path):
    names = ["photo", "depth", "share"]
    example = (torch.rand(1, 3, 64, 96), torch.rand(1, 1, 64, 96))
    axes = {name: {2: "height", 3: "width"} for name in names}
    torch.onnx.export(net.cpu(), example, path, input_names=names[:2], output_names=names[2:], dynamic_axes=axes, opset_version=17, dynamo=False)


if __name__ == "__main__":
    target, few = sys.argv[1], "--try" in sys.argv
    cv2.setNumThreads(1)
    data = gather(few)
    kept_out = max(8, len(data[0]) // 12)  # the last photos, to see how it does on new ones
    network = train([part[:-kept_out].to(DEVICE) for part in data], 3 if few else 24_000, 4 if few else 64)
    print(f"{len(data[0])} crops, error on photos kept out: {error(network, [part[-kept_out:] for part in data]):.4f}")
    save(network, target)
