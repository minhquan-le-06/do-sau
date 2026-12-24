"""Photos of rooms from a tablet's camera with depth from a laser scanner, turned into the form that data.py reads.

    python -m phong_3d.tablet DATA --rooms 60 --photos 5
    python -m phong_3d.tablet DATA --rooms 30 --photos 10 --walk

The source is ARKitScenes (Apple; an iPad Pro and a Faro scanner), read from the open copy huggingface.co/datasets/rerun/arkitscenes-rrd.
Its licence allows personal, non-commercial use. The photos are stills of a video, so they have no EXIF and are a little less sharp than photos.
Rooms of the set's Validation list go to DATA/tablet-test and rooms of its Training list to DATA/tablet-tune. Needs rerun-sdk and av."""
import argparse
import collections
import concurrent.futures
import csv
import io
import json
import pathlib
import random
import tempfile
import urllib.request

import numpy as np
from PIL import Image, PngImagePlugin

COPY = "rerun/arkitscenes-rrd"
LIST = "https://raw.githubusercontent.com/apple/ARKitScenes/main/depth_upsampling/upsampling_train_val_splits.csv"  # those with laser depth
LAYERS = ("calibration", "depth", "video_wide")
CAMERA = "/world/rig_00/cam_00/pinhole"
FOLDERS = {"tablet-test": "Validation", "tablet-tune": "Training"}
WALKS = {"walk-test": "Validation", "walk-tune": "Training"}  # more photos of each room, for joining them
NEAR, FAR = 0.1, 100.0
COVERED = 0.5  # the least share of a photo that the laser must have seen
AWAY, DEEP = 1.5, 2.5  # metres: half of a photo of a room is at least this far, and a tenth at least that far


def choose(there, table, fold, count):
    """One capture for each of `count` rooms, both drawn at random but always the same."""
    rooms = collections.defaultdict(list)
    for row in table:
        if row["fold"] == fold and row["visit_id"] != "NA" and row["video_id"] in there:
            rooms[row["visit_id"]].append(row["video_id"])
    draw = random.Random(0)
    return [(name, draw.choice(sorted(rooms[name]))) for name in draw.sample(sorted(rooms), min(count, len(rooms)))]


def columns(path, entity, names):
    """Times in nanoseconds and the values of each named component of one entity, in order of time."""
    from rerun.chunk import RrdReader

    rows = []
    for chunk in RrdReader(str(path)).stream().to_chunks():
        if str(chunk.entity_path) != entity:
            continue
        batch = chunk.to_record_batch()
        have = batch.schema.names
        if not all(name in have for name in names):
            continue
        times = batch.column("video_time").cast("int64").to_pylist() if "video_time" in have else [0] * batch.num_rows
        values = [batch.column(name) for name in names]
        rows += [(time, *(value[i] for value in values)) for i, time in enumerate(times)]
    return sorted(rows, key=lambda row: row[0])


def plain(cell):
    """The numbers of a list cell as one array. Not `.values.values`: that gives the numbers of all the rows around it too."""
    inside = cell.values
    return np.asarray(inside.flatten() if hasattr(inside, "flatten") else inside)


def stills(path, times):
    """The frames of the video at these times: decoded from the last key frame before each."""
    import av

    rows = columns(path, f"{CAMERA}/video", ["VideoStream:sample"])
    keys = columns(path, f"{CAMERA}/video", ["VideoStream:is_keyframe"])
    starts = sorted({row[0] for row in keys if row[1].as_py() and row[1].as_py()[0]} | {rows[0][0]})
    stamps = np.array([row[0] for row in rows])
    for time in times:
        last = int(np.abs(stamps - time).argmin())
        first = int(np.searchsorted(stamps, max(start for start in starts if start <= stamps[last])))
        decoder, count, frame = av.CodecContext.create("libdav1d", "r"), 0, None
        for packet in (*(av.Packet(plain(sample).tobytes()) for _, sample in rows[first : last + 1]), None):
            for frame in decoder.decode(packet):  # only the last one is kept: a frame takes 4 MB
                count += 1
        if count != last + 1 - first:
            raise ValueError(f"{path}: {count} frames out of {last + 1 - first} pieces of video")
        yield frame.to_image()


def held_level(quaternion):
    """Whether the camera was held as for a photo of a room: looking at most 30 degrees up or down and tilted at most 15 to the side."""
    x, y, z, w = quaternion
    up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])  # the world's up, seen by the camera: right, down, ahead
    return abs(up[2]) < 0.5 and abs(up[0]) < 0.26 and up[1] < 0


def write_photo(folder, photo, metres, matrix, more):
    """One photo in the form of data.py: depth on a logarithmic scale, the camera in shares of the photo."""
    folder.mkdir(parents=True, exist_ok=True)
    known = np.isfinite(metres) & (metres > NEAR) & (metres < FAR)
    steps = np.where(known, 1 + np.log(np.where(known, metres, 1) / NEAR) / np.log(FAR / NEAR) * 65533, 0).round().astype(np.uint16)
    about = PngImagePlugin.PngInfo()
    for key, value in (("near", NEAR), ("far", FAR), ("unit", 1)):
        about.add_text(key, str(value))
    Image.fromarray(steps).save(folder / "depth.png", pnginfo=about)
    photo.save(folder / "image.jpg", quality=95)
    share = np.diag([1 / photo.width, 1 / photo.height, 1]) @ matrix
    (folder / "meta.json").write_text(json.dumps({"intrinsics": share.tolist(), **more}))


def spread(rows, count):
    """`count` of the rows, evenly spread, or all of them."""
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, min(count, len(rows))).round()]


def shows_a_room(metres):
    """Much of the video is close-ups of a floor or a basin. This looks at the laser's depth only, never at a model's answer."""
    seen = metres[metres > 0]
    return len(seen) >= COVERED * metres.size and np.median(seen) >= AWAY and np.percentile(seen, 90) >= DEEP


def convert(files, target, photos):
    """Takes `photos` stills out of one capture. The copy has already turned video, depth and camera upright."""
    lens = columns(files["calibration"], CAMERA, ["Pinhole:image_from_camera"])
    place = columns(files["calibration"], "/world/rig_00", ["Transform3D:quaternion", "Transform3D:translation"])
    at = lambda rows, time: rows[int(np.abs(np.array([row[0] for row in rows]) - time).argmin())]
    measured = columns(files["depth"], f"{CAMERA}/depth_gt", ["EncodedDepthImage:blob", "EncodedDepthImage:meter"])
    level = [row for row in measured if held_level(plain(at(place, row[0])[1]))]
    laser = []
    for time, blob, unit in spread(level, 8 * photos):  # opening all of them takes long
        metres = np.asarray(Image.open(io.BytesIO(plain(blob).tobytes()))).astype(np.float32) / unit.as_py()[0]
        if shows_a_room(metres):
            laser.append((time, metres))
    laser = spread(laser, photos)
    for number, ((time, metres), photo) in enumerate(zip(laser, stills(files["video_wide"], [time for time, _ in laser]))):
        matrix = plain(at(lens, time)[1]).reshape(3, 3).T.astype(float)  # stored column by column
        if metres.shape != (photo.height, photo.width):
            raise ValueError(f"depth {metres.shape} beside a photo of {photo.size}")
        _, quaternion, position = at(place, time)
        more = {"world_from_camera": {"quaternion_xyzw": plain(quaternion).tolist(), "translation": plain(position).tolist()}}
        write_photo(target / f"{number}", photo, metres, matrix, more)
    return len(laser)


def fetch(job):
    from huggingface_hub import hf_hub_download

    video, target, photos = job
    if (target / "done").exists():
        return target.name, "there"
    with tempfile.TemporaryDirectory(dir=target.parent.parent) as here:
        files = {layer: hf_hub_download(COPY, f"{layer}/{video}.rrd", repo_type="dataset", local_dir=here) for layer in LAYERS}
        count = convert(files, target, photos)
    target.mkdir(exist_ok=True)  # with no photo in it if the capture has none that shows a room: then it isn't fetched again
    (target / "done").touch()
    return target.name, count


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("data", type=pathlib.Path)
    ask.add_argument("--rooms", type=int, default=40, help="of each of the two lists")
    ask.add_argument("--photos", type=int, default=5, help="of each room")
    ask.add_argument("--walk", action="store_true", help="for joining photos: into DATA/walk-test and DATA/walk-tune")
    ask.add_argument("--side-by-side", type=int, default=2)
    given = ask.parse_args()
    from huggingface_hub import HfApi

    found = [{f.path.split("/")[1][:-4] for f in HfApi().list_repo_tree(COPY, path_in_repo=layer, repo_type="dataset")} for layer in LAYERS]
    there = set.intersection(*found)
    table = list(csv.DictReader(urllib.request.urlopen(LIST).read().decode().splitlines()))
    jobs = []
    for folder, fold in (WALKS if given.walk else FOLDERS).items():
        jobs += [(video, given.data / folder / room, given.photos) for room, video in choose(there, table, fold, given.rooms)]
    for _, target, _ in jobs:
        target.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(given.side_by_side) as pool:
        waiting = {pool.submit(fetch, job): job for job in jobs}
        for done in concurrent.futures.as_completed(waiting):
            try:
                print(*done.result(), flush=True)
            except Exception as error:  # one broken capture must not stop the others, but it has to be seen
                print("FAILED", waiting[done][1], repr(error)[:300], flush=True)


if __name__ == "__main__":
    main()
