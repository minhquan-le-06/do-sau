"""Everything between a file and the pictures the app shows. Depth here is 0 (farthest) to 1 (nearest)."""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import lens

try:
    from pi_heif import register_heif_opener  # photos from iPhones

    register_heif_opener(thumbnails=False, depth_images=False, aux_images=False)
except ImportError:  # everything else still works without it
    pass

# Only plain pictures. Pillow also knows formats that start other programs (EPS) or that aren't pictures (MPEG).
# They are tried in this order. AVIF comes before HEIF, which claims some AVIF files and then can't read them,
# and TGA comes last, because it has no mark of its own and takes icons for its own.
Image.init()
FORMATS = [kind for kind in ("JPEG", "PNG", "WEBP", "AVIF", "HEIF", "GIF", "TIFF", "BMP", "DIB", "JPEG2000", "ICO", "PPM", "TGA") if kind in Image.OPEN]
MAX_PIXELS = 100_000_000
MAX_SIDE = 3072  # larger photos are scaled down, to keep a blur export near 5 seconds and 1 GB
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# Far to near. Lightness only ever rises, so the map also reads correctly in black and white.
PALETTES = {
    "haido": ["#0a1f3c", "#123f6b", "#2a6f9e", "#64a7c8", "#aed4e3", "#e6ecd9", "#fbeebb"],
    "nhiet": ["#07040f", "#38105e", "#7b1d6d", "#bd3655", "#ea6a2d", "#fbb020", "#fcf5a8"],
    "xam": ["#000000", "#ffffff"],
}


class PhotoError(Exception):
    """A photo the app can't use, explained for the person."""


def open_photo_with_lens(data):
    """Return (RGB photo, colour profile or None, (focal in heights, read from file)) from image bytes in one pass."""
    if not data:
        raise PhotoError("Tệp này trống. Hãy chọn một ảnh khác.")
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise Image.DecompressionBombError
        profile = image.info.get("icc_profile") if image.mode in ("RGB", "RGBA") else None
        image.load()
        try:
            focal = lens.focal(image)
        except Exception:  # what cameras and programs write there is often broken, and the photo is fine all the same
            focal = lens.equivalent(lens.USUAL, *image.size), False
        image = ImageOps.exif_transpose(image)
    except Image.DecompressionBombError:
        raise PhotoError("Ảnh lớn hơn 100 megapixel. Hãy thu nhỏ rồi mở lại.") from None
    except UnidentifiedImageError:
        raise PhotoError("Tệp này không phải ảnh mà app đọc được. Hãy dùng JPG, PNG, WebP hoặc HEIC.") from None
    except Exception:
        raise PhotoError("Ảnh bị hỏng hoặc chưa tải về đủ. Hãy thử lại với tệp gốc.") from None
    if min(image.size) < 16:
        raise PhotoError("Ảnh quá nhỏ. Mỗi cạnh cần ít nhất 16 pixel.")
    if image.mode.startswith("I;16"):
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    elif image.mode in ("I", "F"):
        image = _to_bytes(np.asarray(image, np.float64))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        paper = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(paper, image)
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image, profile, focal


def open_photo(data):
    """Return (RGB photo, colour profile or None) from the bytes of an image file."""
    image, profile, _ = open_photo_with_lens(data)
    return image, profile


def lens_of(data):
    """Focal length in heights of the photo, and whether the file told it. For the bytes of a file that open_photo() has read."""
    image = Image.open(io.BytesIO(data), formats=FORMATS)
    try:
        return lens.focal(image)
    except Exception:  # what cameras and programs write there is often broken, and the photo is fine all the same
        return lens.equivalent(lens.USUAL, *image.size), False


def _to_bytes(values):
    """Grey numbers of an unknown range, as scientific TIFF files hold them: 0..1, 0..255, 0..65535 or something else."""
    values = np.nan_to_num(values)
    low, high = values.min(), values.max()
    if low < 0 or high > 65535:
        values, high = values - low, high - low
    else:
        high = 1 if high <= 1 else 255 if high <= 255 else 65535
    return Image.fromarray(np.clip(values / (high or 1) * 255 + 0.5, 0, 255).astype(np.uint8))


def shrink(photo, side):
    small = photo.copy()
    small.thumbnail((side, side), Image.Resampling.LANCZOS)
    return small


def normalise(raw):
    """Stretch the model's output to 0..1. A scene with no depth at all becomes 0 everywhere."""
    low, high = float(raw.min()), float(raw.max())
    if not high - low > 1e-6:
        return np.zeros_like(raw, np.float32)
    return ((raw - low) / (high - low)).astype(np.float32)


def beyond(raw):
    """How far away the farthest point is: real distances are nearly proportional to 1 / (depth + this), depth being 0..1.

    The model promises inverse depth only up to an unknown shift, but its lowest number gives the shift away: near 0 when
    there is sky or a long street, higher in a small room. The numbers are fitted to 300 photos with measured depth, indoors
    and outdoors: the median error of the distances falls from 13 % with one shift for all photos to 6 %."""
    low, high = float(raw.min()), float(raw.max())
    return 0.03 + 8 * max(low, 0.0) / (high - low) if high - low > 1e-6 else 1.0


def spread(depth):
    """Give the scene most of the range when a few very near points would take it.

    In about one photo in five, less than 1 % of the points (a twig, a table corner) reach so much nearer than the rest
    that everything else ends up in the dark half of the map. Those points are then squeezed into 0.9..1. The order of
    near and far never changes, only the spacing."""
    most = float(np.percentile(depth, 99))
    if not 0 < most < 0.9:
        return depth
    return np.where(depth <= most, depth * (0.9 / most), 0.9 + (depth - most) * (0.1 / (1 - most))).astype(np.float32)


def fit_to_photo(depth, photo, at_least=0):
    """Enlarge a depth map to the photo's size, or beyond it until the long side is `at_least` that many pixels."""
    times = max(1, at_least / max(photo.size))
    size = [max(1, round(side * times)) for side in photo.size]
    return np.clip(cv2.resize(depth, size, interpolation=cv2.INTER_CUBIC), 0, 1)


def palette_table(name):
    stops = np.array([[int(stop[i : i + 2], 16) for i in (1, 3, 5)] for stop in PALETTES[name]], np.float32)
    at = np.linspace(0, len(stops) - 1, 256)
    return np.stack([np.interp(at, np.arange(len(stops)), stops[:, c]) for c in range(3)], 1)


def draw_map(depth, palette="haido", contours=0):
    """Coloured map, optionally with `contours` lines of equal depth. Every fifth line is heavier, as on a sea chart."""
    table = palette_table(palette)
    colour = table[np.round(depth * 255).astype(np.uint8)]
    if contours:
        unit = max(1.0, max(depth.shape) / 1400)
        smooth = cv2.GaussianBlur(depth, (0, 0), 1.6 * unit) * contours
        slope = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=1 / 8))
        level = np.round(smooth)
        distance = np.abs(smooth - level) / np.maximum(slope, 1e-6)
        half = np.where(level % 5 == 0, 1.1, 0.5) * unit
        ink = np.clip(half + 0.5 - distance, 0, 1) * ((level > 0) & (level < contours))
        # On a cliff the lines would run together into noise, so it gets one even line instead.
        cliff = np.clip(slope * unit * 2.5 - 1, 0, 1)
        ink = ink * (1 - cliff) + 0.8 * cliff
        # Lines are lighter than dark water and darker than light land. The surroundings decide, so a line keeps its tone.
        around = cv2.GaussianBlur(colour.mean(2).astype(np.float32), (0, 0), 6 * unit)
        light = np.clip((100 - around) / 30, 0, 1)[..., None] * (1 - cliff[..., None])
        line = colour * 0.45 + ((colour + (255 - colour) * 0.45) - colour * 0.45) * light
        colour = colour + (line - colour) * ink[..., None]
    return np.clip(colour + 0.5, 0, 255).astype(np.uint8)


def relief(depth):
    """Depth for the 3D view. Near things are grown by a few pixels, so the gap that opens behind a tilted
    object is filled with stretched background instead of the object's own edge."""
    reach = max(1, round(max(depth.shape) / 400))
    return cv2.GaussianBlur(cv2.dilate(depth, np.ones((3, 3), np.uint8), iterations=reach), (0, 0), reach * 0.5)


def sides(depth, share):
    """At the edges of things: the depth of what stands in front and of what lies behind, for every point from around it.

    An enlarged depth map passes through every depth in between there, and no such thing is in the photo. Slopes, such as the
    ground, and everything away from edges keep their own depth on both sides. `share`: see edges() in model.py."""
    reach = max(1, round(max(depth.shape) * 0.015))
    square = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    near, far = (cv2.blur(change(depth, square), square.shape) for change in (cv2.dilate, cv2.erode))
    gap = near - far
    edge = np.clip(gap / 0.1 - 1, 0, 1)
    at = (depth - far) / np.maximum(gap, 1e-3)

    def usual(own, part, other):  # the mean over the points that surely are on this side, without steps, or the blur would show them
        weight = np.clip(own * 8 - 6, 0, 1) * part**4 * edge
        size = (4 * reach + 1, 4 * reach + 1)
        usually = cv2.blur(depth * weight + other * 0.003, size) / cv2.blur(weight + 0.003, size)
        # How many of the points around that are all on this side have its depth? Few beside an edge between two far things
        # with something near next to them: that edge has to keep its depth, or it would be sharp in a blurred background.
        # Where no point is all on this side, as at a hair, nothing speaks against it.
        beside = (2 * round(reach * 0.7) + 1,) * 2
        sure = np.clip(part * 20 - 18, 0, 1)
        here, all_ = cv2.blur(sure * np.clip(own * 4 - 1.5, 0, 1), beside), cv2.blur(sure, beside)
        return depth + (usually - depth) * (here + 1e-3) / (all_ + 1e-3)

    before, behind = usual(at, share, near), usual(1 - at, 1 - share, far)
    return depth + (before - depth) * edge, depth + (behind - depth) * edge


def cut(depth):
    """For the toys: a point at an edge takes the depth that its side has right beside the edge.

    sides() gives the nearest and farthest value from some way around. Blur doesn't show that, but fog, snow and lamps
    draw it as an outline around every person."""
    reach = max(1, round(max(depth.shape) / 100))
    square = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    near, far = cv2.dilate(depth, square), cv2.erode(depth, square)
    gap = near - far
    edge = np.clip(gap / 0.1 - 1, 0, 1)
    at = (depth - far) / np.maximum(gap, 1e-3)

    def beside(own, other):
        weight = np.clip(1 - own * 6, 0, 1) * edge
        size = (4 * reach + 1, 4 * reach + 1)
        return cv2.blur(depth * weight + other * 0.01, size) / cv2.blur(weight + 0.01, size)

    side = np.where(at > 0.5, beside(1 - at, near), beside(at, far))
    return (depth + (side - depth) * np.clip((np.minimum(at, 1 - at) - 0.05) / 0.1, 0, 1) * edge).astype(np.float32)


GROUND = 0.03  # what stands out less than this from the floor or table counts as part of it


def cutout(photo, depth, share, low, high, spot=None, ground=None, marks=()):
    """What lies between the depths `low` and `high`, as a see-through picture (red, green, blue, cover).

    A point at an edge, such as a hair, shows a bit of the thing and a bit of what is behind it: it counts by the `share` of the
    side that is chosen, and its colour is cleaned of the other side, or the old background would follow as a rim.
    `low` 0 and `high` 1 are no limits. `ground`: the depth of the floor or table as x * across + y * down + start, x and y from 0 to 1;
    what lies on it goes too. `spot`: x and y from 0 to 1; then only the thing that is joined to the point there stays.
    `marks`: what the person painted, oldest first, see _painted()."""
    cover, nearest = np.zeros(depth.shape, np.float32), np.full(depth.shape, low if low > 0 else -1, np.float32)
    if ground is not None:
        height, width = depth.shape
        level = ground[0] * (np.arange(width, dtype=np.float32) + 0.5) / width + (ground[1] * (np.arange(height, dtype=np.float32) + 0.5) / height)[:, None] + ground[2]
        nearest = np.maximum(nearest, np.where(level > 0, level + GROUND, -1))
    for side, part in zip(sides(depth, share), (share, 1 - share)):
        chosen = np.clip((side - nearest) / 0.02 + 0.5, 0, 1)
        if high < 1:
            chosen *= np.clip((high - side) / 0.02 + 0.5, 0, 1)
        cover += chosen * part
    if spot is not None:
        cover *= _joined(cover > 0.5, *spot)
    for keep, size, *points in marks:
        part = _painted(cover.shape, size, points)
        cover = np.maximum(cover, part) if keep else np.minimum(cover, 1 - part)
    colour = np.asarray(photo).astype(np.float32)
    reach = max(1, round(max(depth.shape) * 0.015))
    own, rest = cover[..., None], 1 - cover[..., None]

    def around(part):  # the colour of one side near every point; the high power leaves hardly any say to points that are on both
        weight = part**8
        sums = cv2.blur(np.dstack([colour * weight, weight]), (2 * reach + 1,) * 2)
        return (sums[..., :3] + colour * 1e-4) / (sums[..., 3:] + 1e-4)

    thing, behind = around(own), around(rest)
    colour = thing + own * (colour - thing * own - behind * rest)
    out = np.clip(np.dstack([colour, cover * 255]) + 0.5, 0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0  # or the old background could be read from the file
    return out


def _painted(shape, size, points):
    """1 where a round brush went along the points x, y, x, y, ... (0 to 1), softer at its rim. `size`: its radius as a part of the photo's long side."""
    height, width = shape
    long = max(shape)
    radius, soft = size * long, max(1, long * 0.002)
    x, y = np.array(points[::2]) * width, np.array(points[1::2]) * height
    part = np.zeros(shape, np.float32)
    for i in range(max(1, len(x) - 1)):
        (left, right), (top, bottom) = (sorted((along[i], along[min(i + 1, len(x) - 1)])) for along in (x, y))
        x0, x1 = (min(max(int(at), 0), width) for at in (left - radius - soft, right + radius + soft + 1))
        y0, y1 = (min(max(int(at), 0), height) for at in (top - radius - soft, bottom + radius + soft + 1))
        across, down = np.arange(x0, x1) + 0.5 - x[i], (np.arange(y0, y1) + 0.5 - y[i])[:, None]
        dx, dy = x[min(i + 1, len(x) - 1)] - x[i], y[min(i + 1, len(x) - 1)] - y[i]
        along = np.clip((across * dx + down * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)  # the closest point of the line, from its start to its end
        away = np.sqrt((across - along * dx) ** 2 + (down - along * dy) ** 2)
        part[y0:y1, x0:x1] = np.maximum(part[y0:y1, x0:x1], np.clip((radius - away) / soft + 0.5, 0, 1))
    return part


def _joined(chosen, x, y):
    """1 for the chosen points that hang together with the one at x, y, or with the closest one to it, and right around them."""
    if not chosen.any():
        return np.float32(1)
    height, width = chosen.shape
    rows, columns = np.nonzero(chosen)
    at = ((columns - min(int(x * width), width - 1)) ** 2 + (rows - min(int(y * height), height - 1)) ** 2).argmin()
    names = cv2.connectedComponents(chosen.astype(np.uint8), connectivity=4)[1]
    thing = names == names[rows[at], columns[at]]
    reach = max(1, round(max(chosen.shape) * 0.015))  # soft edges belong to it too
    return (cv2.dilate(thing.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) & ~(chosen & ~thing)).astype(np.float32)


def refocus(photo, depth, share, focus, strength):
    """Blur each part of the photo by how far it is from the plane in focus.

    For a real lens the blur disc grows with |1/z - 1/z_focus|. The model's output is inverse depth up to a scale,
    so the disc here is simply proportional to |depth - focus|. The photo is cut into layers by blur size, and the
    layers are blurred separately and stacked from far to near, so a sharp subject doesn't smear into the background.
    A point at an edge, such as a hair before a wall, is in two layers: `share` of it in front, the rest behind.
    What is nearer than the plane in focus is added up first and laid over the rest as one, because its blurred edge lets
    through what lies behind it, but its inside, which is spread over several layers, must not.
    """
    source = np.asarray(photo)
    largest = 0.035 * strength * max(photo.size)
    if largest < 0.5:
        return source.copy()
    light = np.dstack([_to_linear(source), np.ones(depth.shape, np.float32)])  # colour and cover

    sizes = [0.0, 1.0]
    while sizes[-1] < largest:
        sizes.append(sizes[-1] * 1.4 + 0.3)
    levels = np.array([-s for s in reversed(sizes[1:])] + sizes, np.float32)
    parts = []
    for side, part in zip(sides(depth, share), (share, 1 - share)):
        offset = side - focus
        offset = np.copysign(np.maximum(np.abs(offset) - 0.03, 0), offset)  # the subject itself has some thickness
        parts.append((np.interp(offset * largest, levels, np.arange(len(levels))).astype(np.float32), part))

    in_focus = len(sizes) - 1
    out, nearer, widest = np.zeros_like(light), np.zeros_like(light), 0
    for index, radius in enumerate(np.abs(levels)):
        weight = np.zeros(depth.shape, np.float32)
        for at, part in parts:
            if index > in_focus:
                weight += np.clip(1 - np.abs(at - index), 0, 1) * part
            else:  # a point between two levels is all there at the lower one, and the higher one covers it as far as it is near to that
                weight += np.clip(at - (index - 1), 0, 1) * (at < index + 1) * part
        if not weight.any():
            continue
        layer = light * weight[..., None]
        if radius:
            layer = _disc_blur(layer, float(radius))
        if index > in_focus:
            nearer += layer
            widest = radius
            continue
        # What is behind goes on behind the edge of what is in front, so where some of it shows it counts as all there.
        cover = out[..., 3]
        out *= (np.minimum(20, 1 / np.maximum(cover, 1e-4)) * (1 - layer[..., 3]))[..., None]
        out += layer
    del light, weight  # a large photo takes hundreds of megabytes here
    if widest:
        # Behind the blurred edge the photo shows nothing of what is there: take the mean of what can be seen of it around.
        around, cover = _disc_blur(out, float(widest)), nearer[..., 3].copy()
        # No more shows through than can be seen around: the layers of a near thing don't add up to exactly 1 inside it.
        through = np.minimum(np.maximum(1 - cover, 0), np.maximum(out[..., 3], around[..., 3]))
        around *= (np.maximum(1 - out[..., 3], 0) / np.maximum(around[..., 3], 1e-4))[..., None]
        out += around
        out *= through[..., None]
        nearer /= np.maximum(cover, 1)[..., None]
        out += nearer
    result = _to_srgb(out[..., :3] / np.maximum(out[..., 3:], 1e-4))
    return np.clip(result * 255 + 0.5, 0, 255).astype(np.uint8)


def _disc_blur(layer, radius):
    """Blur by a disc. Large discs run on a smaller copy, which looks the same and keeps a CPU fast enough."""
    height, width = layer.shape[:2]
    factor = max(1, int(radius / 2.5))
    if factor > 1:
        layer = cv2.resize(layer, (max(1, width // factor), max(1, height // factor)), interpolation=cv2.INTER_AREA)
        radius /= factor
    reach = int(np.ceil(radius))
    y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    disc = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    layer = cv2.filter2D(layer, -1, disc / disc.sum(), borderType=cv2.BORDER_REPLICATE)
    if factor > 1:
        layer = cv2.resize(layer, (width, height), interpolation=cv2.INTER_LINEAR)
    return layer


_LINEAR = np.where(
    np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4
).astype(np.float32)


def _to_linear(pixels):
    return _LINEAR[pixels]


def _to_srgb(light):
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * np.power(light, 1 / 2.4) - 0.055)


def for_toys(depth, share):
    """Depth in 65,536 steps as a colour picture, high byte in red and low byte in green: a browser reads only 8 bits per colour.
    Blue is the share that the nearer side has in each point, see edges() in model.py."""
    steps = np.round(depth * 65535).astype(np.uint16)
    return np.dstack([steps >> 8, steps & 255, np.round(share * 255).astype(np.uint16)]).astype(np.uint8)


def encode(pixels, kind, profile=None):
    """Bytes of a picture: "jpg", or "png" (8-bit colour or grey, or 16-bit grey)."""
    if kind == "png" and pixels.dtype == np.uint16:
        return cv2.imencode(".png", pixels)[1].tobytes()
    file = io.BytesIO()
    image = Image.fromarray(pixels)
    if kind == "png":
        image.save(file, "PNG", compress_level=3, icc_profile=profile)
    else:
        image.save(file, "JPEG", quality=92, subsampling=0, icc_profile=profile)
    return file.getvalue()
