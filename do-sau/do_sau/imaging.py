"""Everything between a file and the pictures the app shows. Depth here is 0 (farthest) to 1 (nearest)."""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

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


def open_photo(data):
    """Return (RGB photo, colour profile or None) from the bytes of an image file."""
    if not data:
        raise PhotoError("Tệp này trống. Hãy chọn một ảnh khác.")
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise Image.DecompressionBombError
        profile = image.info.get("icc_profile") if image.mode in ("RGB", "RGBA") else None
        image.load()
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
    return image, profile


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


def crisp(depth):
    """Let every point at the edge of a thing belong to the thing or to what is behind it.

    An enlarged depth map passes through every depth in between there. In a refocused picture those points would be blurred
    by the wrong amount and leave a smear around hair and shoulders. Slopes, such as the ground, stay as they are."""
    reach = max(1, round(max(depth.shape) / 100))
    square = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    near, far = cv2.dilate(depth, square), cv2.erode(depth, square)
    gap = near - far
    edge = np.clip(gap / 0.1 - 1, 0, 1)
    side = np.clip((depth - far) / np.maximum(gap, 1e-3) * 5 - 2, 0, 1)
    return depth + (far + gap * side - depth) * edge


def cut(depth):
    """Like crisp(), for the toys: a point at an edge takes the depth that its side has right beside the edge.

    crisp() gives both sides their nearest and farthest value from some way around. Blur doesn't show that, but fog, snow
    and lamps draw it as an outline around every person."""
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


def refocus(photo, depth, focus, strength):
    """Blur each part of the photo by how far it is from the plane in focus.

    For a real lens the blur disc grows with |1/z - 1/z_focus|. The model's output is inverse depth up to a scale,
    so the disc here is simply proportional to |depth - focus|. The photo is cut into layers by blur size, and the
    layers are blurred separately and stacked from far to near, so a sharp subject doesn't smear into the background.
    """
    source = np.asarray(photo)
    largest = 0.035 * strength * max(photo.size)
    if largest < 0.5:
        return source.copy()
    depth = crisp(depth)
    # The rim of a near, blurred object is a mix of near and far depth and would stay sharp. Count it as near.
    rim = cv2.dilate(depth, np.ones((3, 3), np.uint8), iterations=max(1, round(max(photo.size) / 500)))
    offset = np.where(rim > focus + 0.1, rim, depth) - focus
    offset = np.sign(offset) * np.maximum(np.abs(offset) - 0.03, 0)  # the subject itself has some thickness
    blur = offset * largest

    sizes = [0.0, 1.0]
    while sizes[-1] < largest:
        sizes.append(sizes[-1] * 1.4 + 0.3)
    levels = np.array([-s for s in reversed(sizes[1:])] + sizes, np.float32)
    position = np.interp(blur, levels, np.arange(len(levels))).astype(np.float32)

    light = _to_linear(source)
    out = np.zeros_like(light)
    cover = np.zeros(depth.shape, np.float32)
    for index, radius in enumerate(np.abs(levels)):
        weight = np.clip(1 - np.abs(position - index), 0, 1)
        if not weight.any():
            continue
        layer = np.dstack([light * weight[..., None], weight])
        if radius:
            layer = _disc_blur(layer, float(radius))
        keep = 1 - layer[..., 3]
        out = layer[..., :3] + out * keep[..., None]
        cover = layer[..., 3] + cover * keep
    result = _to_srgb(out / np.maximum(cover, 1e-4)[..., None])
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


def in_two_bytes(depth):
    """Depth in 65,536 steps as a colour picture, high byte in red and low byte in green: a browser reads only 8 bits per colour."""
    steps = np.round(depth * 65535).astype(np.uint16)
    return np.dstack([steps >> 8, steps & 255, np.zeros_like(steps)]).astype(np.uint8)


def encode(pixels, kind, profile=None):
    """Bytes of a picture: "jpg", or "png" (8-bit colour or grey, or 16-bit grey)."""
    if kind == "png" and pixels.dtype == np.uint16:
        return cv2.imencode(".png", pixels)[1].tobytes()
    file = io.BytesIO()
    image = Image.fromarray(pixels)
    if kind == "png":
        image.save(file, "PNG", compress_level=3)
    else:
        image.save(file, "JPEG", quality=92, subsampling=0, icc_profile=profile)
    return file.getvalue()
