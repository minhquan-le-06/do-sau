"""The focal length of the camera, from what it wrote into its photo (EXIF).

Focal lengths here are in heights of the upright photo, as everywhere in this project."""
import math

from PIL import ExifTags

FILM = math.hypot(36, 24)  # diagonal in mm of the film frame that "35 mm equivalent" refers to
USUAL = 27  # mm equivalent of the main camera of most phones, for photos that lost their EXIF
SAME = 0.02  # two shapes of a photo that differ by less are the same, up to rounding of its size


def equivalent(millimetres, width, height):
    """Heights of the photo from a 35 mm equivalent: the same angle from corner to corner."""
    return millimetres / FILM * math.hypot(width, height) / height


def from_exif(photo):
    """(focal length in heights, "") or (None, why not). `photo`: as opened, before anything has turned, cut or converted it."""
    exif = photo.getexif()
    tags = {**exif, **exif.get_ifd(ExifTags.IFD.Exif)}
    width, height = photo.size
    if tags.get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8):  # kept lying on its side
        width, height = height, width
    taken = number(tags.get(ExifTags.Base.ExifImageWidth)), number(tags.get(ExifTags.Base.ExifImageHeight))
    if all(taken):
        # Some programs turn the photo but not these two numbers, so both ways round are fine.
        shapes = [taken[0] / taken[1], taken[1] / taken[0]]
        if min(abs(shape * height / width - 1) for shape in shapes) > SAME:
            return None, "cut after it was taken"
    millimetres = number(tags.get(ExifTags.Base.FocalLengthIn35mmFilm))
    if millimetres:
        return equivalent(millimetres, width, height), ""
    real, across = number(tags.get(ExifTags.Base.FocalLength)), number(tags.get(ExifTags.Base.FocalPlaneXResolution))
    unit = {2: 25.4, 3: 10.0}.get(tags.get(ExifTags.Base.FocalPlaneResolutionUnit, 2))
    if real and across and unit and all(taken):
        return real * across / unit / max(taken) * max(width, height) / height, ""
    return None, "no focal length written in it"


def number(value):
    """A positive finite number, or None: EXIF is full of zeros and 0/0 where a camera didn't know."""
    try:
        value = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def focal(photo):
    """Focal length in heights, and whether it was read or only guessed."""
    found, _ = from_exif(photo)
    if found:
        return found, True
    width, height = photo.size
    if photo.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8):
        width, height = height, width
    return equivalent(USUAL, width, height), False


def as_written(true, width, height):
    """What is left of a true focal length after a camera has written it as whole millimetres. For measuring what that costs."""
    return equivalent(round(true / equivalent(1, width, height)), width, height)
