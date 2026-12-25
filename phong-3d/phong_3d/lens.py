"""The focal length from EXIF as the app reads it, and what whole millimetres cost."""
from do_sau.lens import FILM, USUAL, equivalent, focal, from_exif  # noqa: F401


def as_written(true, width, height):
    """What is left of a true focal length after a camera has written it as whole millimetres."""
    return equivalent(round(true / equivalent(1, width, height)), width, height)
