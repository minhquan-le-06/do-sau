"""Focal length from EXIF, on photos whose lens is known."""
import math

import pytest
from PIL import ExifTags, Image

from phong_3d import lens

Tag = ExifTags.Base


def photo(tmp_path, size, tags, inside):
    image = Image.new("RGB", size)
    exif = image.getexif()
    exif.update(tags)
    exif.get_ifd(ExifTags.IFD.Exif).update(inside)
    image.save(tmp_path / "p.jpg", exif=exif)
    return Image.open(tmp_path / "p.jpg")


def test_a_real_camera_is_read_right(tmp_path):
    # Kodak Z612, photo 100_7100 of the Sceaux castle set: 35 mm written in it, 2905.88 pixels calibrated.
    found, why = lens.from_exif(photo(tmp_path, (2832, 2128), {}, {Tag.FocalLengthIn35mmFilm: 35, Tag.ExifImageWidth: 2832, Tag.ExifImageHeight: 2128}))
    assert why == "" and found == pytest.approx(2905.88 / 2128, rel=0.02)


def test_upright_photos_kept_on_their_side_count_as_upright(tmp_path):
    lying = lens.from_exif(photo(tmp_path, (400, 300), {}, {Tag.FocalLengthIn35mmFilm: 26}))[0]
    upright = lens.from_exif(photo(tmp_path, (400, 300), {Tag.Orientation: 6}, {Tag.FocalLengthIn35mmFilm: 26}))[0]
    assert lying * 300 == pytest.approx(upright * 400)  # the same number of pixels


def test_a_smaller_copy_has_the_same_lens_and_a_cut_one_none(tmp_path):
    inside = {Tag.FocalLengthIn35mmFilm: 26, Tag.ExifImageWidth: 4000, Tag.ExifImageHeight: 3000}
    assert lens.from_exif(photo(tmp_path, (800, 600), {}, inside))[0] == pytest.approx(26 / lens.FILM * 5 / 3)
    assert lens.from_exif(photo(tmp_path, (600, 800), {}, inside))[0] == pytest.approx(26 / lens.FILM * 5 / 4)
    assert lens.from_exif(photo(tmp_path, (600, 600), {}, inside)) == (None, "cut after it was taken")


def test_the_sensor_is_used_when_there_is_no_equivalent(tmp_path):
    inside = {Tag.FocalLength: 5.0, Tag.FocalPlaneXResolution: 10000.0, Tag.FocalPlaneResolutionUnit: 3, Tag.ExifImageWidth: 4000, Tag.ExifImageHeight: 3000}
    assert lens.from_exif(photo(tmp_path, (400, 300), {}, inside))[0] == pytest.approx(5000 / 3000)


@pytest.mark.parametrize("inside", [{}, {Tag.ExifImageWidth: "x", Tag.ExifImageHeight: 3000}, {Tag.FocalLengthIn35mmFilm: 0}, {Tag.FocalLength: 4.2}])
def test_without_a_focal_length_the_usual_phone_is_taken_and_said_so(tmp_path, inside):
    found, read = lens.focal(photo(tmp_path, (300, 400), {}, inside))
    assert not read and found == pytest.approx(lens.equivalent(lens.USUAL, 300, 400))


def test_whole_millimetres_cost_at_most_half_a_millimetre():
    for true in (0.7, 1.0, 1.33):
        assert abs(lens.as_written(true, 4, 3) - true) <= lens.equivalent(0.5, 4, 3) + 1e-9
    assert math.isclose(lens.as_written(lens.equivalent(26, 4, 3), 4, 3), lens.equivalent(26, 4, 3))
