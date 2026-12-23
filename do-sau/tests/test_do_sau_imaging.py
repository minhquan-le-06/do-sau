import io
import pathlib

import numpy as np
import pytest
from PIL import Image

from do_sau import imaging

HERE = pathlib.Path(__file__).parent


def packed(image, kind="PNG", **options):
    file = io.BytesIO()
    image.save(file, kind, **options)
    return file.getvalue()


def noise(width, height, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


# Opening files


def test_photo_taken_sideways_is_turned_upright():
    exif = Image.Exif()
    exif[0x0112] = 6
    photo, _ = imaging.open_photo(packed(Image.new("RGB", (60, 40)), "JPEG", exif=exif))
    assert photo.size == (40, 60)


@pytest.mark.parametrize("mode", ["L", "P", "1", "RGBA", "LA", "CMYK", "I;16"])
def test_other_colour_modes_become_rgb(mode):
    kind = "TIFF" if mode == "CMYK" else "PNG"
    photo, _ = imaging.open_photo(packed(Image.new(mode, (32, 32)), kind))
    assert photo.mode == "RGB" and photo.size == (32, 32)


def test_sixteen_bit_grey_keeps_its_brightness():
    photo, _ = imaging.open_photo(packed(Image.fromarray(np.full((32, 32), 0x8000, np.uint16))))
    assert photo.getpixel((5, 5)) == (128, 128, 128)


@pytest.mark.parametrize(
    "values",
    [
        np.full((32, 32), 0.5, np.float32),
        np.full((32, 32), 127.5, np.float32),
        np.full((32, 32), 32768, np.int32),
        np.tile(np.array([-4.0, 0, 4, 0], np.float32), (32, 8)),
    ],
    ids=["0 to 1", "0 to 255", "0 to 65535", "around zero"],
)
def test_grey_numbers_of_any_range_keep_their_brightness(values):
    photo, _ = imaging.open_photo(packed(Image.fromarray(values), "TIFF"))
    assert abs(photo.getpixel((5, 5))[0] - 128) <= 1


def test_iphone_photo_opens_upright():
    photo, _ = imaging.open_photo((HERE / "iphone.heic").read_bytes())
    assert photo.size == (96, 64)
    assert photo.getpixel((10, 10))[0] > 200 and photo.getpixel((80, 50))[2] > 130


def test_files_that_look_like_another_format_open():
    icon = packed(Image.fromarray(noise(160, 160, 1)).convert("RGBA"), "ICO", sizes=[(160, 160)])
    assert imaging.open_photo(icon)[0].size == (160, 160)  # taken for a TGA when that is tried first
    avif, heic = (bytearray(data) for data in (packed(Image.fromarray(noise(160, 90)), "AVIF"), (HERE / "iphone.heic").read_bytes()))
    avif[8:12] = heic[8:12] = b"mif1"  # both kinds may carry this mark
    assert imaging.open_photo(bytes(avif))[0].size == (160, 90)
    assert imaging.open_photo(bytes(heic))[0].size == (96, 64)


def test_see_through_parts_become_white():
    photo, _ = imaging.open_photo(packed(Image.new("RGBA", (32, 32), (200, 0, 0, 0))))
    assert photo.getpixel((5, 5)) == (255, 255, 255)


def test_large_photo_is_scaled_down():
    photo, _ = imaging.open_photo(packed(Image.new("RGB", (6000, 3000)), "JPEG"))
    assert photo.size == (3072, 1536)


def test_colour_profile_is_kept():
    from PIL import ImageCms

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    photo, kept = imaging.open_photo(packed(Image.new("RGB", (32, 32)), "JPEG", icc_profile=profile))
    assert kept == profile
    assert Image.open(io.BytesIO(imaging.encode(np.asarray(photo), "jpg", kept))).info["icc_profile"] == profile


JPEG = packed(Image.fromarray(noise(200, 200)), "JPEG")


@pytest.mark.parametrize(
    "data, words",
    [
        (b"", "trống"),
        (b"day khong phai anh", "không phải ảnh"),
        (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 99 99\n%%EndComments\n", "không phải ảnh"),
        (JPEG[: len(JPEG) // 2], "chưa tải về đủ"),
        (packed(Image.new("RGB", (4, 4))), "quá nhỏ"),
        (packed(Image.new("1", (11000, 11000))), "100 megapixel"),
    ],
    ids=["empty", "text", "eps", "truncated", "tiny", "huge"],
)
def test_unusable_file_is_explained(data, words):
    with pytest.raises(imaging.PhotoError, match=words):
        imaging.open_photo(data)


# Depth map


def test_normalise_spans_zero_to_one():
    result = imaging.normalise(np.array([[2.0, 4.0], [6.0, 10.0]], np.float32))
    assert result.tolist() == [[0, 0.25], [0.5, 1]]


def test_normalise_of_a_scene_without_depth_is_flat():
    assert not imaging.normalise(np.full((8, 8), 3.0, np.float32)).any()


def test_a_few_very_near_points_do_not_squeeze_the_scene():
    depth = np.tile(np.linspace(0, 0.5, 200, dtype=np.float32), (100, 1))
    depth[95:, :10] = 1  # a quarter of a percent of the picture
    seen = imaging.spread(depth)
    assert seen[0, -1] > 0.85 and seen.max() == 1 and seen.min() == 0
    assert np.array_equal(np.argsort(depth, None, "stable"), np.argsort(seen, None, "stable"))


def test_an_even_scene_is_left_alone():
    depth = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (100, 1))
    assert np.array_equal(imaging.spread(depth), depth)
    assert not imaging.spread(np.zeros((20, 20), np.float32)).any()


def test_map_of_a_small_photo_is_drawn_larger():
    small, large = Image.new("RGB", (300, 200)), Image.new("RGB", (3000, 2000))
    depth = np.zeros((20, 30), np.float32)
    assert imaging.fit_to_photo(depth, small, 1280).shape == (853, 1280)
    assert imaging.fit_to_photo(depth, large, 1280).shape == (2000, 3000)


@pytest.mark.parametrize("name", imaging.PALETTES)
def test_palette_gets_lighter_towards_the_viewer(name):
    lightness = imaging.palette_table(name) @ [0.2126, 0.7152, 0.0722]
    assert np.all(np.diff(lightness) > 0)


def test_contours_run_along_lines_of_equal_depth():
    ramp = np.tile(np.linspace(0, 1, 400, dtype=np.float32), (100, 1))
    plain = imaging.draw_map(ramp, "xam").astype(int)
    lined = imaging.draw_map(ramp, "xam", contours=10).astype(int)
    changed = np.abs(lined - plain).max(2)[50] > 20
    columns = np.flatnonzero(changed) / 399
    assert set(np.round(columns * 10)) == set(range(1, 10))
    assert np.abs(columns * 10 - np.round(columns * 10)).max() < 0.08


def test_a_cliff_is_drawn_as_one_line():
    step = np.zeros((100, 400), np.float32)
    step[:, 200:] = 1
    plain, lined = (imaging.draw_map(step, "xam", contours=n).astype(int) for n in (0, 20))
    changed = np.flatnonzero(np.abs(lined - plain).max(2)[50] > 20)
    assert 1 <= len(changed) <= 12 and abs(changed.mean() - 200) < 6


def test_an_edge_for_the_toys_is_one_step_without_an_outline():
    # A hill in front of a slope, with the soft edge that an enlarged depth map has.
    y, x = np.mgrid[0:300, 0:400].astype(np.float32)
    behind, before = 0.1 + y / 3000, 0.7 + x / 4000
    share = np.clip((x - 195) / 10, 0, 1)
    depth = behind + (before - behind) * share
    after = imaging.cut(depth)
    assert np.abs(after - np.where(share > 0.5, before, behind))[:, np.abs(x[0] - 200) > 1].max() < 0.02
    assert np.array_equal(after[:, :180], depth[:, :180])  # the strip on both sides stays as it is


def test_relief_grows_near_things_only():
    depth = np.zeros((400, 400), np.float32)
    depth[150:250, 150:250] = 1
    grown = imaging.relief(depth)
    assert grown[200, 150:250].min() > 0.99 and 100 < (grown[200] > 0.5).sum() <= 106


# Refocus


def two_planes(near_colour=None, far_colour=None):
    """Left half near (depth 1), right half far (depth 0)."""
    pixels = noise(400, 200)
    if near_colour:
        pixels[:, :200] = near_colour
    if far_colour:
        pixels[:, 200:] = far_colour
    depth = np.zeros((200, 400), np.float32)
    depth[:, :200] = 1
    return Image.fromarray(pixels), depth, depth  # the third: how much of each point is in front


@pytest.mark.parametrize("focus, sharp, soft", [(1.0, slice(0, 180), slice(230, 400)), (0.0, slice(230, 400), slice(0, 170))])
def test_only_what_is_off_the_focus_plane_is_blurred(focus, sharp, soft):
    # The blur disc is 14 pixels here and a blurred near half spreads over its neighbour, so the seam is left out.
    photo, depth, share = two_planes()
    before, after = np.asarray(photo).astype(int), imaging.refocus(photo, depth, share, focus, 1).astype(int)
    assert np.abs(after[:, sharp] - before[:, sharp]).max() <= 1
    assert after[:, soft].std() < before[:, soft].std() / 4


def test_sharp_subject_does_not_smear_into_the_background():
    photo, depth, share = two_planes((255, 0, 0), (0, 0, 255))
    after = imaging.refocus(photo, depth, share, 1.0, 1)
    assert after[:, 202:, 0].max() <= 2


def test_soft_depth_edges_leave_no_smear_around_the_subject():
    """An enlarged depth map passes slowly from near to far. The background must still keep the subject's colour out."""
    photo, _, share = two_planes((255, 0, 0), (0, 0, 255))
    ramp = np.clip((203 - np.arange(400)) / 6, 0, 1).astype(np.float32)
    after = imaging.refocus(photo, np.tile(ramp, (200, 1)), share, 1.0, 1)
    assert after[:, 203:, 0].max() <= 2 and after[:, :198, 0].min() >= 250


def test_blurred_foreground_spreads_over_the_subject_behind_it():
    photo, depth, share = two_planes((255, 0, 0), (0, 0, 255))
    after = imaging.refocus(photo, depth, share, 0.0, 1)
    assert after[100, 206, 0] > 40


def test_even_colour_stays_even():
    photo = Image.new("RGB", (300, 200), (120, 90, 60))
    depth = np.random.default_rng(1).random((200, 300)).astype(np.float32)
    after = imaging.refocus(photo, depth, depth[::-1], 0.5, 1).astype(int)
    assert np.abs(after - [120, 90, 60]).max() <= 1


def test_a_hair_before_the_wall_stays_sharp():
    """The depth map misses it, the share doesn't. It is as wide as one point and covers it by four fifths."""
    photo, depth, share = two_planes((0, 0, 0), (200, 200, 200))
    pixels, share = np.asarray(photo).copy(), share.copy()
    pixels[:, 206], share[:, 206] = 40, 0.8
    after = imaging.refocus(Image.fromarray(pixels), depth, share, 1.0, 1).astype(int)
    assert after[100, 206, 0] < 110 and after[100, 209, 0] > 170


def test_a_near_thing_out_of_focus_dissolves_at_its_edge():
    """With the lens on the wall behind, the wall shows through the blurred edge of a person, who has no hard outline then."""
    photo, depth, share = two_planes((0, 0, 0), (200, 200, 200))
    row = imaging.refocus(photo, depth, share, 0.0, 1).astype(int)[100, :, 0]
    assert np.abs(np.diff(row)).max() < 40  # of 200 from the person to the wall
    assert row[:180].max() < 10 and row[220:].min() > 190  # and only the edge does
    assert (np.diff(row) >= -1).all()


def test_nothing_shows_through_the_inside_of_a_near_thing():
    """Its points at different distances are blurred by different amounts, which don't add up to exactly 1 in between."""
    photo, depth, share = two_planes((0, 0, 0), (200, 200, 200))
    depth = depth.copy()
    depth[:, :200] = np.where(np.arange(200)[:, None] // 20 % 2, 1, 0.4)
    after = imaging.refocus(photo, depth, share, 0.0, 1)
    assert after[:, :180].max() < 25  # the wall begins at 200 and the blur disc is 14 wide


def test_an_edge_far_behind_the_subject_is_blurred_too():
    """At the edge between two far things the share is 1 on one side as well, and that must not give it the depth of the subject."""
    photo, depth, share = two_planes((0, 0, 0), (200, 200, 200))
    pixels, share = np.asarray(photo).copy(), share.copy()
    pixels[:, 206:216:2], share[:, 206:216] = 40, 1
    after = imaging.refocus(Image.fromarray(pixels), depth, share, 1.0, 1).astype(int)
    assert np.ptp(after[100, 208:214, 0]) < 25


def test_no_strength_changes_nothing():
    photo, depth, share = two_planes()
    assert np.array_equal(imaging.refocus(photo, depth, share, 0.5, 0), np.asarray(photo))


def test_sixteen_bit_depth_survives_saving():
    depth = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(imaging.encode(depth, "png")))), depth)
