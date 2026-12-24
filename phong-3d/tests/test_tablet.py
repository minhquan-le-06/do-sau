"""Turning tablet captures into bench photos, on made-up numbers."""
import types

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from phong_3d import data, tablet


def test_a_written_photo_reads_back_in_metres(tmp_path):
    metres = np.linspace(0.5, 9, 480 * 640, dtype=np.float32).reshape(480, 640)
    metres[:10] = 0  # the laser saw nothing here
    tablet.write_photo(tmp_path / "7", Image.new("RGB", (640, 480)), metres, np.array([[500, 0, 330], [0, 500, 230], [0, 0, 1.0]]), {})
    room = data.read_room(tmp_path / "7", "tablet-test", "x")
    assert np.isnan(room.z[:10]).all() and np.allclose(room.z[10:], metres[10:], rtol=2e-4)
    assert room.focal == pytest.approx((500 / 480, 500 / 480)) and room.centre == pytest.approx((330 / 640, 230 / 480))


def test_only_level_views_count_as_photos_of_a_room():
    # A camera that looks along the world's y with z up: right is x, down is -z.
    level = Rotation.from_matrix(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]))
    turn = lambda axis, degrees: (level * Rotation.from_euler(axis, degrees, degrees=True)).as_quat()
    assert tablet.held_level(level.as_quat()) and tablet.held_level(turn("y", 120))  # any compass direction
    assert tablet.held_level(turn("x", 25)) and not tablet.held_level(turn("x", 45)) and not tablet.held_level(turn("x", -45))
    assert tablet.held_level(turn("z", 10)) and not tablet.held_level(turn("z", 30)) and not tablet.held_level(turn("z", 180))


def test_close_ups_and_thin_scans_are_left_out():
    room = np.linspace(1, 4, 10000).reshape(100, 100)
    assert tablet.shows_a_room(room)
    assert not tablet.shows_a_room(room / 3)
    assert not tablet.shows_a_room(np.where(np.arange(100) < 60, 0, room))


def test_rooms_are_drawn_the_same_way_each_time_and_one_capture_each():
    table = [{"fold": "Validation", "visit_id": str(i // 3), "video_id": str(i)} for i in range(30)] + [{"fold": "Validation", "visit_id": "NA", "video_id": "99"}]
    there = {str(i) for i in range(1, 30)} | {"99"}
    chosen = tablet.choose(there, table, "Validation", 6)
    assert chosen == tablet.choose(there, table, "Validation", 6) and len({room for room, _ in chosen}) == 6
    assert all(int(video) // 3 == int(room) and video != "0" for room, video in chosen)
    assert tablet.choose(there, table, "Training", 6) == []


def test_a_cell_gives_its_own_numbers_only():
    rows = types.SimpleNamespace(values=types.SimpleNamespace(values=np.arange(100), flatten=lambda: np.arange(3)))
    assert tablet.plain(rows).tolist() == [0, 1, 2]
