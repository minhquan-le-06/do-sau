import numpy as np

from phong_3d import score_others


def test_differences_are_counted_photo_by_photo():
    rng = np.random.default_rng(0)
    base = [(f"set/{k % 7}", f"set/{k}", {"way": rng.random(200), "other way": rng.random(200)}) for k in range(40)]
    halved = [(scene, label, {"way": r["way"] / 2}) for scene, label, r in base][::-1]  # the order must not matter
    said = score_others.paired(halved + [("set/1", "set/unknown", {"way": np.ones(200)})], base, "way")
    assert said["photos"] == 40 and said["median"][2] < 0 and said["p90"][2] < 0
    same = score_others.paired(base, base, "way")
    assert same["median"] == [0, 0, 0] and same["p90"] == [0, 0, 0]
    assert score_others.paired(base, base, "way", "other way")["photos"] == 40
