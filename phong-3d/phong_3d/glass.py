"""Puts panes back into a room. Depth models often look through glass; its frame they do see, and a pane is flat and lies in its frame.

Where the glass is has to be told: by a person who marks it, or by another model."""
import cv2
import numpy as np

SMALLEST = 0.001  # share of the photo; smaller pieces are bottles and gaps
RIM = 0.012  # how wide a strip around the glass counts as its frame, in shares of the photo's width


def pane(z, mask, seed=0, tries=200, close=0.03):
    """1 / z of the plane that most of the strip around this piece of glass lies on, for the whole photo; or None.
    Of two planes with as many points the nearer one is taken, because what is seen beside a pane without a frame lies behind it."""
    height, width = z.shape
    width_of_rim = max(2, round(RIM * width))
    around = cv2.dilate(mask.astype(np.uint8), np.ones((2 * width_of_rim + 1,) * 2, np.uint8)).astype(bool) & ~mask
    places = np.argwhere(around & np.isfinite(z) & (z > 0))
    if len(places) < 50:
        return None
    rows = np.column_stack([places / (height, width), np.ones(len(places))])
    near = 1 / z[places[:, 0], places[:, 1]]
    rng, best, most = np.random.default_rng(seed), None, 0.0
    for _ in range(tries):
        pick = rng.choice(len(places), 3, replace=False)
        try:
            plane = np.linalg.solve(rows[pick], near[pick])
        except np.linalg.LinAlgError:
            continue
        said = rows @ plane
        on = np.abs(near / np.maximum(said, 1e-6) - 1) < close
        behind = near < said * (1 - close)  # part of the strip shows what is behind the pane: that speaks against the plane, but less
        score = on.mean() + 0.5 * behind.mean()
        if on.sum() >= 30 and score > most:
            best, most = on, score
    if best is None:
        return None
    plane = np.linalg.lstsq(rows[best], near[best], rcond=None)[0]
    v, u = np.mgrid[:height, :width]
    return plane[0] * v / height + plane[1] * u / width + plane[2]


def put_back(z, glass):
    """The depth with a flat pane in each piece of `glass`, where the pane is nearer than what the model saw there."""
    z = z.copy()
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(glass.astype(np.uint8))
    for piece in range(1, count):
        if sizes[piece, cv2.CC_STAT_AREA] < SMALLEST * z.size:
            continue
        mask = labels == piece
        near = pane(z, mask)
        if near is None:
            continue
        closer = mask & (near > 1 / np.maximum(z, 1e-6)) & (near < 1 / 0.2)
        z[closer] = 1 / near[closer]
    return z
