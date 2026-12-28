"""Joins photos of one room into one 3D room, without being told where the camera stood.

1. Points that two photos share are found by their looks (SIFT).
2. The depth model has given each photo its own small 3D room. With those, two photos with enough shared points tell how one camera stood to the other.
3. All cameras and the size of each photo's room are then adjusted together, until rays to the same point meet and the depths agree.

The gain is that all photos get one size, so a length known in one of them is enough for all. The shape inside each photo stays the model's:
letting it bend here too made it worse on the tuning photos, because photos of a room are mostly taken from nearly the same place."""
import dataclasses
import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from . import geometry

SIDE = 1200  # photos are made this large for finding shared points
ENOUGH = 25  # shared points that agree before two photos count as connected
PIXEL = 1.5 / SIDE  # how well a shared point is placed, in shares of the long side
DEPTH = 0.05  # how well the model's depth is trusted at a single point
SIZE = 0.3  # how far apart the sizes of two photos' rooms usually are
MOST = 150  # shared points of a pair that take part in the adjustment


@dataclasses.dataclass
class View:
    photo: np.ndarray  # grey, 0 to 255
    z: np.ndarray  # the model's depth
    focal: tuple  # in heights
    centre: tuple = (0.5, 0.5)

    def prepare(self):
        height, width = self.photo.shape
        scale = SIDE / max(height, width)
        small = cv2.resize(self.photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points, looks = cv2.SIFT_create(6000, contrastThreshold=0.01).detectAndCompute(small, None)
        self.at = np.array([p.pt for p in points]).reshape(-1, 2) / (small.shape[1], small.shape[0])  # shares of the photo
        self.looks = np.sqrt(looks / np.maximum(looks.sum(1, keepdims=True), 1e-9)) if looks is not None else np.zeros((0, 128), np.float32)
        self.shape = width / height
        self.unit = max(1.0, self.shape)  # the long side in heights
        self.rays = np.column_stack([(self.at[:, 0] - self.centre[0]) * self.shape / self.focal[0], (self.at[:, 1] - self.centre[1]) / self.focal[1], np.ones(len(self.at))])
        row = np.clip((self.at[:, 1] * self.z.shape[0]).astype(int), 0, self.z.shape[0] - 1)
        column = np.clip((self.at[:, 0] * self.z.shape[1]).astype(int), 0, self.z.shape[1] - 1)
        self.depth = self.z[row, column]
        self.calm = ~geometry.edges(self.z)[row, column]  # at the edge of a thing its depth may be that of what lies behind
        return self


def shared(one, other, chunk=256):
    """Places in the lists of points of both photos that look the same, each the best for the other."""
    n, m = len(one.at), len(other.at)
    if min(n, m) < 50:
        return np.zeros((0, 2), int)
    other_t = other.looks.T
    best0 = np.empty(n, dtype=np.intp)
    val0 = np.empty(n, dtype=np.float32)
    val1 = np.empty(n, dtype=np.float32)
    col_max = np.full(m, -np.inf, dtype=np.float32)
    col_argmax = np.zeros(m, dtype=np.intp)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = one.looks[start:end] @ other_t
        top2 = np.argpartition(-block, 1, axis=1)[:, :2]
        local = np.arange(end - start)
        v0 = block[local, top2[:, 0]]
        v1 = block[local, top2[:, 1]]
        swap = v0 < v1
        best0[start:end] = np.where(swap, top2[:, 1], top2[:, 0])
        val0[start:end] = np.where(swap, v1, v0)
        val1[start:end] = np.where(swap, v0, v1)
        blk_argmax = block.argmax(axis=0)
        blk_max = block[blk_argmax, np.arange(m)]
        better = blk_max > col_max
        col_max[better] = blk_max[better]
        col_argmax[better] = start + blk_argmax[better]
    rows = np.arange(n)
    first = np.sqrt(np.maximum(2 - 2 * val0, 0))
    second = np.sqrt(np.maximum(2 - 2 * val1, 0))
    good = (first < 0.8 * second) & (col_argmax[best0] == rows)
    return np.stack([rows[good], best0[good]], 1)


def stand(one, other, pairs):
    """How the second camera stood in the room of the first photo: turn, shift, size of its room against the first, and the points that agree."""
    p = one.rays[pairs[:, 0]] * one.depth[pairs[:, 0], None]
    seen = other.rays[pairs[:, 1]]
    fine = one.calm[pairs[:, 0]] & other.calm[pairs[:, 1]]
    if fine.sum() < ENOUGH:
        return None
    limit = 8 * PIXEL * other.unit / other.focal[1]
    done, turn, shift, _ = cv2.solvePnPRansac(p[fine], seen[fine, :2], np.eye(3), None, iterationsCount=3000, reprojectionError=limit, confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
    if not done:
        return None
    turn = cv2.Rodrigues(turn)[0]
    q = p @ turn.T + shift.ravel()
    ratio = other.depth[pairs[:, 1]] / np.maximum(q[:, 2], 1e-6)
    near = np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 1e-6) - seen[:, :2], axis=1) < limit
    if (near & fine).sum() < ENOUGH:
        return None
    size = np.median(ratio[near & fine])
    agree = near & (q[:, 2] > 0) & (np.abs(np.log(np.maximum(ratio, 1e-6) / size)) < 0.25)
    if agree.sum() < ENOUGH or agree.sum() < 0.25 * len(pairs):
        return None
    return turn, shift.ravel(), size, pairs[agree]


def connect(views):
    """For each pair of photos that share enough: what `stand` found, tried both ways round."""
    found = {}
    for i, j in itertools.combinations(range(len(views)), 2):
        pairs = shared(views[i], views[j])
        if len(pairs) < ENOUGH:
            continue
        there, back = stand(views[i], views[j], pairs), stand(views[j], views[i], pairs[:, ::-1])
        if there and back:  # both must work, and say the same
            turn, shift, size, points = there
            if np.degrees(Rotation.from_matrix(back[0] @ turn).magnitude()) < 8:
                found[i, j] = there
    return found


def chain(count, links):
    """Cameras of each group of connected photos, by going along the best links first: photo -> (turn, shift, size), room to camera.
    A list with the largest group first. How two groups lie to each other is not known, so they stay apart."""
    group = list(range(count))
    root = lambda i: i if group[i] == i else root(group[i])
    best = []
    for (i, j), link in sorted(links.items(), key=lambda item: -len(item[1][3])):
        if root(i) != root(j):
            group[root(i)] = root(j)
            best.append((i, j, link))
    roots = [root(i) for i in range(count)]
    whole = sorted({r for r in roots if roots.count(r) > 1}, key=lambda r: (-roots.count(r), r))
    return [place([i for i in range(count) if roots[i] == r], links, best) for r in whole]


def place(members, links, best):
    """Cameras of one group."""
    score = {i: sum(len(link[3]) for pair, link in links.items() if i in pair) for i in members}
    placed = {max(score, key=score.get): (np.eye(3), np.zeros(3), 1.0)}
    while len(placed) < len(members):
        for i, j, (turn, shift, size, _) in best:
            # In the room of photo i: camera j at (turn, shift), its own depths `size` times too large.
            if i in placed and j not in placed:
                t, s, k = placed[i]
                placed[j] = turn @ t, turn @ s + shift / k, k * size
            elif j in placed and i not in placed:
                t, s, k = placed[j]
                own = k / size
                placed[i] = turn.T @ t, turn.T @ (s - shift / own), own
    return placed


def adjust(views, placed, links):
    """All cameras and sizes together. Returns for each photo the turn, the shift and the depth in the units of the room."""
    order = sorted(placed)
    where = {photo: k for k, photo in enumerate(order)}
    a, b, first, second = [], [], [], []
    rng = np.random.default_rng(0)
    for (i, j), (*_, points) in links.items():
        if i in where and j in where:
            points = points[rng.permutation(len(points))[:MOST]]
            first += [where[i]] * len(points)
            second += [where[j]] * len(points)
            a.append(points[:, 0])
            b.append(points[:, 1])
    first, second = np.array(first), np.array(second)
    per = [(i, j) for i, j in links if i in where and j in where]
    take = lambda name, side, lists: np.concatenate([getattr(views[pair[side]], name)[rows] for pair, rows in zip(per, lists)])
    ray_a, ray_b = take("rays", 0, a), take("rays", 1, b)
    deep_a, deep_b = np.log(take("depth", 0, a)), np.log(take("depth", 1, b))
    pixel = np.array([PIXEL * views[photo].unit / views[photo].focal[1] for photo in order])
    n, m = len(order), len(first)
    start = np.concatenate([np.concatenate([Rotation.from_matrix(placed[p][0]).as_rotvec(), placed[p][1], [-np.log(placed[p][2])]]) for p in order])
    sizes = start.reshape(n, 7)[:, 6]
    start = np.concatenate([start, deep_a + sizes[first]])

    def residuals(x):
        cameras, depth = x[: 7 * n].reshape(n, 7), np.exp(x[7 * n :])
        turn = Rotation.from_rotvec(cameras[:, :3])
        room = turn[first].inv().apply(ray_a * depth[:, None] - cameras[first, 3:6])
        q = turn[second].apply(room) + cameras[second, 3:6]
        ahead = np.maximum(q[:, 2], 0.01)
        meet = (q[:, :2] / ahead[:, None] - ray_b[:, :2]) / pixel[second, None]
        own_a = deep_a + cameras[first, 6]
        own_b = deep_b + cameras[second, 6]
        soft = lambda r: np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r**2) - 1))  # a wrong match pulls only a little
        depths = np.concatenate([(np.log(depth) - own_a), (np.log(ahead) - own_b)]) / DEPTH
        # The first camera stays where it is. Only sizes against each other count, so their mean stays 0 up to the usual spread.
        fixed = np.concatenate([(cameras[0, :6]) * 1e3, [cameras[:, 6].mean() * 1e3], (cameras[:, 6] - cameras[:, 6].mean()) / SIZE])
        return np.concatenate([soft(meet).ravel(), soft(depths), fixed])

    # Which numbers each residual depends on, so that the slopes can be found in few steps.
    known = lil_matrix((4 * m + 7 + n, 7 * n + m), dtype=int)
    rows = np.arange(m)
    for k in range(7):
        for r in (2 * rows, 2 * rows + 1, 3 * m + rows):
            known[r, 7 * first + k] = 1
            known[r, 7 * second + k] = 1
        known[2 * m + rows, 7 * first + k] = 1
    for r in (2 * rows, 2 * rows + 1, 2 * m + rows, 3 * m + rows):
        known[r, 7 * n + rows] = 1
    known[4 * m : 4 * m + 6, :7] = 1
    known[4 * m + 6 :, 7 * np.arange(n) + 6] = 1
    start[: 7 * n].reshape(n, 7)[:, 3:6] *= np.exp(-sizes.mean())  # the room's unit: the mean size of the photos' rooms
    start[: 7 * n].reshape(n, 7)[:, 6] -= sizes.mean()
    start[7 * n :] -= sizes.mean()
    start = to_first(start, n)
    found = least_squares(residuals, start, jac_sparsity=known.tocsr(), x_scale="jac", max_nfev=60, tr_solver="lsmr").x
    cameras = found[: 7 * n].reshape(n, 7)
    result = {}
    for k, photo in enumerate(order):
        view, camera = views[photo], cameras[k]
        z = view.z * np.exp(camera[6])
        result[photo] = Rotation.from_rotvec(camera[:3]).as_matrix(), camera[3:6].copy(), z.astype(np.float32)
    return result


def to_first(x, n):
    """The same cameras, seen from the first one."""
    x = x.copy()
    cameras = x[: 7 * n].reshape(n, 7)
    turn, shift = Rotation.from_rotvec(cameras[0, :3]).as_matrix(), cameras[0, 3:6].copy()
    for camera in cameras:
        t = Rotation.from_rotvec(camera[:3]).as_matrix() @ turn.T
        camera[3:6] = camera[3:6] - t @ shift
        camera[:3] = Rotation.from_matrix(t).as_rotvec()
    return x


def join(views):
    """The whole way: for each group of photos that hang together photo -> (turn, shift, depth), the largest group first. Empty if none do."""
    views = [view.prepare() for view in views]
    links = connect(views)
    return [adjust(views, placed, links) for placed in chain(len(views), links)]
