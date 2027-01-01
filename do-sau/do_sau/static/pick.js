// For the "Tách nền" view: where the thing that was clicked ends, found on the page from the depth map alone.

export const GROUND = 0.03; // what stands out less than this from the floor or table counts as part of it; as in imaging.py
const LONG = 128; // points along the long side that are looked at

/** Nearest point of a list of chosen ones, and all that hang together with it. Returns 1 for these. */
export function joined(chosen, width, height, x, y) {
  const column = Math.min(Math.trunc(x * width), width - 1), row = Math.min(Math.trunc(y * height), height - 1);
  let from = -1, least = Infinity;
  for (let i = 0; i < chosen.length; i++) {
    if (!chosen[i]) continue;
    const away = ((i % width) - column) ** 2 + (Math.floor(i / width) - row) ** 2;
    if (away < least) (least = away), (from = i);
  }
  const thing = new Uint8Array(chosen.length);
  if (from < 0) return thing;
  const waiting = [from];
  thing[from] = 1;
  while (waiting.length) {
    const i = waiting.pop(), at = i % width;
    for (const next of [at > 0 ? i - 1 : -1, at < width - 1 ? i + 1 : -1, i - width, i + width])
      if (next >= 0 && next < chosen.length && chosen[next] && !thing[next]) (thing[next] = 1), waiting.push(next);
  }
  return thing;
}

/** The depth behind which to cut, so that the thing at x, y (0 to 1) comes out whole: of all limits behind it, the one at whose
 *  rim the depth drops most. `depth`: { width, height, data } with one byte per point; `ground`: [across, down, start] or null. */
export function backOf(depth, x, y, ground) {
  const scale = Math.min(1, LONG / Math.max(depth.width, depth.height));
  const [width, height] = [depth.width, depth.height].map((side) => Math.max(1, Math.round(side * scale)));
  const at = (i) => Math.floor(((Math.floor(i / width) + 0.5) * depth.height) / height) * depth.width + Math.floor((((i % width) + 0.5) * depth.width) / width);
  const d = Float32Array.from({ length: width * height }, (_, i) => depth.data[at(i)] / 255);
  const lies = d.map((value, i) => {
    const level = ground ? (ground[0] * ((i % width) + 0.5)) / width + (ground[1] * (Math.floor(i / width) + 0.5)) / height + ground[2] : 0;
    return level > 0 && value < level + GROUND ? 1 : 0;
  });
  const here = d[Math.min(Math.trunc(y * height), height - 1) * width + Math.min(Math.trunc(x * width), width - 1)];
  const scores = [];
  for (let limit = 0.02; limit < here - 0.01; limit += 0.02) {
    const thing = joined(d.map((value, i) => (value > limit && !lies[i] ? 1 : 0)), width, height, x, y);
    let size = 0, rim = 0, drop = 0;
    for (let i = 0; i < thing.length; i++) {
      if (!thing[i]) continue;
      size++;
      const column = i % width, row = Math.floor(i / width);
      for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const nx = column + dx, ny = row + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height || thing[ny * width + nx] || lies[ny * width + nx]) continue;
        const inner = clampTo(column - dx, width) + clampTo(row - dy, height) * width, outer = clampTo(nx + dx, width) + clampTo(ny + dy, height) * width;
        rim++;
        drop += Math.min(Math.max(d[inner] - d[outer], 0), 0.25);
      }
    }
    const share = size / thing.length;
    scores.push({ limit, score: rim && share > 0.002 && share < 0.9 ? drop / rim : 0 });
  }
  const best = Math.max(0, ...scores.map(({ score }) => score));
  if (!best) return Math.max(0, here - 0.1);
  const good = scores.filter(({ score }) => score > best * 0.93);
  return good[Math.floor(good.length / 2)].limit;
}

/** A line x, y, x, y, ... (0 to 1) without the points that lie closer than `slack` to the straight way between their neighbours. */
export function withoutStraight(points, width, height, slack) {
  const last = points.length / 2 - 1, kept = new Set([0, last]), parts = [[0, last]];
  while (parts.length) {
    const [from, to] = parts.pop(), [x, y] = [points[2 * from] * width, points[2 * from + 1] * height];
    const [dx, dy] = [points[2 * to] * width - x, points[2 * to + 1] * height - y];
    let most = slack, furthest = 0;
    for (let i = from + 1; i < to; i++) {
      const [px, py] = [points[2 * i] * width - x, points[2 * i + 1] * height - y], along = Math.min(Math.max((px * dx + py * dy) / Math.max(dx * dx + dy * dy, 1e-9), 0), 1);
      const away = Math.hypot(px - along * dx, py - along * dy);
      if (away > most) (most = away), (furthest = i);
    }
    if (furthest) kept.add(furthest), parts.push([from, furthest], [furthest, to]);
  }
  return points.filter((_, i) => kept.has(i >> 1));
}

const clampTo = (i, size) => Math.min(Math.max(i, 0), size - 1);
