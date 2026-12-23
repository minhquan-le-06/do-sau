// What a photo doesn't show: the strip behind each near thing, which the tilted relief uncovers. It is made up from the
// farther surroundings: the photo mirrored at the strip's edge, and a soft blend of what is around where the mirror shows a
// near thing again. That is enough, because only narrow strips of it are ever seen.

const EDGE = 0.06; // a jump of depth this large within a few points is the edge of a thing, not a slope

/** `rgba` has 4 bytes per point, `depth` a number from 0 (far) to 1. Returns the same two with the near things' rims replaced. */
export function behind(rgba, depth, width, height) {
  const reach = Math.max(2, Math.round(Math.max(width, height) * 0.08));
  const low = lowest(depth, width, height, 2), high = lowest(depth.map((d) => -d), width, height, 2); // high is turned around
  const edges = (side) => side.map((value, i) => (-high[i] - low[i] > EDGE ? value : 2));
  // From the farthest to the nearest side of the edges around a point: it has to go if it, or a point right beside it, is in
  // the nearer half of that.
  const from = lowest(edges(low), width, height, reach), to = lowest(edges(high), width, height, reach);
  const hidden = depth.map((_, i) => (from[i] < 2 && -high[i] > (from[i] - to[i]) / 2 ? 1 : 0));

  let level = { width, height, data: new Float32Array(width * height * 5) }; // red, green, blue, depth, and how much is known
  for (let i = 0; i < width * height; i++) {
    if (hidden[i]) continue;
    for (let c = 0; c < 3; c++) level.data[i * 5 + c] = rgba[i * 4 + c];
    level.data[i * 5 + 3] = depth[i];
    level.data[i * 5 + 4] = 1;
  }
  // Shrink by halves, so that what is known reaches across the gaps, then go back and fill each size from the smaller one.
  const levels = [level];
  while (level.width * level.height > 1) levels.push((level = half(level)));
  for (let i = levels.length - 2; i >= 0; i--) fill(levels[i], levels[i + 1]);

  const colours = new Uint8ClampedArray(rgba), depths = new Float32Array(depth);
  if (levels.at(-1).data[4] > 0) {
    const seen = nearest(hidden, width, height);
    for (let i = 0; i < width * height; i++) {
      if (!hidden[i]) continue;
      depths[i] = Math.min(depth[i], levels[0].data[i * 5 + 3]);
      const x = 2 * (seen[i] % width) - (i % width), y = 2 * Math.floor(seen[i] / width) - Math.floor(i / width), mirrored = y * width + x;
      const usable = x >= 0 && y >= 0 && x < width && y < height && !hidden[mirrored];
      for (let c = 0; c < 3; c++) colours[i * 4 + c] = usable ? rgba[mirrored * 4 + c] : levels[0].data[i * 5 + c];
    }
  }
  return { rgba: colours, depth: depths };
}

/** For each hidden point the closest one that isn't. Two sweeps that hand the best find on to the neighbours. */
function nearest(hidden, width, height) {
  const best = Int32Array.from(hidden, (h, i) => (h ? -1 : i)), away = Float32Array.from(hidden, (h) => (h ? Infinity : 0));
  const ask = (i, x, y, dx, dy) => {
    if (x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) return;
    const find = best[i + dy * width + dx];
    if (find < 0) return;
    const square = (x - (find % width)) ** 2 + (y - Math.floor(find / width)) ** 2;
    if (square < away[i]) {
      away[i] = square;
      best[i] = find;
    }
  };
  for (const way of [1, -1])
    for (let k = 0; k < hidden.length; k++) {
      const i = way > 0 ? k : hidden.length - 1 - k, x = i % width, y = Math.floor(i / width);
      if (hidden[i]) for (const [dx, dy] of [[-1, 0], [0, -1], [-1, -1], [1, -1]]) ask(i, x, y, dx * way, dy * way);
    }
  return best;
}

/** The least value within `reach` points to each side. One pass that keeps only the candidates that can still win. */
function lowest(source, width, height, reach) {
  const middle = new Float32Array(source.length), out = new Float32Array(source.length);
  const waiting = new Int32Array(Math.max(width, height));
  for (const [from, to, count, step, lines, next] of [[source, middle, width, 1, height, width], [middle, out, height, width, width, 1]])
    for (let line = 0; line < lines; line++) {
      const start = line * next;
      let first = 0, end = 0;
      for (let i = 0; i < count + reach; i++) {
        if (i < count) {
          while (end > first && from[start + waiting[end - 1] * step] >= from[start + i * step]) end--;
          waiting[end++] = i;
        }
        if (i < reach) continue;
        while (waiting[first] < i - 2 * reach) first++;
        to[start + (i - reach) * step] = from[start + waiting[first] * step];
      }
    }
  return out;
}

/** Half the size. Colours stay multiplied by how much is known, and what is known counts fully from a quarter up. */
function half({ width, height, data }) {
  const w = Math.ceil(width / 2), h = Math.ceil(height / 2), out = new Float32Array(w * h * 5);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) for (let c = 0; c < 5; c++) out[((y >> 1) * w + (x >> 1)) * 5 + c] += data[(y * width + x) * 5 + c];
  for (let i = 0; i < out.length; i += 5) {
    const known = out[i + 4];
    if (known > 1) for (let c = 0; c < 5; c++) out[i + c] /= known;
  }
  return { width: w, height: h, data: out };
}

/** Complete `level` from the smaller, already complete one. */
function fill(level, small) {
  const { width, height, data } = level;
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 5, missing = 1 - data[i + 4];
      if (missing <= 0) continue;
      const u = Math.min(Math.max(x / 2 - 0.25, 0), small.width - 1), v = Math.min(Math.max(y / 2 - 0.25, 0), small.height - 1);
      const left = Math.floor(u), top = Math.floor(v), right = Math.min(left + 1, small.width - 1), bottom = Math.min(top + 1, small.height - 1);
      const at = [(top * small.width + left) * 5, (top * small.width + right) * 5, (bottom * small.width + left) * 5, (bottom * small.width + right) * 5];
      const share = [(1 - u + left) * (1 - v + top), (u - left) * (1 - v + top), (1 - u + left) * (v - top), (u - left) * (v - top)];
      for (let c = 0; c < 5; c++) for (let k = 0; k < 4; k++) data[i + c] += missing * share[k] * small.data[at[k] + c];
    }
}
