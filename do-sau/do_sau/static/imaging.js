// The same drawing as do_sau/imaging.py, for the version that runs without a server.
// tests/test_do_sau_web.py checks that both give the same pictures. Depth is 0 (farthest) to 1 (nearest).

import { GROUND, joined } from "./pick.js";

export const PALETTES = {
  haido: ["#0a1f3c", "#123f6b", "#2a6f9e", "#64a7c8", "#aed4e3", "#e6ecd9", "#fbeebb"],
  nhiet: ["#07040f", "#38105e", "#7b1d6d", "#bd3655", "#ea6a2d", "#fbb020", "#fcf5a8"],
  xam: ["#000000", "#ffffff"],
};

const clamp = (value, low, high) => (value < low ? low : value > high ? high : value);

// Resizing. `source` holds `channels` numbers per point.

/** Weighted sums along one side, then along the other. `plan` lists, for each new position, where to start and the weights.
 *  `bytes` keeps whole numbers from 0 to 255 at each step, as image libraries do. */
function resample(source, width, height, channels, across, down, bytes) {
  const wide = across.length, tall = down.length;
  const middle = new Float32Array(wide * height * channels);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < wide; x++) {
      const { from, weights } = across[x];
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) sum += weights[k] * source[(y * width + clamp(from + k, 0, width - 1)) * channels + c];
        middle[(y * wide + x) * channels + c] = bytes ? clamp(Math.round(sum), 0, 255) : sum;
      }
    }
  const out = new Float32Array(wide * tall * channels);
  const row = wide * channels;
  for (let y = 0; y < tall; y++) {
    const { from, weights } = down[y];
    for (let k = 0; k < weights.length; k++) {
      const start = clamp(from + k, 0, height - 1) * row, weight = weights[k];
      for (let i = 0; i < row; i++) out[y * row + i] += weight * middle[start + i];
    }
  }
  if (bytes) for (let i = 0; i < out.length; i++) out[i] = clamp(Math.round(out[i]), 0, 255);
  return out;
}

const plan = (size, target, one) => Array.from({ length: target }, (_, i) => one(i, size / target, size));

const cubic = (a) => (t) => {
  t = Math.abs(t);
  return t < 1 ? ((a + 2) * t - (a + 3)) * t * t + 1 : t < 2 ? (((t - 5) * t + 8) * t - 4) * a : 0;
};

/** Smooth enlarging, as OpenCV's INTER_CUBIC. */
const enlarge = (i, scale) => {
  const at = (i + 0.5) * scale - 0.5, from = Math.floor(at) - 1, curve = cubic(-0.75);
  return { from, weights: [0, 1, 2, 3].map((k) => curve(at - from - k)) };
};

const linear = (i, scale) => {
  const at = (i + 0.5) * scale - 0.5, from = Math.floor(at);
  return { from, weights: [1 - (at - from), at - from] };
};

/** Average of everything a new point covers, as OpenCV's INTER_AREA. */
const area = (i, scale) => {
  const low = i * scale, high = low + scale, from = Math.floor(low + 1e-6), weights = [];
  for (let k = from; k < high - 1e-6; k++) weights.push((Math.min(k + 1, high) - Math.max(k, low)) / scale);
  return { from, weights };
};

/** Shrinking without jagged edges, as Pillow's BICUBIC, which is what the model expects. */
const shrink = (i, scale, size) => {
  const wide = Math.max(scale, 1), centre = (i + 0.5) * scale, curve = cubic(-0.5);
  const from = Math.max(0, Math.trunc(centre - 2 * wide + 0.5)), to = Math.min(size, Math.trunc(centre + 2 * wide + 0.5));
  const weights = [];
  for (let k = from; k < to; k++) weights.push(curve((k + 0.5 - centre) / wide));
  const total = weights.reduce((a, b) => a + b, 0);
  return { from, weights: weights.map((w) => w / total) };
};

function resize(source, width, height, channels, newWidth, newHeight, how, bytes = false) {
  return resample(source, width, height, channels, plan(width, newWidth, how), plan(height, newHeight, how), bytes);
}

// The model's input and output

const PATCH = 14;
const MAX_ASPECT = 2;

function pythonRound(value) {
  const low = Math.floor(value), part = value - low;
  return part < 0.5 ? low : part > 0.5 ? low + 1 : low % 2 ? low + 1 : low;
}

export function inputSize(width, height, short) {
  const scale = Math.min(short / Math.min(width, height), (short * MAX_ASPECT) / Math.max(width, height));
  return [width, height].map((side) => Math.max(PATCH, pythonRound((side * scale) / PATCH) * PATCH));
}

/** Pixels (RGBA bytes) to the numbers the model reads. */
export function modelInput({ data, width, height }, short) {
  const [w, h] = inputSize(width, height, short);
  const rgb = new Float32Array(width * height * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) for (let c = 0; c < 3; c++) rgb[j++] = data[i + c];
  const small = resize(rgb, width, height, 3, w, h, shrink, true);
  const mean = [0.485, 0.456, 0.406], spread = [0.229, 0.224, 0.225];
  const values = new Float32Array(3 * w * h);
  for (let i = 0; i < w * h; i++)
    for (let c = 0; c < 3; c++) values[c * w * h + i] = (small[i * 3 + c] / 255 - mean[c]) / spread[c];
  return { values, width: w, height: h };
}

export function normalise(raw) {
  let low = Infinity, high = -Infinity;
  for (const value of raw) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return high - low > 1e-6 ? raw.map((value) => (value - low) / (high - low)) : new Float32Array(raw.length);
}

/** The edges of a depth map made from a large input on the overall shape of one made from the usual input. See settle() in model.py. */
export function settle(fine, broad) {
  const { width, height } = fine, count = width * height;
  const shape = resize(broad.data, broad.width, broad.height, 1, width, height, enlarge);
  const mean = (values) => values.reduce((a, b) => a + b, 0) / count;
  const middle = mean(fine.data), level = mean(shape);
  let both = 0, spread = 0;
  for (let i = 0; i < count; i++) {
    both += (fine.data[i] - middle) * (shape[i] - level);
    spread += (fine.data[i] - middle) ** 2;
  }
  const slope = spread / count > 1e-9 ? both / spread : 0;
  if (slope <= 0) return { data: shape, width, height };
  const data = fine.data.map((value) => (value - middle) * slope + level);
  const [across, down] = [width, height].map((side) => Math.max(1, pythonRound((side * 20) / Math.min(width, height))));
  const bend = resize(resize(shape.map((value, i) => value - data[i]), width, height, 1, across, down, area), across, down, 1, width, height, enlarge);
  for (let i = 0; i < count; i++) data[i] += bend[i];
  return { data, width, height };
}

/** How far away the farthest point is: distances are nearly proportional to 1 / (depth + this). See beyond() in imaging.py. */
export function beyond(raw) {
  let low = Infinity, high = -Infinity;
  for (const value of raw) (low = Math.min(low, value)), (high = Math.max(high, value));
  return high - low > 1e-6 ? 0.03 + (8 * Math.max(low, 0)) / (high - low) : 1;
}

/** Give the scene most of the range when a few very near points would take it. See spread() in imaging.py. */
export function spread(depth) {
  const sorted = Float32Array.from(depth).sort(), at = (sorted.length - 1) * 0.99, low = Math.floor(at);
  const most = sorted[low] + ((sorted[low + 1] ?? sorted[low]) - sorted[low]) * (at - low);
  if (!(most > 0 && most < 0.9)) return depth;
  return depth.map((value) => (value <= most ? (value * 0.9) / most : 0.9 + ((value - most) * 0.1) / (1 - most)));
}

/** First guess at what the photo is of, from a depth map { width, height, data } with one byte per point: the near side of
 *  what is around the middle of the frame, then the average depth of what lies close to that. */
export function subjectDepth({ width, height, data }) {
  const share = new Float64Array(256);
  const near = (value, middle, reach) => Math.exp(-(((value - middle) / reach) ** 2) / 2);
  for (let y = 0; y < height; y += 4)
    for (let x = 0; x < width; x += 4)
      share[data[y * width + x]] += near((x + 0.5) / width, 0.5, 0.16) * near((y + 0.5) / height, 0.55, 0.15);
  const total = share.reduce((a, b) => a + b, 0);
  let guess = 0;
  for (let sum = share[0]; sum < total * 0.8 && guess < 255; ) sum += share[++guess];
  for (let round = 0; round < 3; round++) {
    let sum = 0, weight = 0;
    for (let i = Math.max(0, Math.ceil(guess - 25)); i <= Math.min(255, guess + 25); i++) {
      sum += share[i] * i;
      weight += share[i];
    }
    if (weight) guess = sum / weight;
  }
  return guess / 255;
}

/** Where in the photo that is, x and y from 0 to 1: the point of about that depth closest to the middle. */
export function subjectSpot({ width, height, data }) {
  const depth = subjectDepth({ width, height, data }) * 255;
  let best = [0.5, 0.55], least = Infinity;
  for (let y = 0; y < height; y += 4)
    for (let x = 0; x < width; x += 4) {
      const spot = [(x + 0.5) / width, (y + 0.5) / height];
      const off = Math.hypot(spot[0] - 0.5, spot[1] - 0.55) + Math.max(0, Math.abs(data[y * width + x] - depth) - 8) / 64;
      if (off < least) (least = off), (best = spot);
    }
  return best;
}

/** Bring a depth map, or anything from 0 to 1 that belongs to one, { data, width, height }, to the photo's size. */
export function fitToPhoto(depth, width, height) {
  const data = resize(depth.data, depth.width, depth.height, 1, width, height, enlarge);
  for (let i = 0; i < data.length; i++) data[i] = clamp(data[i], 0, 1);
  return data;
}

// Filters on one number per point

const mirror = (i, size) => {
  if (size === 1) return 0;
  while (i < 0 || i >= size) i = i < 0 ? -i : 2 * size - 2 - i;
  return i;
};

function alongBoth(source, width, height, weights) {
  const reach = weights.length >> 1;
  const middle = new Float32Array(source.length), out = new Float32Array(source.length);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      let sum = 0;
      const inside = x >= reach && x < width - reach;
      for (let k = -reach; k <= reach; k++) sum += weights[k + reach] * source[y * width + (inside ? x + k : mirror(x + k, width))];
      middle[y * width + x] = sum;
    }
  for (let y = 0; y < height; y++)
    for (let k = -reach; k <= reach; k++) {
      const start = mirror(y + k, height) * width, weight = weights[k + reach];
      for (let x = 0; x < width; x++) out[y * width + x] += weight * middle[start + x];
    }
  return out;
}

function gaussian(source, width, height, sigma) {
  const reach = pythonRound(sigma * 4 * 2 + 1) >> 1;
  const weights = Array.from({ length: 2 * reach + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * sigma * sigma)));
  const total = weights.reduce((a, b) => a + b, 0);
  return alongBoth(source, width, height, weights.map((w) => w / total));
}

/** The largest value within `reach` points in every direction. */
function grow(source, width, height, reach) {
  return growLines(growLines(source, width, height, 1, width, reach), height, width, width, 1, reach);
}

/** Along lines of `long` points, `step` apart. Every line is cut into pieces as long as the window, so that a window is always the
 * end of one piece and the beginning of the next, and the largest value of either is known. */
function growLines(source, long, lines, step, next, reach) {
  const size = 2 * reach + 1, all = long + 2 * reach, out = new Float32Array(source.length);
  const fromStart = new Float32Array(all), fromEnd = new Float32Array(all);
  for (let line = 0; line < lines; line++) {
    const value = (i) => (i < reach || i >= long + reach ? 0 : source[line * next + (i - reach) * step]);
    for (let i = 0; i < all; i++) fromStart[i] = i % size ? Math.max(fromStart[i - 1], value(i)) : value(i);
    for (let i = all - 1; i >= 0; i--) fromEnd[i] = i === all - 1 || (i + 1) % size === 0 ? value(i) : Math.max(fromEnd[i + 1], value(i));
    for (let i = 0; i < long; i++) out[line * next + i * step] = Math.max(fromEnd[i], fromStart[i + size - 1]);
  }
  return out;
}

const shrinkAway = (source, width, height, reach) => grow(source.map((v) => 1 - v), width, height, reach).map((v) => 1 - v);

/** At the edges of things: the depth of what stands in front and of what lies behind, for every point. See sides() in imaging.py. */
export function sides(depth, shares, width, height) {
  const reach = Math.max(1, pythonRound(Math.max(width, height) * 0.015));
  const [near, far] = [grow, shrinkAway].map((change) => average(change(depth, width, height, reach), width, height, reach));
  const edge = depth.map((_, i) => clamp((near[i] - far[i]) / 0.1 - 1, 0, 1));
  return [near, far].map((other, behind) => {
    const part = behind ? shares.map((share) => 1 - share) : shares;
    const own = depth.map((value, i) => {
      const at = (value - far[i]) / Math.max(near[i] - far[i], 1e-3);
      return behind ? 1 - at : at;
    });
    const weight = own.map((at, i) => clamp(at * 8 - 6, 0, 1) * part[i] ** 4 * edge[i]);
    const sum = average(weight.map((w, i) => depth[i] * w + other[i] * 0.003), width, height, 2 * reach);
    const whole = average(weight.map((w) => w + 0.003), width, height, 2 * reach);
    const beside = pythonRound(reach * 0.7), sure = part.map((share) => clamp(share * 20 - 18, 0, 1));
    const here = average(sure.map((v, i) => v * clamp(own[i] * 4 - 1.5, 0, 1)), width, height, beside), all = average(sure, width, height, beside);
    return depth.map((value, i) => value + (sum[i] / whole[i] - value) * ((here[i] + 1e-3) / (all[i] + 1e-3)) * edge[i]);
  });
}

/** For the toys: a point at an edge takes the depth that its side has right beside the edge. See cut() in imaging.py. */
export function cut(depth, width, height) {
  const reach = Math.max(1, pythonRound(Math.max(width, height) / 100));
  const near = grow(depth, width, height, reach), far = shrinkAway(depth, width, height, reach);
  const edge = depth.map((_, i) => clamp((near[i] - far[i]) / 0.1 - 1, 0, 1));
  const at = depth.map((value, i) => (value - far[i]) / Math.max(near[i] - far[i], 1e-3));
  const beside = (own, other) => {
    const weight = own.map((share, i) => clamp(1 - share * 6, 0, 1) * edge[i]);
    const sum = average(weight.map((w, i) => depth[i] * w + other[i] * 0.01), width, height, 2 * reach);
    const whole = average(weight.map((w) => w + 0.01), width, height, 2 * reach);
    return sum.map((value, i) => value / whole[i]);
  };
  const behind = beside(at, far), before = beside(at.map((share) => 1 - share), near);
  return depth.map((value, i) => {
    const side = at[i] > 0.5 ? before[i] : behind[i];
    return value + (side - value) * clamp((Math.min(at[i], 1 - at[i]) - 0.05) / 0.1, 0, 1) * edge[i];
  });
}

/** Mean over a square of 2 * reach + 1 points around each point. */
function average(source, width, height, reach) {
  const across = new Float32Array(source.length), out = new Float32Array(source.length), size = 2 * reach + 1;
  for (const [from, to, long, step, lines, next] of [[source, across, width, 1, height, width], [across, out, height, width, width, 1]])
    for (let line = 0; line < lines; line++) {
      const start = line * next, value = (i) => from[start + mirror(i, long) * step];
      let sum = 0;
      for (let i = -reach; i <= reach; i++) sum += value(i);
      for (let i = 0; i < long; i++) {
        to[start + i * step] = sum / size;
        sum += value(i + reach + 1) - value(i - reach);
      }
    }
  return out;
}

export function relief(depth, width, height) {
  const reach = Math.max(1, pythonRound(Math.max(width, height) / 400));
  return gaussian(grow(depth, width, height, reach), width, height, reach * 0.5);
}

// The map

export function paletteTable(name) {
  const stops = PALETTES[name].map((stop) => [1, 3, 5].map((i) => parseInt(stop.slice(i, i + 2), 16)));
  const table = new Float32Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const at = (i / 255) * (stops.length - 1), low = Math.min(Math.floor(at), stops.length - 2);
    for (let c = 0; c < 3; c++) table[i * 3 + c] = stops[low][c] + (stops[low + 1][c] - stops[low][c]) * (at - low);
  }
  return table;
}

export function drawMap(depth, width, height, palette, contours) {
  const table = paletteTable(palette);
  const colour = new Float32Array(width * height * 3);
  for (let i = 0; i < depth.length; i++) {
    const step = pythonRound(depth[i] * 255) * 3;
    for (let c = 0; c < 3; c++) colour[i * 3 + c] = table[step + c];
  }
  if (contours) drawContours(colour, depth, width, height, contours);
  const out = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < depth.length; i++) {
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.floor(colour[i * 3 + c] + 0.5);
    out[i * 4 + 3] = 255;
  }
  return out;
}

function drawContours(colour, depth, width, height, contours) {
  const unit = Math.max(1, Math.max(width, height) / 1400);
  const smooth = gaussian(depth, width, height, 1.6 * unit);
  for (let i = 0; i < smooth.length; i++) smooth[i] *= contours;
  const grey = new Float32Array(depth.length);
  for (let i = 0; i < grey.length; i++) grey[i] = (colour[i * 3] + colour[i * 3 + 1] + colour[i * 3 + 2]) / 3;
  const around = gaussian(grey, width, height, 6 * unit);
  for (let y = 0; y < height; y++) {
    const up = mirror(y - 1, height) * width, here = y * width, below = mirror(y + 1, height) * width;
    for (let x = 0; x < width; x++) {
      const left = mirror(x - 1, width), right = mirror(x + 1, width);
      const dx = smooth[up + right] - smooth[up + left] + 2 * (smooth[here + right] - smooth[here + left]) + smooth[below + right] - smooth[below + left];
      const dy = smooth[below + left] - smooth[up + left] + 2 * (smooth[below + x] - smooth[up + x]) + smooth[below + right] - smooth[up + right];
      const slope = Math.hypot(dx, dy) / 8;
      const value = smooth[here + x], level = pythonRound(value);
      const distance = Math.abs(value - level) / Math.max(slope, 1e-6);
      const half = (level % 5 ? 0.5 : 1.1) * unit;
      const line = level > 0 && level < contours ? clamp(half + 0.5 - distance, 0, 1) : 0;
      const cliff = clamp(slope * unit * 2.5 - 1, 0, 1);
      const ink = line * (1 - cliff) + 0.8 * cliff;
      if (!ink) continue;
      const light = clamp((100 - around[here + x]) / 30, 0, 1) * (1 - cliff);
      for (let c = 0; c < 3; c++) {
        const at = (here + x) * 3 + c, base = colour[at];
        const dark = base * 0.45, bright = base + (255 - base) * 0.45;
        colour[at] = base + (dark + (bright - dark) * light - base) * ink;
      }
    }
  }
}

/** What lies between two depths, with its cover as the fourth number of each point. See cutout() in imaging.py. */
export function cutout(pixels, depth, shares, width, height, low, high, spot, ground, marks = []) {
  const count = depth.length, cover = new Float32Array(count), nearest = new Float32Array(count).fill(low > 0 ? low : -1);
  if (ground)
    for (let i = 0; i < count; i++) {
      const level = (ground[0] * ((i % width) + 0.5)) / width + (ground[1] * (Math.floor(i / width) + 0.5)) / height + ground[2];
      if (level > 0) nearest[i] = Math.max(nearest[i], level + GROUND);
    }
  sides(depth, shares, width, height).forEach((side, behind) => {
    for (let i = 0; i < count; i++) {
      let chosen = clamp((side[i] - nearest[i]) / 0.02 + 0.5, 0, 1);
      if (high < 1) chosen *= clamp((high - side[i]) / 0.02 + 0.5, 0, 1);
      cover[i] += chosen * (behind ? 1 - shares[i] : shares[i]);
    }
  });
  if (spot) {
    const chosen = cover.map((value) => (value > 0.5 ? 1 : 0)), thing = joined(chosen, width, height, ...spot);
    if (thing.includes(1)) {
      const near = grow(Float32Array.from(thing), width, height, Math.max(1, pythonRound(Math.max(width, height) * 0.015))); // soft edges belong to it too
      for (let i = 0; i < count; i++) if (!near[i] || (chosen[i] && !thing[i])) cover[i] = 0;
    }
  }
  for (const [keep, size, ...points] of marks) paint(cover, width, height, keep, size, points);
  const reach = Math.max(1, pythonRound(Math.max(width, height) * 0.015)), rest = cover.map((value) => 1 - value);
  // The colour of either side near every point, mostly from points that are all on it.
  const weights = [cover, rest].map((part) => part.map((value) => value ** 8)), wholes = weights.map((weight) => average(weight, width, height, reach));
  const out = new Uint8ClampedArray(count * 4);
  for (let c = 0; c < 3; c++) {
    const sums = weights.map((weight) => average(weight.map((value, i) => value * pixels[i * 4 + c]), width, height, reach));
    for (let i = 0; i < count; i++) {
      const own = pixels[i * 4 + c], [mine, theirs] = sums.map((sum, k) => (sum[i] + own * 1e-4) / (wholes[k][i] + 1e-4));
      out[i * 4 + c] = Math.floor(clamp(mine + cover[i] * (own - mine * cover[i] - theirs * rest[i]), 0, 255) + 0.5);
    }
  }
  for (let i = 0; i < count; i++) {
    out[i * 4 + 3] = Math.floor(cover[i] * 255 + 0.5);
    if (!out[i * 4 + 3]) out.fill(0, i * 4, i * 4 + 3); // or the old background could be read from the file
  }
  return out;
}

/** One stroke of the brush over the cover. See _painted() in imaging.py. */
function paint(cover, width, height, keep, size, points) {
  const long = Math.max(width, height), radius = size * long, soft = Math.max(1, long * 0.002), last = points.length / 2 - 1;
  const part = new Map(); // row: what the stroke covers there. A stroke crosses itself, but counts only once at every point
  for (let i = 0; i < Math.max(1, last); i++) {
    const next = Math.min(i + 1, last), [x, toX] = [i, next].map((k) => points[2 * k] * width), [y, toY] = [i, next].map((k) => points[2 * k + 1] * height);
    const [dx, dy] = [toX - x, toY - y], [x0, x1] = [Math.min(x, toX) - radius - soft, Math.max(x, toX) + radius + soft + 1].map((at) => clamp(Math.trunc(at), 0, width));
    const [y0, y1] = [Math.min(y, toY) - radius - soft, Math.max(y, toY) + radius + soft + 1].map((at) => clamp(Math.trunc(at), 0, height));
    for (let row = y0; row < y1; row++) {
      if (!part.has(row)) part.set(row, new Float32Array(width));
      const line = part.get(row), down = row + 0.5 - y;
      for (let column = x0; column < x1; column++) {
        const across = column + 0.5 - x, along = clamp((across * dx + down * dy) / Math.max(dx * dx + dy * dy, 1e-9), 0, 1);
        const covered = clamp((radius - Math.hypot(across - along * dx, down - along * dy)) / soft + 0.5, 0, 1);
        if (covered > line[column]) line[column] = covered;
      }
    }
  }
  for (const [row, line] of part)
    for (let column = 0, at = row * width; column < width; column++, at++) cover[at] = keep ? Math.max(cover[at], line[column]) : Math.min(cover[at], 1 - line[column]);
}

// Refocus. See refocus() in imaging.py for why the photo is blurred in layers.

const LINEAR = Float32Array.from({ length: 256 }, (_, i) => (i / 255 <= 0.04045 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4));
// Back from light to bytes by table: fine enough that the result is the same as computing the power each time.
const BYTES = Float32Array.from({ length: 16385 }, (_, i) => {
  const light = (i / 16384) ** 2;
  return 255 * (light <= 0.0031308 ? light * 12.92 : 1.055 * light ** (1 / 2.4) - 0.055);
});

export function refocus(pixels, depth, shares, width, height, focus, strength) {
  const largest = 0.035 * strength * Math.max(width, height), count = depth.length;
  if (largest < 0.5) return new Uint8ClampedArray(pixels);

  const sizes = [0, 1];
  while (sizes.at(-1) < largest) sizes.push(sizes.at(-1) * 1.4 + 0.3);
  const levels = [...sizes.slice(1).reverse().map((s) => -s), ...sizes];
  const used = new Uint8Array(levels.length + 1);
  const [front, behind] = sides(depth, shares, width, height).map((side) =>
    side.map((value) => {
      const offset = value - focus;
      const blur = clamp(Math.sign(offset) * Math.max(Math.abs(offset) - 0.03, 0) * largest, levels[0], levels.at(-1));
      let k = 0;
      while (k < levels.length - 2 && blur >= levels[k + 1]) k++;
      const at = k + (blur - levels[k]) / (levels[k + 1] - levels[k]);
      used[Math.floor(at)] = used[Math.ceil(at)] = 1;
      return at;
    }),
  );

  // What is nearer than the plane in focus is added up. Behind that, a point between two levels is all there at the lower one, and
  // the higher one covers it as far as it is near to that.
  const inFocus = sizes.length - 1;
  const there = (at, index) => (index > inFocus ? clamp(1 - Math.abs(at - index), 0, 1) : at < index + 1 ? clamp(at - index + 1, 0, 1) : 0);
  const out = new Float32Array(count * 4), nearer = new Float32Array(count * 4); // colour and cover
  let widest = 0;
  for (let index = 0; index < levels.length; index++) {
    if (!used[index]) continue;
    let layer = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      const weight = there(front[i], index) * shares[i] + there(behind[i], index) * (1 - shares[i]);
      if (weight <= 0) continue;
      for (let c = 0; c < 3; c++) layer[i * 4 + c] = LINEAR[pixels[i * 4 + c]] * weight;
      layer[i * 4 + 3] = weight;
    }
    if (levels[index]) layer = discBlur(layer, width, height, Math.abs(levels[index]));
    if (index > inFocus) {
      for (let i = 0; i < count * 4; i++) nearer[i] += layer[i];
      widest = levels[index];
      continue;
    }
    for (let i = 0; i < count * 4; i += 4) {
      // What is behind goes on behind the edge of what is in front, so where some of it shows it counts as all there.
      const keep = Math.min(20, 1 / Math.max(out[i + 3], 1e-4)) * (1 - layer[i + 3]);
      for (let c = 0; c < 4; c++) out[i + c] = layer[i + c] + out[i + c] * keep;
    }
  }
  if (widest) {
    // Behind the blurred edge the photo shows nothing of what is there: take the mean of what can be seen of it around.
    const around = discBlur(out, width, height, widest);
    for (let i = 0; i < count * 4; i += 4) {
      const hidden = Math.max(1 - out[i + 3], 0) / Math.max(around[i + 3], 1e-4), cover = nearer[i + 3];
      // No more shows through than can be seen around: the layers of a near thing don't add up to exactly 1 inside it.
      const through = Math.min(Math.max(1 - cover, 0), Math.max(out[i + 3], around[i + 3]));
      for (let c = 0; c < 4; c++) out[i + c] = (out[i + c] + around[i + c] * hidden) * through + nearer[i + c] / Math.max(cover, 1);
    }
  }
  const result = new Uint8ClampedArray(count * 4);
  for (let i = 0; i < count * 4; i += 4) {
    const cover = Math.max(out[i + 3], 1e-4);
    for (let c = 0; c < 3; c++) result[i + c] = Math.floor(BYTES[Math.round(Math.sqrt(clamp(out[i + c] / cover, 0, 1)) * 16384)] + 0.5);
    result[i + 3] = 255;
  }
  return result;
}

function discBlur(layer, width, height, radius) {
  const factor = Math.max(1, Math.floor(radius / 2.5));
  let w = width, h = height;
  if (factor > 1) {
    w = Math.max(1, Math.floor(width / factor));
    h = Math.max(1, Math.floor(height / factor));
    layer = resize(layer, width, height, 4, w, h, area);
    radius /= factor;
  }
  const reach = Math.ceil(radius);
  const taps = [];
  let total = 0;
  for (let y = -reach; y <= reach; y++)
    for (let x = -reach; x <= reach; x++) {
      const weight = clamp(radius + 0.5 - Math.hypot(x, y), 0, 1);
      if (weight) taps.push([x, y, weight]);
      total += weight;
    }
  // Most of a layer is empty, so only the pieces of each row with something in them are spread out.
  const pieces = Array.from({ length: h }, (_, y) => {
    const found = [];
    for (let x = 0; x < w; x++) {
      if (!layer[(y * w + x) * 4 + 3]) continue;
      if (found.length && x - found.at(-1)[1] < 8) found.at(-1)[1] = x + 1;
      else found.push([x, x + 1]);
    }
    return found;
  });
  const out = new Float32Array(layer.length);
  for (const [dx, dy, weight] of taps) {
    const share = weight / total;
    for (let y = 0; y < h; y++) {
      const row = clamp(y + dy, 0, h - 1), from = row * w, to = y * w;
      for (const [start, end] of pieces[row]) {
        const last = Math.min(end, w + dx) * 4;
        for (let k = Math.max(start, dx) * 4; k < last; k++) out[(to - dx) * 4 + k] += share * layer[from * 4 + k];
        // Beyond the picture its last point goes on.
        if (start === 0) for (let x = Math.min(w, -dx) - 1; x >= 0; x--) for (let c = 0; c < 4; c++) out[(to + x) * 4 + c] += share * layer[from * 4 + c];
        if (end === w) for (let x = Math.max(0, w - dx); x < w; x++) for (let c = 0; c < 4; c++) out[(to + x) * 4 + c] += share * layer[(from + w - 1) * 4 + c];
      }
    }
  }
  return factor > 1 ? resize(out, w, h, 4, width, height, linear) : out;
}

// A 16-bit grey PNG, which a browser can't write by itself

export async function greyPng16(depth, width, height) {
  const rows = new Uint8Array(height * (1 + width * 2));
  for (let y = 0, at = 0; y < height; y++) {
    rows[at++] = 0;
    for (let x = 0; x < width; x++) {
      const value = pythonRound(depth[y * width + x] * 65535);
      rows[at++] = value >> 8;
      rows[at++] = value & 255;
    }
  }
  const packed = new Uint8Array(await new Response(new Blob([rows]).stream().pipeThrough(new CompressionStream("deflate"))).arrayBuffer());
  const head = new Uint8Array(13);
  new DataView(head.buffer).setUint32(0, width);
  new DataView(head.buffer).setUint32(4, height);
  head.set([16, 0, 0, 0, 0], 8);
  return new Blob([Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk("IHDR", head), chunk("IDAT", packed), chunk("IEND", new Uint8Array())], { type: "image/png" });
}

const CRC = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n;
});

function chunk(name, body) {
  const bytes = new Uint8Array(body.length + 12), view = new DataView(bytes.buffer);
  view.setUint32(0, body.length);
  bytes.set(new TextEncoder().encode(name), 4);
  bytes.set(body, 8);
  let crc = ~0;
  for (let i = 4; i < bytes.length - 4; i++) crc = CRC[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
  view.setUint32(bytes.length - 4, ~crc);
  return bytes;
}
