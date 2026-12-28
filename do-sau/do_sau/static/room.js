// The room of one photo: places in the photo become points in space and lengths in metres. No drawing here, so that it can be tested in Node.
// Places are shares of the photo, [across, down]. Points are right, down and away from the camera.

export const BENDS = Array.from({ length: 25 }, (_, i) => (i - 12) / 40);
const REACH = 0.005; // of the long side: a person points at the edge of a thing about this well
const STEP = 1.15; // depths around a place that differ by more may belong to two things,
const BROKEN = 0.08; // and do unless they lie on one slanted surface but for this share of their range

const middleOf = (values) => {
  const sorted = Float64Array.from(values).sort(), half = sorted.length >> 1;
  return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
};

/** How far [across, down, depth] are from lying on one plane, on average, in 1 / depth: on a plane that grows evenly across the photo. */
function flat(places) {
  const mean = (what) => places.reduce((sum, place) => sum + what(place), 0) / places.length;
  const x0 = mean(([x]) => x), y0 = mean(([, y]) => y), n0 = mean(([, , z]) => 1 / z);
  const xx = mean(([x]) => (x - x0) ** 2), yy = mean(([, y]) => (y - y0) ** 2), xy = mean(([x, y]) => (x - x0) * (y - y0));
  const xn = mean(([x, , z]) => (x - x0) * (1 / z - n0)), yn = mean(([, y, z]) => (y - y0) * (1 / z - n0)), size = xx * yy - xy * xy || 1;
  const a = (xn * yy - yn * xy) / size, b = (yn * xx - xn * xy) / size;
  return Math.sqrt(mean(([x, y, z]) => (1 / z - n0 - a * (x - x0) - b * (y - y0)) ** 2));
}

export class Room {
  /** `answer`: what the app says about a photo, see room() in server.py. */
  constructor({ width, height, focal, up, front, depth }) {
    Object.assign(this, { width, height, focal, up, front });
    const bytes = typeof depth === "string" ? Uint8Array.from(atob(depth), (c) => c.charCodeAt(0)) : depth;
    this.z = Float32Array.from({ length: width * height }, (_, i) => Math.exp((bytes[2 * i] + 256 * bytes[2 * i + 1] - 32768) / 4000));
    this.middle = middleOf(this.z);
    this.size = 1; // both learnt from the lengths that the person measured
    this.bend = 0;
  }

  /** Depth at a place as the model says it. Beside the edge of a thing it is that of the nearer side: people measure from corner to corner of
   *  things, and what they stand before begins right there. */
  depth([across, down]) {
    const { width, height, z } = this;
    const x = Math.min(width - 1, Math.max(0, Math.floor(across * width))), y = Math.min(height - 1, Math.max(0, Math.floor(down * height)));
    const reach = Math.max(1, Math.round(REACH * Math.max(width, height))), around = [];
    for (let j = Math.max(0, y - reach); j <= Math.min(height - 1, y + reach); j++)
      for (let i = Math.max(0, x - reach); i <= Math.min(width - 1, x + reach); i++) if ((i - x) ** 2 + (j - y) ** 2 <= reach ** 2) around.push([i - x, j - y, z[j * width + i]]);
    const near = Math.min(...around.map(([, , d]) => d)), far = Math.max(...around.map(([, , d]) => d));
    if (far < near * STEP || flat(around) < BROKEN * (1 / near - 1 / far)) return z[y * width + x];
    // Between the two sides the model's depth slides from one to the other. What is there counts for neither.
    const limit = near * (far / near) ** 0.05;
    return around.filter(([, , d]) => d <= limit).reduce((best, one) => (one[0] ** 2 + one[1] ** 2 < best[0] ** 2 + best[1] ** 2 ? one : best))[2];
  }

  /** The depth in metres of something that the model puts at `z`. */
  metres(z) {
    return this.size * z * (z / this.middle) ** this.bend;
  }

  pointAt(place, rawDepth) {
    const z = this.metres(rawDepth);
    return [((place[0] - 0.5) * (this.width / this.height) * z) / this.focal, ((place[1] - 0.5) * z) / this.focal, z];
  }

  point(place) {
    return this.pointAt(place, this.depth(place));
  }

  /** The length of a line [place, place]. */
  length([a, b]) {
    const p = this.point(a), q = this.point(b);
    return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  }

  /** Take the size of the room, and how much the model bent it, from lengths that a person measured: [{ ends: [place, place], true: metres }].
   *  The same as from_lengths() in projects/phong-3d/phong_3d/straight.py, where it is measured how much this helps. */
  learn(known) {
    this.size = 1;
    this.bend = 0;
    if (!known.length) return;
    const pairs = known.map((line) => ({ ends: line.ends.map((place) => [place, this.depth(place)]), true: line.true }));
    let least = Infinity, found;
    for (const bend of BENDS) {
      this.bend = bend;
      const sizes = pairs.map(({ ends: [[a, za], [b, zb]], true: metres }) => {
        const p = this.pointAt(a, za), q = this.pointAt(b, zb);
        return Math.log(Math.max(Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]), 1e-6) / metres);
      });
      const middle = middleOf(sizes);
      const cost = sizes.reduce((sum, size) => sum + Math.abs(size - middle), 0) / 0.05 + 0.5 * (bend / 0.1) ** 2;
      if (cost < least) (least = cost), (found = [bend, Math.exp(-middle)]);
    }
    [this.bend, this.size] = found;
  }
}

/** Metres from what a person types: 2,43 or 2.43 or 2m43 or 2m 43cm or 243 cm or 243. Null if it is none of these. */
export function readMetres(text) {
  const said = text.trim().toLowerCase().replace(/\s+/g, "").replace(",", ".");
  let metres = null;
  const both = said.match(/^(\d+)m(\d{1,2})cm$/);
  const split = !both && said.match(/^(\d+)m(\d{1,3})$/);
  if (both) metres = Number(both[1]) + Number(both[2]) / 100;
  else if (split) metres = Number(`${split[1]}.${split[2]}`);
  else {
    const [, number, unit] = said.match(/^(\d*\.?\d+|\d+\.)(m|cm|mm)?$/) ?? [];
    if (!number) return null;
    // No room is longer than 20 m in a photo like this: such a number without a unit is in centimetres.
    metres = Number(number) * ({ m: 1, cm: 0.01, mm: 0.001 }[unit] ?? (Number(number) > 20 ? 0.01 : 1));
  }
  return metres > 0.01 && metres < 100 ? metres : null;
}
