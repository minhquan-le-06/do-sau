// What the "Nghịch" view has to know about a scene before it draws: where the ground is, where words can hide, what colour the
// air has. Worked out once per photo from its depth map: { width, height, data, beyond }, data from 0 (far) to 1. The real
// distance of a point is nearly proportional to 1 / (depth + beyond), see beyond() in imaging.py.

export const LENS = 1.2; // focal length of a usual camera, when the photo is 1 tall

/** The ground (or floor, or table) as a slope [across, down, start] of depth over the picture; a flat surface is exactly that.
 *  Tries many triples of points in the lower part and keeps what most points agree with. null: no ground to be seen. */
export function groundPlane({ width, height, data, beyond }) {
  const points = [];
  for (let row = 0; row < 40; row++)
    for (let column = 0; column < 50; column++) {
      const x = (column + 0.5) / 50, y = 0.4 + (0.6 * (row + 0.5)) / 40;
      points.push([x, y, data[Math.floor(y * height) * width + Math.floor(x * width)]]);
    }
  let seed = 1;
  const any = () => points[Math.floor(((seed = (seed * 48271) % 2147483647) / 2147483647) * points.length)];
  const near = ([a, b, c]) => points.filter(([x, y, d]) => Math.abs(a * x + b * y + c - d) < 0.015);
  const under = ([a, b, c]) => points.filter(([x, y, d]) => a * x + b * y + c - d > 0.03 && a * x + b * y + c > 0.03).length;
  let best = [], plane = null;
  for (let i = 0; i < 600; i++) {
    const slope = through(any(), any(), any());
    // Ground faces up, isn't a wall at the side, ends below the top, and nothing in the picture is under it.
    if (!slope || slope[1] < 0.15 || Math.abs(slope[0]) > slope[1] * 0.6 || upright(slope, width / height, beyond) < 0.5) continue;
    if (slope[0] / 2 + slope[1] * 0.75 + slope[2] + beyond < 0) continue;
    const agree = near(slope);
    // And it leads somewhere: a blurred background behind a portrait is flat too, but all at one distance.
    if (agree.length > best.length && range(agree) > 0.2 && under(slope) < points.length * 0.05) [best, plane] = [agree, slope];
  }
  return best.length < points.length * 0.12 ? null : leastSquares(best) ?? plane;
}

function range(points) {
  const depths = points.map(([, , d]) => d).sort((a, b) => a - b);
  return depths[Math.floor(points.length * 0.97)] - depths[Math.floor(points.length * 0.03)];
}

/** How much a flat surface faces up: 1 for the floor before a level camera, 0 for a wall. */
export function upright([across, down, start], aspect, beyond) {
  const x = (across * LENS) / aspect, y = down * LENS;
  return y / Math.hypot(x, y, start + beyond + across / 2 + down / 2);
}

/** The colour of the air, as light: that of the farthest things, paler, and a little brighter than the photo's lighter parts. So fog
 *  is grey-blue on a grey day and dark at night. `rgba` has the photo's pixels, however few, `depth` belongs to the whole photo. */
export function airOf(rgba, across, down, { width, height, data }) {
  const points = [];
  for (let row = 0; row < down; row++)
    for (let column = 0; column < across; column++) {
      const light = [0, 1, 2].map((c) => (rgba[(row * across + column) * 4 + c] / 255) ** 2.2);
      const depth = data[Math.floor(((row + 0.5) / down) * height) * width + Math.floor(((column + 0.5) / across) * width)];
      points.push({ light, depth, bright: brightness(light) });
    }
  const lighter = points.map(({ bright }) => bright).sort((a, b) => a - b)[Math.floor(points.length * 0.8)];
  const far = points.sort((a, b) => a.depth - b.depth).slice(0, Math.ceil(points.length / 5));
  const colour = [0, 1, 2].map((c) => far.reduce((sum, { light }) => sum + light[c], 0) / far.length);
  const own = brightness(colour), wanted = Math.min(0.72, Math.max(0.11, own * 1.1, lighter * 1.1));
  return colour.map((c) => wanted * (0.6 + (0.4 * (c + 0.01)) / (own + 0.01)));
}

const brightness = ([r, g, b]) => 0.21 * r + 0.72 * g + 0.07 * b;

/** Distance of the point that this share of the picture is nearer than, in the units of 1 / (depth + beyond). */
export function distanceTo(share, { data, beyond }) {
  const some = Float32Array.from({ length: 4000 }, (_, i) => data[Math.floor(((i + 0.5) / 4000) * data.length)]).sort();
  return 1 / (some[Math.floor((1 - share) * 3999)] + beyond);
}

/** The depth at which fog begins, so that three fifths of the photo lie in it. Sky counts less: under a wide sky the fog would
 *  otherwise begin at the sky itself and hide nothing. */
export function fogBegins({ data }) {
  const sample = data.length > 4000 ? Float32Array.from({ length: 4000 }, (_, i) => data[Math.floor(((i + 0.5) / 4000) * data.length)]) : data;
  const all = sample.toSorted(), things = all.filter((depth) => depth > 0.03);
  return Math.max(all[Math.floor(all.length * 0.6)], things[Math.floor(things.length * 0.4)] ?? 0);
}

/** A place where writing slips behind something: { y, depth } for a line of letters across the middle. The best one is where
 *  most letters stay in view and there is a clear jump from what lies behind them to what stands in front. */
export function hidingPlace({ width, height, data }) {
  let best = { score: -1 };
  for (let y = 0.2; y < 0.71; y += 0.05) {
    const band = [];
    for (let row = -4; row <= 4; row++)
      for (let column = 0; column < 60; column++)
        band.push(data[Math.floor((y + row * 0.02) * height) * width + Math.floor((0.17 + (0.66 * (column + 0.5)) / 60) * width)]);
    band.sort((a, b) => a - b);
    for (let share = 0.55; share < 0.86; share += 0.05) {
      const behind = band[Math.floor((share - 0.04) * band.length)], front = band[Math.floor((share + 0.04) * band.length)];
      if (front - behind > best.score) best = { score: front - behind, y, depth: (front + behind) / 2 };
    }
  }
  return best;
}

function through([x1, y1, d1], [x2, y2, d2], [x3, y3, d3]) {
  const area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1);
  if (Math.abs(area) < 0.01) return null;
  const a = ((d2 - d1) * (y3 - y1) - (d3 - d1) * (y2 - y1)) / area, b = ((x2 - x1) * (d3 - d1) - (x3 - x1) * (d2 - d1)) / area;
  return [a, b, d1 - a * x1 - b * y1];
}

function leastSquares(points) {
  const n = points.length, [mx, my, md] = [0, 1, 2].map((i) => points.reduce((sum, p) => sum + p[i], 0) / n);
  let xx = 0, xy = 0, yy = 0, xd = 0, yd = 0;
  for (const [x, y, d] of points) {
    xx += (x - mx) ** 2; xy += (x - mx) * (y - my); yy += (y - my) ** 2;
    xd += (x - mx) * (d - md); yd += (y - my) * (d - md);
  }
  const both = xx * yy - xy * xy;
  if (Math.abs(both) < 1e-9) return null;
  const a = (xd * yy - yd * xy) / both, b = (yd * xx - xd * xy) / both;
  return b > 0 ? [a, b, md - a * mx - b * my] : null;
}
