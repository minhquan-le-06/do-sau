// Draws the "Nghịch" view: lamps, writing, water, fog, snow and sound waves placed inside the photo by its depth.
// Everything can be on at once. Two passes: first the scene with its lamps and writing, then what lies in front of it,
// because water has to mirror the lit scene. Depth is 0 (farthest) to 1 (nearest); positions are 0..1 from the top left.

export const LAMPS = 6;
const WAVES = 4;

const VERTEX = `#version 300 es
out vec2 uv;
void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; // one triangle that covers everything
  uv = vec2(corner.x, 1.0 - corner.y);
  gl_Position = vec4(corner * 2.0 - 1.0, 0, 1);
}`;

const SHARED = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 result;
uniform sampler2D depthMap, writing;
uniform vec2 grain;              // size of one point of the depth map
uniform float aspect, time, night;
uniform vec4 lamps[${LAMPS}];    // where, and how bright (0: off)
uniform vec3 lampColours[${LAMPS}];
uniform float writingDepth;      // -1: nothing written
uniform vec3 writingColour;
const float RELIEF = 0.6;        // how far the nearest thing stands out, when the photo is 1 tall

float depthAt(vec2 p) { return textureLod(depthMap, p, 0.0).r; }
vec3 place(vec2 p, float depth) { return vec3(p.x * aspect, p.y, depth * RELIEF); }
float hash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
/** How much of the writing shows at p: only where the photo is farther away than the writing. */
float written(vec2 p, float depth) {
  return writingDepth < 0.0 ? 0.0 : texture(writing, p).a * smoothstep(-0.004, 0.012, writingDepth - depth);
}`;

const SCENE = `${SHARED}
uniform sampler2D photo;

vec3 facing(vec2 p) {
  vec3 sum = vec3(0);
  for (int i = 1; i <= 2; i++) {
    vec2 e = grain * (i == 1 ? 2.0 : 6.0);
    vec2 slope = vec2(depthAt(p + vec2(e.x, 0)) - depthAt(p - vec2(e.x, 0)), depthAt(p + vec2(0, e.y)) - depthAt(p - vec2(0, e.y)));
    slope *= RELIEF / (2.0 * vec2(e.x * aspect, e.y));
    sum += normalize(vec3(-slope * min(1.0, 2.5 / max(length(slope), 1e-4)), 1));
  }
  return normalize(sum);
}

/** 1 where the lamp is seen from the surface, 0 where something stands between. */
float reached(vec3 from, vec3 lamp, float start) {
  float light = 1.0;
  for (int i = 0; i < 26; i++) {
    float t = (float(i) + start) / 26.0;
    vec3 at = mix(from, lamp, t);
    float above = depthAt(vec2(at.x / aspect, at.y)) * RELIEF - at.z;
    // Things are taken to be a hand's breadth thick, so a lamp far behind one still lights what is around it.
    light = min(light, 1.0 - smoothstep(0.006, 0.03 + 0.06 * t, above) * (1.0 - smoothstep(0.16, 0.26, above)));
  }
  return light;
}

void main() {
  float depth = depthAt(uv);
  vec3 colour = pow(texture(photo, uv).rgb, vec3(2.2));
  vec3 light = mix(vec3(1), vec3(0.028, 0.040, 0.078), night);
  vec3 onWriting = light;
  vec3 here = place(uv, depth), front = facing(uv);
  float start = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  for (int i = 0; i < ${LAMPS}; i++) {
    if (lamps[i].w <= 0.0) continue;
    vec3 lamp = place(lamps[i].xy, lamps[i].z);
    vec3 way = lamp - here;
    float away = dot(way, way);
    float falls = max(dot(front, way) / sqrt(away + 1e-4), 0.0) * 0.8 + 0.2 * smoothstep(-0.05, 0.05, way.z + 0.03);
    vec3 power = lampColours[i] * lamps[i].w / (0.06 + away * 5.5);
    light += power * falls * reached(here + front * 0.006, lamp, start) * 0.95;
    vec3 flat_ = lamp - place(uv, writingDepth);
    onWriting += lampColours[i] * lamps[i].w / (0.06 + dot(flat_, flat_) * 5.5) * 0.4;
  }
  colour *= light;
  if (writingDepth >= 0.0) { // a soft shadow around the writing, so that white words show on a white sky
    vec2 size = vec2(textureSize(writing, 0));
    float shadow = textureLod(writing, uv, log2(max(size.x, size.y) / 100.0)).a;
    colour *= 1.0 - 0.5 * shadow * smoothstep(-0.004, 0.012, writingDepth - depth);
  }
  colour = mix(colour, writingColour * max(onWriting, vec3(0.7)), written(uv, depth));
  result = vec4(sqrt(colour * 0.25), 1); // room for light above white
}`;

const FRONT = `${SHARED}
uniform sampler2D scene;
uniform vec3 ground;             // inverse depth of the ground: x * across + y * down + z
uniform float level;             // how far the water has risen towards the eye, 0..1
uniform float fog, fogStart;
uniform float snow, rain, drift, wind; // drift: how far the wind has carried the snow by now
uniform vec4 waves[${WAVES}];    // where each sound wave began, and its age in seconds (below 0: none)
const float BEYOND = 0.05;       // inverse depth of "farthest", so that it is far away but not endless

vec3 lit(vec2 p) { vec3 c = texture(scene, vec2(p.x, 1.0 - p.y)).rgb; return c * c * 4.0; }
float farness(float depth) { return (1.0 / (depth + 0.12) - 0.893) / 7.44; }
vec3 lampAir(vec3 at, float spread) {
  vec3 sum = vec3(0);
  for (int i = 0; i < ${LAMPS}; i++) {
    if (lamps[i].w <= 0.0) continue;
    vec3 way = place(lamps[i].xy, lamps[i].z) - at;
    sum += lampColours[i] * lamps[i].w / (1.0 + dot(way, way) * spread);
  }
  return sum;
}

/** Where the water has the depth of the photo at p. */
float lineAt(vec2 p) { return ((depthAt(p) + BEYOND) * (1.0 - level) - BEYOND - ground.x * p.x - ground.z) / ground.y; }

/** Water: a plane parallel to the ground, which in inverse depth is a straight slope over the picture. */
void pour(inout vec3 colour, inout float depth) {
  float slope = dot(ground, vec3(uv, 1)) + BEYOND;
  float surface = slope / (1.0 - level) - BEYOND;
  if (level <= 0.0 || slope < 0.004 || surface <= depth) return;
  float away = 1.0 / (surface + BEYOND), behind = 1.0 / (depth + BEYOND);
  vec2 spot = vec2((uv.x - 0.5) * aspect, 1.0) * away;
  float height = 1.0 - level;
  vec2 wave = vec2(noise(vec3(spot * 9.0, time * 0.7)), noise(vec3(spot * 9.0 + 40.0, time * 0.8))) - 0.5;
  wave += 0.5 * (vec2(noise(vec3(spot * 23.0, time)), noise(vec3(spot * 23.0 + 40.0, time * 1.1))) - 0.5);
  wave *= 1.0 / (1.0 + away * 0.35);

  float thick = behind / away - 1.0;
  vec3 deep = vec3(0.012, 0.075, 0.095) * mix(1.0, 0.12, night) + lampAir(place(uv, surface), 14.0) * vec3(0.01, 0.025, 0.03);
  vec3 under = lit(uv + wave * 0.022 * min(thick * 4.0, 1.0));
  under = mix(deep, under * vec3(0.62, 0.86, 0.90), exp(-thick * 3.2));

  // Mirror: walk up the picture for the point whose image in the water falls here. The image of a point of depth D lies as
  // far below the line where the water has depth D as the point lies above it.
  vec2 from = uv + wave * vec2(0.012, 0.030);
  vec3 mirrored = vec3(0);
  float last = from.y, found = 0.0;
  for (int i = 1; i <= 44; i++) {
    float y = from.y * (1.0 - float(i) / 44.0);
    float line = lineAt(vec2(from.x, y));
    if (y > line || 2.0 * line - y < from.y) { last = y; continue; } // still under water, or its image lies higher
    for (int k = 0; k < 5; k++) { // the exact place is between this step and the last one
      float middle = mix(y, last, 0.5);
      float at = lineAt(vec2(from.x, middle));
      if (middle <= at && 2.0 * at - middle >= from.y) y = middle; else last = middle;
    }
    // Under the edge of something near, the water shows a side of it that the photo doesn't have: go back up from the edge.
    float edge = y - 2.5 * grain.y, missing = max(2.0 * lineAt(vec2(from.x, edge)) - edge - from.y - 0.03, 0.0);
    mirrored = lit(vec2(from.x, max(y - missing * 0.7, 0.0)));
    found = 1.0;
    break;
  }
  if (found == 0.0) { // what should show lies above the photo: go back down from its upper edge
    mirrored = lit(vec2(from.x, clamp((from.y - 2.0 * lineAt(vec2(from.x, 0.0))) * 0.7, 0.0, 1.0)));
  }
  float grazing = exp(-slope / max(height, 0.05) * 1.6);
  colour = mix(under, mirrored, clamp(0.16 + 0.62 * grazing + wave.y * 0.25, 0.0, 0.9));
  float shore = smoothstep(0.05, 0.0, thick) * smoothstep(0.35, 0.65, noise(vec3(spot * 30.0, time * 0.6)));
  colour += shore * 0.35 * mix(1.0, 0.1, night);
  depth = surface;
}

void fall(inout vec3 colour, float depth) {
  vec2 at = vec2(uv.x * aspect, uv.y);
  for (int i = 0; i < 14; i++) {
    float d = mix(0.06, 1.3, (float(i) + 0.5) / 14.0), seed = float(i) * 7.3;
    float open = smoothstep(0.0, 0.03, d - depth); // hidden behind whatever is nearer than this layer
    if (open <= 0.0) continue;
    vec3 shine = vec3(mix(0.95, 0.10, night)) + lampAir(vec3(at, d * RELIEF), 16.0) * 0.5;
    if (snow > 0.0) {
      float size = 0.026 + 0.075 * d * d;
      vec2 p = (at - vec2(drift * (0.3 + d) + 0.012 * sin(time * 0.8 + seed), time * (0.035 + 0.16 * d))) / size + seed;
      vec2 cell = floor(p);
      if (hash(vec3(cell, seed)) < snow) {
        vec2 middle = 0.25 + 0.5 * vec2(hash(vec3(cell, seed + 1.0)), hash(vec3(cell, seed + 2.0)));
        float r = mix(0.07, 0.19, hash(vec3(cell, seed + 3.0))), blur = d > 0.9 ? 0.16 : 0.05;
        colour = mix(colour, shine, smoothstep(r + blur, r - 0.05, length(fract(p) - middle)) * open * (d > 0.9 ? 0.4 : 0.9));
      }
    }
    if (rain > 0.0) {
      vec2 size = vec2(0.007 + 0.014 * d, 0.11 + 0.26 * d);
      vec2 p = at - vec2(at.y * wind * 0.45, 0); // every drop slants the same way
      p = (p - vec2(0, time * (0.9 + 1.5 * d))) / size + seed;
      p.y += hash(vec3(floor(p.x), seed, 4.0)) * 9.0;
      vec2 cell = floor(p), f = fract(p);
      if (hash(vec3(cell, seed)) < rain) {
        float streak = smoothstep(0.16, 0.0, abs(f.x - 0.5)) * smoothstep(0.0, 0.5, f.y) * smoothstep(1.0, 0.9, f.y);
        colour += shine * streak * open * 0.22;
      }
    }
  }
}

void main() {
  vec3 colour = lit(uv);
  float depth = depthAt(uv);
  depth = mix(depth, max(depth, writingDepth), written(uv, depth));
  pour(colour, depth);

  for (int i = 0; i < ${WAVES}; i++) {
    if (waves[i].w < 0.0) continue;
    float reach = waves[i].w * 0.75, away = length(place(uv, depth) - place(waves[i].xy, waves[i].z));
    float inside = reach - away;
    float ring = exp(-inside * inside * 5000.0) + step(0.0, inside) * exp(-inside * 9.0) * (0.25 + 0.75 * smoothstep(0.75, 1.0, cos(depth * 188.0)));
    colour = mix(colour, colour * 0.35, exp(-waves[i].w * 1.2) * 0.7);
    colour += vec3(0.95, 0.10, 0.42) * ring * 1.6 * smoothstep(2.6, 0.6, waves[i].w);
  }

  if (fog > 0.0) {
    float far = max(farness(depth) - farness(fogStart), 0.0);
    float drifting = noise(vec3(uv.x * aspect * 3.0 - time * 0.10, uv.y * 5.0, time * 0.07 + depth * 4.0)) * 0.65 + noise(vec3(uv.x * aspect * 7.0 - time * 0.2, uv.y * 11.0, time * 0.1)) * 0.35;
    float hidden = 1.0 - exp(-far * fog * 9.0 * (0.45 + 1.1 * drifting));
    vec3 air = mix(vec3(0.62, 0.68, 0.73), vec3(0.020, 0.030, 0.055), night) + lampAir(place(uv, depth * 0.5 + 0.3), 9.0) * 0.16;
    colour = mix(colour, air, hidden);
  }
  if (snow + rain > 0.0) fall(colour, depth);

  for (int i = 0; i < ${LAMPS}; i++) {
    if (lamps[i].w <= 0.0) continue;
    vec2 way = (uv - lamps[i].xy) * vec2(aspect, 1);
    float away = dot(way, way), size = 0.4 + 0.6 * clamp(lamps[i].z, 0.0, 1.2);
    float seen = smoothstep(-0.01, 0.02, lamps[i].z + 0.03 - depth);
    colour += lampColours[i] * lamps[i].w * seen * (exp(-away * 5200.0 / (size * size)) * 1.6 + (0.02 + 0.10 * fog) / (1.0 + away * 260.0 / size));
    colour += vec3(1) * lamps[i].w * seen * exp(-away * 16000.0 / (size * size));
  }

  colour = mix(colour, 0.75 + 0.25 * (1.0 - exp(-(colour - 0.75) * 4.0)), step(0.75, colour)); // bright light fades to white softly
  result = vec4(pow(max(colour, 0.0), vec3(1.0 / 2.2)) + (hash(vec3(gl_FragCoord.xy, 1.0)) - 0.5) / 255.0, 1);
}`;

const NUMBERS = { fog: 0, fogStart: 1, level: 0, snow: 0, rain: 0, drift: 0, wind: 0, night: 0, writingDepth: -1 };

export class Play {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false }));
    if (!gl) throw new Error("no webgl2");
    this.smoothFloats = gl.getExtension("OES_texture_float_linear");
    this.scene = this.program(SCENE);
    this.front = this.program(FRONT);
    this.textures = Object.fromEntries(["photo", "depthMap", "writing", "scene"].map((name) => [name, gl.createTexture()]));
    this.buffer = gl.createFramebuffer();
    this.none = gl.createVertexArray();
    this.write(null);
  }

  program(fragment) {
    const { gl } = this;
    const program = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "webgl2 link");
    const places = {};
    for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(program, i);
      places[name.replace("[0]", "")] = gl.getUniformLocation(program, name);
    }
    return { program, places };
  }

  /** `small`: also keep smaller copies, so that a picture drawn at a small size isn't jagged. */
  texture(name, small, fill) {
    const { gl } = this;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
    fill(gl);
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (small) gl.generateMipmap(gl.TEXTURE_2D);
  }

  /** `photo` is a picture, `depth` is { width, height, data } with a number from 0 to 1 per point. */
  load(photo, depth, ground) {
    this.aspect = photo.width / photo.height;
    this.depth = depth;
    this.ground = ground;
    this.show(photo);
    const kind = this.smoothFloats ? "R32F" : "R16F"; // fine steps, or smooth surfaces would look like stairs under a lamp
    this.texture("depthMap", false, (gl) => gl.texImage2D(gl.TEXTURE_2D, 0, gl[kind], depth.width, depth.height, 0, gl.RED, gl.FLOAT, depth.data));
  }

  show(photo) {
    this.texture("photo", true, (gl) => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo));
  }

  /** `picture` is a canvas in the shape of the photo with the letters on it, or null. */
  write(picture) {
    this.texture("writing", true, (gl) =>
      picture
        ? gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture)
        : gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)),
    );
  }

  /** Draw at the canvas's own size. `things` says what is on; see NUMBERS, and `lamps`, `waves`, `writingColour`. */
  draw(time, things) {
    const { gl, canvas } = this;
    const { width, height } = canvas;
    if (this.width !== width || this.height !== height) {
      [this.width, this.height] = [width, height];
      this.texture("scene", false, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null));
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.buffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.textures.scene, 0);
    }
    const lamps = new Float32Array(LAMPS * 4), colours = new Float32Array(LAMPS * 3), waves = new Float32Array(WAVES * 4).fill(-1);
    (things.lamps ?? []).slice(0, LAMPS).forEach((lamp, i) => {
      lamps.set([lamp.x, lamp.y, lamp.depth, lamp.power ?? 1], i * 4);
      colours.set(lamp.colour, i * 3);
    });
    (things.waves ?? []).slice(-WAVES).forEach((wave, i) => waves.set([wave.x, wave.y, wave.depth, wave.age], i * 4));

    gl.viewport(0, 0, width, height);
    gl.bindVertexArray(this.none);
    for (const [pass, target] of [[this.scene, this.buffer], [this.front, null]]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target);
      gl.useProgram(pass.program);
      const at = pass.places;
      const used = pass === this.scene ? ["photo", "depthMap", "writing"] : ["scene", "depthMap", "writing"];
      used.forEach((name, unit) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
        gl.uniform1i(at[name], unit);
      });
      for (const [name, usual] of Object.entries(NUMBERS)) if (at[name]) gl.uniform1f(at[name], things[name] ?? usual);
      gl.uniform2f(at.grain, 1 / this.depth.width, 1 / this.depth.height);
      gl.uniform1f(at.aspect, this.aspect);
      gl.uniform1f(at.time, time);
      gl.uniform4fv(at.lamps, lamps);
      gl.uniform3fv(at.lampColours, colours);
      gl.uniform3fv(at.writingColour, things.writingColour ?? [1, 1, 1]);
      gl.uniform4fv(at.waves, waves);
      gl.uniform3fv(at.ground, this.ground);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }
}

/** The ground (or floor, or table) as a slope [across, down, start] of inverse depth over the picture.
 *  A flat surface is exactly such a slope. Tries many triples of points in the lower part and keeps what most points agree with. */
export function groundPlane({ width, height, data }) {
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
  for (let i = 0; i < 400; i++) {
    const slope = through(any(), any(), any());
    // Ground gets nearer towards the bottom, isn't a wall at the side, ends below the top, and nothing in the picture is under it.
    if (!slope || slope[1] < 0.25 || Math.abs(slope[0]) > slope[1] * 0.6 || slope[0] / 2 + slope[1] * 0.05 + slope[2] > 0) continue;
    const agree = near(slope);
    if (agree.length > best.length && under(slope) < points.length * 0.05) [best, plane] = [agree, slope];
  }
  if (best.length < points.length * 0.12) {
    // No ground in sight, as in a portrait: take one that ends a little below the middle and meets the nearest thing at the bottom.
    const low = points.filter(([, y]) => y > 0.9).map(([, , d]) => d).sort((a, b) => a - b);
    const nearest = Math.max(0.35, low[Math.floor(low.length * 0.8)]);
    return [0, nearest / 0.55, -(nearest * 0.45) / 0.55];
  }
  return leastSquares(best) ?? plane;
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
