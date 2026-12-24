// Draws the "Nghịch" view: lamps, writing, water, fog, snow and sound waves placed inside the photo by its depth.
// Everything can be on at once. Two passes: first the scene with its lamps and writing, then what lies in front of it,
// because water has to mirror the lit scene. At the edges of things every point is two layers, one in front and one behind
// (see layers.js), and both passes work on each. Depth is 0 (farthest) to 1 (nearest); positions are 0..1 from the top left.
import { PIECES, Pass, Sheets, Splitter, TAKE } from "./layers.js";
import { LENS, airOf, distanceTo } from "./places.js";

export const LAMPS = 6;
const WAVES = 4;
const FINEST = 2560; // long side at which edges are worked out

const SHARED = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 uv;
uniform sampler2D depthMap, writing;
uniform sampler3D grains;        // random numbers, in a cube that repeats
uniform vec2 grain;              // size of one point of the depth map
uniform float aspect, time, night;
uniform float beyond;            // the real distance of a point is 1 / (depth + beyond), in units of about the nearest thing's
uniform vec3 ground;             // depth of the ground: x * across + y * down + z; all 0: there is none
uniform float eye;               // height of the camera above it
uniform vec3 air;                // colour of the air
uniform float extent;            // distance of the far parts of the scene
uniform float snow, rain, settled; // how much falls, and how much of it lies on things
uniform float level, lens;       // how far the water has risen, 0..1; lens 1: it stands before the camera
uniform vec4 lamps[${LAMPS}];    // where, and how bright (0: off)
uniform vec3 lampColours[${LAMPS}];
uniform float writingDepth;      // -1: nothing written
uniform vec3 writingColour;
const float SWELL = 0.021;       // the edge of the water before the lens is never farther than this from its level
const float RELIEF = 0.6;        // for the lamps: how far the nearest thing stands out, when the photo is 1 tall

float depthAt(vec2 p) { return textureLod(depthMap, p, 0.0).r; }
vec3 place(vec2 p, float depth) { return vec3(p.x * aspect, p.y, depth * RELIEF); }
vec3 ray(vec2 p) { return vec3((p.x - 0.5) * aspect, p.y - 0.5, ${LENS}) / ${LENS}; } // times the distance: where a point really is
float groundAt(vec2 p) { return dot(ground, vec3(p, 1)) + beyond; } // 1 / distance of the ground there; below 0: above the horizon
float hash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float scatter() { return fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); } // other than all its neighbours
float noise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  return textureLod(grains, (i + f * f * (3.0 - 2.0 * f) + 0.5) / 32.0, 0.0).r;
}
/** How much of the writing shows at p: only where the photo is farther away than the writing. */
float written(vec2 p, float depth) {
  return writingDepth < 0.0 ? 0.0 : texture(writing, p).a * smoothstep(-0.004, 0.012, writingDepth - depth);
}`;

const SCENE = `${SHARED}
${TAKE}
uniform sampler2D photo;
layout(location = 0) out vec4 nearer;  // the front layer: colour, share
layout(location = 1) out vec4 farther; // the back one
layout(location = 2) out vec4 places;  // the depth of both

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

/** The smaller of two slopes, 0 if they disagree: so an edge on one side of a point doesn't count as its slope. */
vec2 milder(vec2 a, vec2 b) { return mix(vec2(0), mix(a, b, lessThan(abs(b), abs(a))), greaterThan(a * b, vec2(0))); }

/** 1 for what lies flat like the ground, 0 or less for a wall. */
float upward(vec2 p, float depth) {
  float firm = eye > 0.0 ? smoothstep(0.06, 0.02, abs(groundAt(p) - beyond - depth)) : 0.0; // the ground is known, the rest only measured
  vec2 slope = vec2(0);
  float before = 0.0; // how much something stands out before this point, right beside it
  for (int i = 1; i <= 2; i++) { // a little nearer or farther in every point, or the rim of the snow would show the steps of the depth map
    vec2 e = grain * (i == 1 ? 5.0 : 12.0) * (0.5 + scatter()), at = clamp(p, e, 1.0 - e);
    float here = at == p ? depth : depthAt(at);
    vec2 next = vec2(depthAt(at + vec2(e.x, 0)), depthAt(at + vec2(0, e.y))) - here, last = here - vec2(depthAt(at - vec2(e.x, 0)), depthAt(at - vec2(0, e.y)));
    slope += 0.5 * milder(next, last) / e;
    before = max(before, max(max(next.x, next.y), max(-last.x, -last.y)));
  }
  vec3 middle = vec3(${LENS} / aspect, ${LENS}, 1), way = ray(p);
  vec3 face = vec3(slope * middle.xy, 0), level = vec3(ground.xy * middle.xy, dot(ground, vec3(0.5, 0.5, 1)) + beyond);
  face.z = depth + beyond - dot(face.xy, way.xy);
  // The depth of anything level grows down the picture at least as fast as that of the ground, or it would lie under the ground.
  float steep = slope.y / (eye > 0.0 ? ground.y : 0.7);
  return dot(normalize(face), eye > 0.0 ? normalize(level) : vec3(0, 1, 0)) * smoothstep(0.4, 0.8, steep) * max(smoothstep(0.12, 0.06, before), firm) - 0.2 * (1.0 - firm);
}

/** Snow lies on what faces up, rain makes it dark and wet. */
vec3 weathered(vec3 colour, float depth) {
  vec3 at = ray(uv) / (depth + beyond) / extent;
  float patches = noise(at * 40.0) * 0.6 + noise(at * 110.0 + 7.0) * 0.4, up = upward(uv, depth);
  if (rain > 0.0) return mix(colour, colour * vec3(0.42, 0.44, 0.48), settled * (eye > 0.0 ? 1.0 : 0.4) * smoothstep(0.6, 1.05, up + patches * 0.3));
  // The light and dark of the photo shows through: snow keeps the shape of what it lies on and leaves the gaps between leaves.
  ivec2 size = textureSize(photo, 0);
  float around = dot(textureLod(photo, uv, log2(float(max(size.x, size.y)) / 40.0)).rgb, vec3(0.33)), own = dot(pow(colour, vec3(1.0 / 2.2)), vec3(0.33)), stands = own - around;
  float cover = smoothstep(0.0, 0.4, up + (patches - 0.5) * 0.6 + clamp(stands, -0.2, 0.2) * 1.3 - 1.15 + settled * 0.95);
  float shade = clamp(0.84 + stands * 1.1 + (patches - 0.5) * 0.12, 0.5, 1.0);
  vec3 white = sqrt(clamp(max(air.r, max(air.g, air.b)) * 1.5, 0.0, 1.0)) * mix(vec3(0.62, 0.76, 1.0), vec3(1.0, 0.99, 0.97), smoothstep(0.55, 0.95, shade)) * shade;
  return mix(colour, white, cover * 0.94);
}

/** One layer with the light of the lamps on it and the writing before it. */
vec3 shown(vec3 colour, inout float depth, vec3 front, float start) {
  vec3 light = mix(vec3(1), vec3(0.028, 0.040, 0.078), night);
  vec3 onWriting = light, here = place(uv, depth);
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
  colour = pow(colour, vec3(2.2));
  // None under water, but down to where the waves can fall: dive() passes over the part of this that is under water.
  if (settled * (snow + rain) > 0.0 && (lens == 0.0 || uv.y < 1.0 - level + SWELL)) colour = weathered(colour, depth);
  if (rain > 0.0) colour = mix(colour, vec3(dot(colour, vec3(0.21, 0.72, 0.07))), 0.3 * rain) * (1.0 - 0.3 * rain); // a grey day
  colour *= light;
  if (writingDepth >= 0.0) { // a soft shadow around the writing, so that white words show on a white sky
    vec2 size = vec2(textureSize(writing, 0));
    float shadow = textureLod(writing, uv, log2(max(size.x, size.y) / 100.0)).a;
    colour *= 1.0 - 0.5 * shadow * smoothstep(-0.004, 0.012, writingDepth - depth);
  }
  float covers = written(uv, depth);
  depth = mix(depth, max(depth, writingDepth), covers);
  return mix(colour, writingColour * max(onWriting, vec3(0.7)), covers);
}

void main() {
  Layers two = take(uv, texture(photo, uv).rgb);
  vec3 front = lamps[0].w > 0.0 ? facing(uv) : vec3(0, 0, 1);
  float start = scatter();
  nearer = vec4(sqrt(shown(two.front, two.near, front, start) * 0.25), two.share); // a quarter: room for light above white
  farther = two.share < 1.0 ? vec4(sqrt(shown(two.back, two.far, front, start) * 0.25), 1) : vec4(nearer.rgb, 1);
  places = vec4(pack(two.near), pack(two.share < 1.0 ? two.far : two.near));
}`;

const FRONT = `${SHARED}
${PIECES}
uniform sampler2D nearer, farther, places; // the scene
uniform float fog, fogStart;
uniform float drift, wind;       // drift: how far the wind has carried the snow by now
uniform vec4 waves[${WAVES}];    // where each sound wave began, and its age in seconds (below 0: none)
out vec4 result;

vec3 lit(vec2 p) {
  vec4 a = texture(nearer, p);
  vec3 c = mix(texture(farther, p).rgb, a.rgb, a.a);
  return c * c * 4.0;
}
vec3 lampAir(vec3 at, float spread) {
  vec3 sum = vec3(0);
  for (int i = 0; i < ${LAMPS}; i++) {
    if (lamps[i].w <= 0.0) continue;
    vec3 way = place(lamps[i].xy, lamps[i].z) - at;
    sum += lampColours[i] * lamps[i].w / (1.0 + dot(way, way) * spread);
  }
  return sum;
}
vec3 daylight() { return air * mix(1.0, 0.05, night); }

/** Where water that has risen this far has the depth of the photo at p. */
float lineAt(vec2 p, float risen) { return ((depthAt(p) + beyond) * (1.0 - risen) - beyond - ground.x * p.x - ground.z) / ground.y; }

/** Water: a plane parallel to the ground, which is a straight slope of depth over the picture. \`patchy\`: puddles only. */
void pour(inout vec3 colour, inout float depth, float risen, float patchy) {
  float slope = groundAt(uv), surface = slope / (1.0 - risen) - beyond;
  if (slope < 0.004 || surface <= depth) return;
  float away = 1.0 / (surface + beyond), behind = 1.0 / (depth + beyond);
  vec2 spot = ray(uv).xz * away / eye;
  float shows = patchy > 0.0 ? smoothstep(0.56 - 0.1 * patchy, 0.62 - 0.1 * patchy, noise(vec3(spot * 1.7, 5.0)) * 0.7 + noise(vec3(spot * 5.0, 9.0)) * 0.3) : 1.0;
  if (shows <= 0.0) return;
  vec2 wave = vec2(noise(vec3(spot * 3.5, time * 0.7)), noise(vec3(spot * 3.5 + 40.0, time * 0.8))) - 0.5;
  wave += 0.5 * (vec2(noise(vec3(spot * 9.0, time)), noise(vec3(spot * 9.0 + 40.0, time * 1.1))) - 0.5);
  wave *= (patchy > 0.0 ? 0.35 : 1.0) / (1.0 + away / eye * 0.12);

  float thick = (behind - away) / eye;
  vec3 deep = vec3(0.02, 0.12, 0.15) * dot(daylight(), vec3(0.5)) + daylight() * 0.05 + lampAir(place(uv, surface), 14.0) * vec3(0.01, 0.025, 0.03);
  vec3 under = lit(uv + wave * 0.022 * min(thick * 4.0, 1.0));
  under = patchy > 0.0 ? under * 0.6 : mix(deep, under * vec3(0.62, 0.86, 0.90), exp(-thick * 1.6));

  // Mirror: walk up the picture for the point whose image in the water falls here. The image of a point of depth D lies as
  // far below the line where the water has depth D as the point lies above it.
  vec2 from = uv + wave * vec2(0.012, 0.030);
  vec3 mirrored = vec3(0);
  float last = from.y, found = 0.0, first = scatter(); // steps begin at another height in every point, or edges would look like a saw
  for (int i = 1; i <= 44; i++) {
    float y = from.y * (1.0 - (float(i) - first) / 44.0);
    float line = lineAt(vec2(from.x, y), risen);
    if (y > line || 2.0 * line - y < from.y) { last = y; continue; } // still under water, or its image lies higher
    for (int k = 0; k < 5; k++) { // the exact place is between this step and the last one
      float middle = mix(y, last, 0.5);
      float at = lineAt(vec2(from.x, middle), risen);
      if (middle <= at && 2.0 * at - middle >= from.y) y = middle; else last = middle;
    }
    // Under the edge of something near, the water shows a side of it that the photo doesn't have: go back up from the edge.
    float edge = y - 2.5 * grain.y, missing = max(2.0 * lineAt(vec2(from.x, edge), risen) - edge - from.y - 0.03, 0.0);
    mirrored = lit(vec2(from.x, max(y - missing * 0.7, 0.0)));
    found = 1.0;
    break;
  }
  if (found == 0.0) { // what should show lies above the photo: go back down from its upper edge
    mirrored = lit(vec2(from.x, clamp((from.y - 2.0 * lineAt(vec2(from.x, 0.0), risen)) * 0.7, 0.0, 1.0)));
  }
  float down = clamp(slope * eye / length(ray(uv)), 0.0, 1.0); // 1: looking straight down into the water, 0: along it
  float mirror = clamp(0.10 + 0.86 * pow(1.0 - down, 3.0) + wave.y * 0.25, 0.0, 0.93);
  vec3 water = mix(under, mirrored, mirror);
  if (patchy == 0.0) water += daylight() * smoothstep(0.12, 0.0, thick) * smoothstep(0.4, 0.7, noise(vec3(spot * 12.0, time * 0.6))) * 0.5; // foam where it is shallow
  colour = mix(colour, water, shows);
  depth = mix(depth, surface, step(0.5, shows));
}

/** Water that stands before the camera, which is half in it: no ground needed. What is far away is lost in it. Gives how
 *  much of this point is water, 0..1: fog, snow and rain are behind it. */
float dive(inout vec3 colour, inout float depth) {
  float x = uv.x * aspect;
  float line = 1.0 - level + 0.010 * sin(x * 7.0 + time * 1.3) + 0.022 * (noise(vec3(x * 4.0, time * 0.5, 1.0)) - 0.5);
  float below = uv.y - line;
  float wet = smoothstep(-0.004, 0.002, below);
  if (level <= 0.0 || wet <= 0.0) return 0.0;
  vec3 dry = colour;
  vec2 bend = vec2(noise(vec3(uv.x * 9.0, uv.y * 9.0 - time * 0.4, time * 0.5)), noise(vec3(uv.x * 9.0 + 20.0, uv.y * 9.0, time * 0.5))) - 0.5;
  vec2 p = vec2(0.5 + (uv.x - 0.5) * 0.95, line + below * 0.95) + bend * 0.016 * min(below * 12.0, 1.0); // water makes things look larger
  float bare = settled * (snow + rain) > 0.0 ? 1.0 - level + SWELL : line; // from here on nothing has settled
  p.y = max(p.y + (bare - line) * exp(-below * 7.0), bare);
  depth = depthAt(p);
  float away = 1.0 / (depth + beyond), far = away / extent;
  vec3 at = ray(p) * away / extent;
  float light = exp(-below * 1.3);
  float net = 1.0 - abs(noise(vec3(at.x * 26.0 + at.y * 9.0, at.z * 26.0, time * 0.6)) - noise(vec3(at.x * 26.0 + 11.0, at.z * 26.0 + at.y * 9.0, time * 0.5 + 9.0))) * 2.6;
  vec3 day = daylight() + lampAir(place(p, depth), 6.0) * 0.1;
  vec3 seen_ = lit(p) * vec3(0.60, 0.94, 1.0) * (0.72 + 1.3 * pow(max(net, 0.0), 5.0) * light);
  vec2 slant = vec2((uv.x - 0.5) * aspect * (1.0 - below * 0.45), time * 0.10); // shafts of light fan out from above
  float shafts = smoothstep(0.35, 0.95, noise(vec3(slant.x * 7.0, slant.y, 4.0)) * 0.6 + noise(vec3(slant.x * 19.0, slant.y * 2.0, 8.0)) * 0.4) * light;
  vec3 murk = dot(day, vec3(0.33)) * mix(vec3(0.01, 0.13, 0.20), vec3(0.09, 0.66, 0.74), light * (0.6 + 0.9 * shafts));
  float lost = 1.0 - exp(-far * 1.1);
  colour = seen_ * exp(-far * vec3(1.9, 0.35, 0.25)) * (1.0 - lost) + murk * (0.10 + 0.9 * lost) + murk * shafts * 0.35;
  float rim = below / 0.012; // the edge of the water against the glass
  if (rim < 1.0) colour = mix(dry, mix(lit(vec2(uv.x, line - 0.02 - abs(below) * 2.0)) * 0.55 + day * 0.35 * smoothstep(0.7, 0.0, abs(rim - 0.25)), colour, smoothstep(0.35, 1.0, rim)), wet);
  return wet;
}

/** Fog that drifts through the real space of the scene, thicker near the ground if there is one. */
void mist(inout vec3 colour, float depth) {
  float to = min(1.0 / (depth + beyond), extent * 3.0), from = 1.0 / (fogStart + beyond);
  if (to <= from) return;
  vec3 way = ray(uv), middle = way * mix(from, to, 0.5) / extent;
  float thick = 0.0, wisps = noise(vec3(middle.x * 15.0 - time * 0.3, middle.y * 22.0 + time * 0.05, middle.z * 15.0)) * 0.25;
  for (int i = 0; i < 3; i++) {
    float t = mix(from, to, (float(i) + 0.5) / 3.0);
    vec3 at = way * t / extent;
    float clouds = noise(vec3(at.x * 6.0 - time * 0.16, at.y * 9.0, at.z * 6.0 + time * 0.05)) * 0.75 + wisps;
    float low = eye > 0.0 ? mix(1.9 * exp(-max(1.0 - groundAt(uv) * t, 0.0) * 1.1), 1.0, 0.35) : 1.0;
    thick += (0.45 + 1.1 * smoothstep(0.15, 0.85, clouds)) * low / 3.0;
  }
  float hidden = 1.0 - exp(-thick * (to - from) / max(extent - from, extent * 0.2) * fog * 5.0); // by the far end most is hidden
  colour = mix(colour, daylight() + lampAir(place(uv, depth * 0.5 + 0.3), 9.0) * 0.16, hidden);
}

/** Snow and rain in twelve layers, from right before the camera to the far parts of the scene. */
void fall(inout vec3 colour, float depth) {
  vec2 at = vec2(uv.x * aspect, uv.y);
  float closest = 1.0 / (1.0 + beyond), away = 1.0 / (depth + beyond);
  vec3 day = daylight();
  colour = mix(colour, day, (1.0 - exp(-min(away / extent, 2.0) * (snow * 0.45 + rain * 0.75)))); // too far away to tell flakes apart
  if (rain > 0.0 && eye > 0.0 && abs(groundAt(uv) - beyond - depth) < 0.035) { // splashes on the ground
    vec2 spot = ray(uv).xz * away / eye * 5.0;
    vec2 cell = floor(spot);
    float when = time * 1.7 + hash(vec3(cell, 2.0)) * 7.0, turn = floor(when), age = fract(when);
    if (hash(vec3(cell, turn)) < rain * 0.75) {
      float r = length(fract(spot) - 0.3 - 0.4 * vec2(hash(vec3(cell, turn + 3.0)), hash(vec3(cell, turn + 5.0))));
      float ring = exp(-pow((r - age * 0.3) * 26.0, 2.0)) * (1.0 - age) + exp(-r * r * 900.0) * smoothstep(0.3, 0.0, age) * 1.5;
      colour += (day + 0.05) * ring * 0.5 * smoothstep(9.0, 2.0, away / eye);
    }
  }
  for (int i = 0; i < 12; i++) {
    float part = (float(i) + 0.5) / 12.0, seed = float(i) * 7.3;
    float far = closest * 0.45 * pow(extent / closest * 2.0, 1.0 - part), size = closest / far; // from the back to the front
    float open = smoothstep(0.0, 0.06, away / far - 1.0); // hidden behind whatever is nearer than this layer
    if (open <= 0.0) continue;
    vec3 shine = lampAir(vec3(at, (1.0 / far - beyond) * RELIEF), 16.0) * 0.5;
    if (snow > 0.0) {
      float cells = 0.055 * size;
      vec2 p = (at - vec2(drift * (0.25 + 0.6 * size) + 0.02 * size * sin(time * 0.9 + seed + at.y * 5.0), time * 0.17 * size)) / cells + seed;
      vec2 cell = floor(p);
      if (hash(vec3(cell, seed)) < snow * 1.1) {
        vec2 middle = 0.3 + 0.4 * vec2(hash(vec3(cell, seed + 1.0)), hash(vec3(cell, seed + 2.0))), off = fract(p) - middle;
        float turn = hash(vec3(cell, seed + 4.0)) * 6.3 + time, r = mix(0.05, 0.16, pow(hash(vec3(cell, seed + 3.0)), 2.0));
        off = mat2(cos(turn), -sin(turn), sin(turn), cos(turn)) * off * vec2(1, 1.35);
        float near = smoothstep(1.1, 2.2, size), soft = mix(0.55, 1.0, near); // right before the lens a flake is a large faint blur
        colour = mix(colour, day * 0.35 + mix(0.72, 0.06, night) + shine, smoothstep(r * (1.0 + soft), r * (1.0 - soft), length(off)) * open * mix(0.95, 0.38, near) * smoothstep(-0.1, 0.45, size));
      }
    }
    if (rain > 0.0) {
      vec2 cells = vec2(0.010 + 0.010 * size, 0.55 * size);
      vec2 p = at - vec2(at.y * wind * 0.45, 0); // every drop slants the same way
      p = (p - vec2(0, time * 2.6 * size)) / cells + seed;
      p.y += hash(vec3(floor(p.x), seed, 4.0)) * 9.0;
      vec2 cell = floor(p), f = fract(p);
      float kind = hash(vec3(cell, seed));
      if (kind < rain * 0.9) {
        float length_ = mix(0.25, 0.6, fract(kind * 57.0));
        float streak = smoothstep(0.18, 0.02, abs(f.x - 0.5)) * smoothstep(0.0, length_, f.y) * smoothstep(length_ + 0.04, length_, f.y);
        colour = mix(colour, day * 0.8 + 0.25 * (1.0 - night) + shine, streak * open * 0.42);
      }
    }
  }
}

/** One layer with everything that lies in front of it. */
vec3 seen(vec3 colour, float depth) {
  if (rain * settled > 0.0 && eye > 0.0) pour(colour, depth, 0.03, settled);
  float wet = 0.0;
  if (lens > 0.0) wet = dive(colour, depth);
  else if (level > 0.0) pour(colour, depth, level, 0.0);

  for (int i = 0; i < ${WAVES}; i++) {
    if (waves[i].w < 0.0) continue;
    float reach = waves[i].w * 0.75, away = length(place(uv, depth) - place(waves[i].xy, waves[i].z));
    float inside = reach - away;
    float ring = exp(-inside * inside * 5000.0) + step(0.0, inside) * exp(-inside * 9.0) * (0.25 + 0.75 * smoothstep(0.75, 1.0, cos(depth * 188.0)));
    colour = mix(colour, colour * 0.35, exp(-waves[i].w * 1.2) * 0.7);
    colour += vec3(0.95, 0.10, 0.42) * ring * 1.6 * smoothstep(2.6, 0.6, waves[i].w);
  }

  if (wet < 1.0) {
    vec3 water = colour;
    if (fog > 0.0) mist(colour, depth);
    if (snow + rain > 0.0) fall(colour, depth);
    colour = mix(colour, water, wet);
  }

  for (int i = 0; i < ${LAMPS}; i++) {
    if (lamps[i].w <= 0.0) continue;
    vec2 way = (uv - lamps[i].xy) * vec2(aspect, 1);
    float away = dot(way, way), size = 0.4 + 0.6 * clamp(lamps[i].z, 0.0, 1.2);
    float before = smoothstep(-0.01, 0.02, lamps[i].z + 0.03 - depth);
    colour += lampColours[i] * lamps[i].w * before * (exp(-away * 5200.0 / (size * size)) * 1.6 + (0.02 + 0.10 * fog) / (1.0 + away * 260.0 / size));
    colour += vec3(1) * lamps[i].w * before * exp(-away * 16000.0 / (size * size));
  }

  colour = mix(colour, 0.75 + 0.25 * (1.0 - exp(-(colour - 0.75) * 4.0)), step(0.75, colour)); // bright light fades to white softly
  return pow(max(colour, 0.0), vec3(1.0 / 2.2));
}

void main() {
  vec4 a = texture(nearer, uv), depths = texture(places, uv);
  vec3 colour = seen(a.rgb * a.rgb * 4.0, unpack(depths.xy));
  if (a.a < 1.0) {
    vec3 b = texture(farther, uv).rgb;
    colour = mix(seen(b * b * 4.0, unpack(depths.zw)), colour, a.a);
  }
  result = vec4(colour + (hash(vec3(gl_FragCoord.xy, 1.0)) - 0.5) / 255.0, 1);
}`;

const NUMBERS = { fog: 0, fogStart: 1, level: 0, lens: 0, snow: 0, rain: 0, settled: 0, drift: 0, wind: 0, night: 0, writingDepth: -1 };

export class Play {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false }));
    if (!gl) throw new Error("no webgl2");
    this.smoothFloats = gl.getExtension("OES_texture_float_linear");
    this.splitter = new Splitter(gl);
    this.scene = new Pass(gl, SCENE);
    this.front = new Pass(gl, FRONT);
    this.textures = Object.fromEntries(["photo", "depthMap", "shares", "writing"].map((name) => [name, gl.createTexture()]));
    this.sheets = new Sheets(gl, ["nearer", "farther", "places"], ["places"]);
    this.none = gl.createVertexArray();
    this.grains = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, this.grains);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 32, 32, 32, 0, gl.RED, gl.UNSIGNED_BYTE, Uint8Array.from({ length: 32 ** 3 }, () => Math.random() * 256));
    for (const way of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, way, gl.LINEAR);
    this.write(null);
  }

  /** Resolves when the programs are built, without holding up the page where the browser can say how far it is. */
  async ready() {
    const { gl } = this, asks = gl.getExtension("KHR_parallel_shader_compile");
    const passes = [this.scene, this.front, ...this.splitter.passes];
    while (asks && !gl.isContextLost() && passes.some(({ program }) => !gl.getProgramParameter(program, asks.COMPLETION_STATUS_KHR))) await new Promise((go) => setTimeout(go, 16));
    if (!gl.isContextLost()) for (const pass of passes) pass.check(); // throws here, where the person can still be told
  }

  /** `small`: also keep smaller copies, so that a picture drawn at a small size isn't jagged. */
  texture(name, small, fill) {
    const { gl } = this;
    this.drawn = null; // the scene as it was drawn no longer holds
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
    fill(gl);
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    if (small) gl.generateMipmap(gl.TEXTURE_2D);
  }

  /** `photo` is a picture, `depth` is { width, height, data, shares, beyond }, `ground` a slope or null; see places.js. */
  load(photo, depth, ground) {
    this.aspect = photo.width / photo.height;
    this.depth = depth;
    this.ground = ground ?? [0, 0, 0];
    const [across, down, start] = this.ground;
    const level = [(across * LENS) / this.aspect, down * LENS, across / 2 + down / 2 + start + depth.beyond];
    this.eye = ground ? 1 / Math.hypot(...level) : 0;
    this.extent = Math.min(distanceTo(0.9, depth), 5 * distanceTo(0.5, depth));
    const pen = new OffscreenCanvas(64, 48).getContext("2d");
    pen.imageSmoothingQuality = "high";
    pen.drawImage(photo, 0, 0, 64, 48);
    this.air = airOf(pen.getImageData(0, 0, 64, 48).data, 64, 48, depth);
    const kind = this.smoothFloats ? "R32F" : "R16F"; // fine steps, or smooth surfaces would look like stairs under a lamp
    this.texture("depthMap", false, (gl) => gl.texImage2D(gl.TEXTURE_2D, 0, gl[kind], depth.width, depth.height, 0, gl.RED, gl.FLOAT, depth.data));
    this.texture("shares", false, (gl) => {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, depth.width, depth.height, 0, gl.RED, gl.UNSIGNED_BYTE, depth.shares);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    });
    this.show(photo);
  }

  /** Take this photo, which may have another size than the one before, and find the two layers at its edges. */
  show(photo) {
    this.texture("photo", true, (gl) => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo));
    const long = Math.min(FINEST, Math.max(photo.width, photo.height, this.depth.width, this.depth.height)), scale = long / Math.max(photo.width, photo.height);
    const size = [photo.width, photo.height].map((side) => Math.max(1, Math.round(side * scale)));
    this.gl.bindVertexArray(this.none);
    this.layers = this.splitter.split(this.textures.photo, this.textures.depthMap, this.textures.shares, ...size);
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
    const lamps = new Float32Array(LAMPS * 4), colours = new Float32Array(LAMPS * 3), waves = new Float32Array(WAVES * 4).fill(-1);
    (things.lamps ?? []).slice(0, LAMPS).forEach((lamp, i) => {
      lamps.set([lamp.x, lamp.y, lamp.depth, lamp.power ?? 1], i * 4);
      colours.set(lamp.colour, i * 3);
    });
    (things.waves ?? []).slice(-WAVES).forEach((wave, i) => waves.set([wave.x, wave.y, wave.depth, wave.age], i * 4));

    gl.bindVertexArray(this.none);
    const { nearer, farther, places, buffer } = this.sheets.fit(width, height);
    const values = {
      ...NUMBERS, ...things, ...this.textures, ...this.layers, time, lamps, lampColours: colours, waves,
      writingColour: things.writingColour ?? [1, 1, 1], ground: this.ground, eye: this.eye, air: this.air, extent: this.extent, beyond: this.depth.beyond,
      grains: this.grains, aspect: this.aspect, grain: [1 / this.depth.width, 1 / this.depth.height],
    };
    // Most toys move only what is in front of the scene. The scene itself is drawn again when something it shows has changed.
    const { night, snow, rain, settled, level, lens, writingDepth, writingColour } = values;
    const covered = settled * (snow + rain) > 0 && [settled, level, lens]; // the water matters to it only where snow would lie
    const scene = JSON.stringify([width, height, night, snow, rain, covered, [...lamps], [...colours], writingDepth, writingColour]);
    if (scene !== this.drawn) this.scene.draw(buffer, width, height, values);
    this.drawn = scene;
    this.front.draw(null, width, height, { ...values, nearer, farther, places });
  }
}
