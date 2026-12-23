// Edges for the "Nghịch" view. At the edge of a thing one point of the photo shows a bit of the thing and a bit of what lies
// behind it, and the depth map doesn't follow the photo that closely. So every point there is split into two layers, one in
// front and one behind, each with its own depth and colour, and the share the front one has. That is worked out once per
// photo from its colours: a point's colour is a mixture of a colour of the thing and a colour of its background nearby.

export const PIECES = `
vec2 pack(float value) { // 16 bits in two bytes, because not every graphics chip can draw into numbers
  float steps = floor(clamp(value, 0.0, 1.0) * 65535.0 + 0.5);
  return vec2(floor(steps / 256.0), mod(steps, 256.0)) / 255.0;
}
float unpack(vec2 bytes) { return dot(floor(bytes * 255.0 + 0.5), vec2(256, 1)) / 65535.0; }`;

const HEAD = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D photo, depthMap, ends;
uniform vec2 grain;      // size of one point
uniform float reach;     // points on either side of an edge that may be mixed
${PIECES}
float depthAt(vec2 p) { return textureLod(depthMap, p, 0.0).r; }`;

// The farthest and the nearest depth around every point, first along the rows, then along the columns.
const ENDS = `${HEAD}
uniform vec2 along;
uniform float again;
out vec4 result;
void main() {
  float low = 1.0, high = 0.0;
  for (int i = -int(reach); i <= int(reach); i++) {
    vec2 p = uv + along * float(i);
    if (again > 0.0) {
      vec4 found = textureLod(ends, p, 0.0);
      low = min(low, unpack(found.xy)), high = max(high, unpack(found.zw));
    } else {
      float depth = depthAt(p);
      low = min(low, depth), high = max(high, depth);
    }
  }
  result = vec4(pack(low), pack(high));
}`;

// A first guess for each point by itself: the pair of colours, one from either side, that its own colour lies between.
const SPLIT = `${HEAD}
layout(location = 0) out vec4 depths; // of the front layer, of the back one
layout(location = 1) out vec4 front;  // colour, share
layout(location = 2) out vec4 back;   // colour, how sure
layout(location = 3) out vec4 told;   // how well the colours of the two sides can be told apart
const int WAYS = 8, STEPS = 12;
const float NONE = 1e9;

void alone(float depth, vec3 colour) {
  depths = vec4(pack(depth), pack(depth));
  front = back = told = vec4(colour, 1);
}

void main() {
  float own = depthAt(uv), low = own, high = own;
  vec3 colour = textureLod(photo, uv, 0.0).rgb;
  for (int i = 0; i < 16; i++) {
    float turn = float(i) * 0.7853982;
    vec4 found = textureLod(ends, uv + vec2(cos(turn), sin(turn)) * grain * reach * (i < 8 ? 1.0 : 2.0), 0.0);
    low = min(low, unpack(found.xy)), high = max(high, unpack(found.zw));
  }
  float middle = (low + high) * 0.5;
  vec4 here = textureLod(ends, uv, 0.0);
  if (high - low < 0.1 || unpack(here.xy) > middle || unpack(here.zw) < middle) {
    alone(own, colour);
    return;
  }

  // Along eight ways, the first point that surely belongs to the front, and the first one that surely belongs to the back.
  vec3 fronts[WAYS], backs[WAYS];
  float toFront[WAYS], toBack[WAYS];
  vec2 nearer = vec2(0), farther = vec2(0); // depth times weight, weight
  float start = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  for (int i = 0; i < WAYS; i++) toFront[i] = toBack[i] = NONE;
  for (int again = 0; again < 2; again++) { // a hair or a gap may be too thin for a sure point: then whatever is on that side will do
    bool noFront = nearer.y == 0.0, noBack = farther.y == 0.0;
    if (!noFront && !noBack) break;
    for (int i = 0; i < WAYS; i++) {
      float turn = (float(i) + start) * 0.7853982;
      vec2 way = vec2(cos(turn), sin(turn)) * grain;
      for (int k = 1; k <= STEPS; k++) {
        float far = max(reach * 0.25, 1.0) * float(k);
        vec2 p = uv + way * far;
        vec4 found = again == 0 ? textureLod(ends, p, 0.0) : vec4(pack(depthAt(p)), pack(depthAt(p)));
        if (noFront && toFront[i] == NONE && unpack(found.xy) > middle) {
          toFront[i] = far, fronts[i] = textureLod(photo, p, 0.0).rgb;
          nearer += vec2(depthAt(p), 1) / far;
        }
        if (noBack && toBack[i] == NONE && unpack(found.zw) < middle) {
          toBack[i] = far, backs[i] = textureLod(photo, p, 0.0).rgb;
          farther += vec2(depthAt(p), 1) / far;
        }
        if ((!noFront || toFront[i] < NONE) && (!noBack || toBack[i] < NONE)) break;
      }
    }
  }
  if (nearer.y == 0.0 || farther.y == 0.0) {
    alone(own, colour);
    return;
  }

  vec4 one = vec4(0), other = vec4(0); // the usual colour of each side, and how much its colours vary
  for (int i = 0; i < WAYS; i++) {
    if (toFront[i] < NONE) one += vec4(fronts[i], 1);
    if (toBack[i] < NONE) other += vec4(backs[i], 1);
  }
  one.rgb /= one.a, other.rgb /= other.a;
  vec2 varies = vec2(0);
  for (int i = 0; i < WAYS; i++) {
    if (toFront[i] < NONE) varies.x += dot(fronts[i] - one.rgb, fronts[i] - one.rgb) / one.a;
    if (toBack[i] < NONE) varies.y += dot(backs[i] - other.rgb, backs[i] - other.rgb) / other.a;
  }
  told = vec4(smoothstep(0.5, 1.5, distance(one.rgb, other.rgb) / (sqrt(varies.x) + sqrt(varies.y) + 0.04)));

  float best = 1e8;
  for (int i = 0; i < WAYS; i++) {
    if (toFront[i] == NONE) continue;
    for (int k = 0; k < WAYS; k++) {
      if (toBack[k] == NONE) continue;
      vec3 apart = fronts[i] - backs[k];
      float span = dot(apart, apart) + 1e-5, share = clamp(dot(colour - backs[k], apart) / span, 0.0, 1.0);
      float cost = length(colour - backs[k] - share * apart) / 0.03 + (toFront[i] + toBack[k]) / (4.0 * reach) + 0.2 * inversesqrt(span);
      if (cost < best) best = cost, front = vec4(fronts[i], share), back.rgb = backs[k];
    }
  }
  depths = vec4(pack(nearer.x / nearer.y), pack(farther.x / farther.y));
  back.a = exp(-min(best, 5.0));
}`;

// Then each point listens to those around it that have a similar colour.
const AGREE = `${HEAD}
uniform sampler2D depths, fronts, backs, tells;
layout(location = 0) out vec4 front;
layout(location = 1) out vec4 back;
void main() {
  vec4 here = textureLod(depths, uv, 0.0);
  front = textureLod(fronts, uv, 0.0), back = textureLod(backs, uv, 0.0);
  float near = unpack(here.xy), far = unpack(here.zw), middle = (near + far) * 0.5;
  if (near == far) return;
  vec3 colour = textureLod(photo, uv, 0.0).rgb;
  float share = 0.0, all = 0.0;
  vec2 told = vec2(0), plain = vec2(0);
  vec4 nearer = vec4(front.rgb, 1) * 1e-4, farther = vec4(back.rgb, 1) * 1e-4;
  for (int i = 0; i < 49; i++) {
    vec2 step_ = vec2(i % 7 - 3, i / 7 - 3), p = uv + step_ * grain * max(reach * 0.25, 1.0);
    vec4 there = textureLod(depths, p, 0.0), a = textureLod(fronts, p, 0.0), b = textureLod(backs, p, 0.0);
    vec3 differs = textureLod(photo, p, 0.0).rgb - colour;
    float part = (unpack(there.xy) > middle ? a.a : 0.0) + (unpack(there.zw) > middle ? 1.0 - a.a : 0.0);
    float close = exp(-dot(step_, step_) / 4.5) * b.a, alike = close * exp(-dot(differs, differs) / 0.0128);
    share += alike * part, all += alike;
    float round_ = exp(-dot(step_, step_) / 8.0);
    told += vec2(textureLod(tells, p, 0.0).r, 1) * round_;
    plain += vec2(depthAt(p) > middle, 1) * exp(-dot(step_, step_) / 2.0);
    nearer += vec4(a.rgb, 1) * close * part, farther += vec4(b.rgb, 1) * close * (1.0 - part);
  }
  // Where the colours can't tell, as on a checked shirt before a white wall, a smooth cut along the depth map looks best.
  share = mix(plain.x / plain.y, share / max(all, 1e-6), told.x / told.y);
  front = vec4(nearer.rgb / nearer.a, clamp((share - 0.5) * 1.2 + 0.5, 0.0, 1.0));
  back = vec4(farther.rgb / farther.a, 1);
}`;

/** For the drawing shaders: take(uv, colour) splits a point of the picture, however large it is drawn, into its two layers. */
export const TAKE = `
uniform sampler2D depths, fronts, backs;
${PIECES}
struct Layers { vec3 front, back; float near, far, share; };
Layers take(vec2 p, vec3 colour) {
  ivec2 size = textureSize(depths, 0);
  vec2 at = p * vec2(size) - 0.5, part = fract(at);
  vec2 found[4];
  ivec2 places[4];
  float low = 1.0, high = 0.0;
  for (int i = 0; i < 4; i++) {
    places[i] = clamp(ivec2(floor(at)) + ivec2(i & 1, i >> 1), ivec2(0), size - 1);
    vec4 there = texelFetch(depths, places[i], 0);
    found[i] = vec2(unpack(there.xy), unpack(there.zw));
    high = max(high, found[i].x), low = min(low, found[i].y);
  }
  if (high - low < 0.05) {
    float depth = depthAt(p);
    return Layers(colour, colour, depth, depth, 1.0);
  }
  float middle = (low + high) * 0.5;
  vec4 front = vec4(0), back = vec4(0);
  vec2 near = vec2(1e-5 * high, 1e-5), far = vec2(1e-5 * low, 1e-5);
  for (int i = 0; i < 4; i++) {
    float weight = ((i & 1) == 1 ? part.x : 1.0 - part.x) * ((i >> 1) == 1 ? part.y : 1.0 - part.y);
    vec4 a = texelFetch(fronts, places[i], 0);
    vec2 shares = vec2(a.a, 1.0 - a.a) * weight;
    vec3 b = texelFetch(backs, places[i], 0).rgb;
    if (found[i].x > middle) front += vec4(a.rgb, 1) * shares.x, near += vec2(found[i].x, 1) * shares.x;
    else back += vec4(a.rgb, 1) * shares.x, far += vec2(found[i].x, 1) * shares.x;
    if (found[i].y > middle) front += vec4(b, 1) * shares.y, near += vec2(found[i].y, 1) * shares.y;
    else back += vec4(b, 1) * shares.y, far += vec2(found[i].y, 1) * shares.y;
  }
  float share = front.a;
  vec3 one = front.a > 0.0 ? front.rgb / front.a : colour, other = back.a > 0.0 ? back.rgb / back.a : colour;
  // Put together again the two must give exactly the photo's colour, which is finer than they are.
  vec3 rest = colour - mix(other, one, share);
  if (share > 0.5) other = clamp(other + rest, 0.0, 1.0), one = clamp((colour - (1.0 - share) * other) / share, 0.0, 1.0);
  else one = clamp(one + rest, 0.0, 1.0), other = clamp((colour - share * one) / (1.0 - share), 0.0, 1.0);
  return Layers(one, other, near.x / near.y, far.x / far.y, share);
}`;

const VERTEX = `#version 300 es
uniform float upright; // 1 when drawing on the screen, whose rows are counted from the bottom
out vec2 uv;
void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; // one triangle that covers everything
  uv = vec2(corner.x, upright > 0.0 ? 1.0 - corner.y : corner.y);
  gl_Position = vec4(corner * 2.0 - 1.0, 0, 1);
}`;

/** One pass over a whole picture: a fragment shader, called with the textures and numbers it needs and what it draws into. */
export class Pass {
  constructor(gl, fragment) {
    this.gl = gl;
    this.program = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(this.program, shader);
    }
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program) || "webgl2 link");
    this.places = {};
    for (let i = 0; i < gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS); i++) {
      const { name, type } = gl.getActiveUniform(this.program, i);
      this.places[name.replace("[0]", "")] = { at: gl.getUniformLocation(this.program, name), type };
    }
  }

  /** `target` is a framebuffer, or null for the screen. A texture, a number or an array of numbers for each name. */
  draw(target, width, height, values) {
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.viewport(0, 0, width, height);
    gl.useProgram(this.program);
    const set = { [gl.FLOAT]: "uniform1f", [gl.FLOAT_VEC2]: "uniform2fv", [gl.FLOAT_VEC3]: "uniform3fv", [gl.FLOAT_VEC4]: "uniform4fv" };
    let unit = 0;
    for (const [name, value] of Object.entries({ ...values, upright: target ? 0 : 1 })) {
      const place = this.places[name];
      if (!place) continue;
      if (set[place.type]) gl[set[place.type]](place.at, value);
      else {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(place.type === gl.SAMPLER_3D ? gl.TEXTURE_3D : gl.TEXTURE_2D, value);
        gl.uniform1i(place.at, unit++);
      }
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}

/** Textures of one size that a pass draws into together. `exact`: read point by point, because they hold packed numbers. */
export class Sheets {
  constructor(gl, names, exact = []) {
    Object.assign(this, { gl, names, exact, buffer: gl.createFramebuffer() });
    for (const name of names) this[name] = gl.createTexture();
  }

  fit(width, height) {
    if (this.width === width && this.height === height) return this;
    Object.assign(this, { width, height });
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.buffer);
    this.names.forEach((name, i) => {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this[name]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
      const filter = this.exact.includes(name) ? gl.NEAREST : gl.LINEAR;
      for (const way of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, way, filter);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, this[name], 0);
    });
    gl.drawBuffers(this.names.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    return this;
  }
}

export class Splitter {
  constructor(gl) {
    this.passes = [ENDS, SPLIT, AGREE].map((shader) => new Pass(gl, shader));
    this.ends = [new Sheets(gl, ["ends"], ["ends"]), new Sheets(gl, ["ends"], ["ends"])];
    this.first = new Sheets(gl, ["depths", "fronts", "backs", "tells"], ["depths"]);
    this.last = new Sheets(gl, ["fronts", "backs"]);
  }

  /** `photo` and `depthMap` are textures. Returns the textures that TAKE reads. */
  split(photo, depthMap, width, height) {
    const [ends, split, agree] = this.passes, [rows, both] = this.ends;
    for (const sheets of [rows, both, this.first, this.last]) sheets.fit(width, height);
    const usual = { photo, depthMap, grain: [1 / width, 1 / height], reach: Math.max(2, Math.round(Math.max(width, height) / 256)) };
    ends.draw(rows.buffer, width, height, { ...usual, ends: null, along: [1 / width, 0], again: 0 });
    ends.draw(both.buffer, width, height, { ...usual, ends: rows.ends, along: [0, 1 / height], again: 1 });
    split.draw(this.first.buffer, width, height, { ...usual, ends: both.ends });
    agree.draw(this.last.buffer, width, height, { ...usual, depths: this.first.depths, fronts: this.first.fronts, backs: this.first.backs, tells: this.first.tells });
    return { depths: this.first.depths, fronts: this.last.fronts, backs: this.last.backs };
  }
}
