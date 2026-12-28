// The room of a photo as a thing to walk around: every point of the photo stands where it was in the room. Lengths here are metres.
// Points are right, down and away from the camera, as in room.js.

const VERTEX = `#version 300 es
precision highp float;
in vec2 at;                 // 0..1 across the photo, top left first
in vec3 place;
uniform mat4 view;
out vec2 uv;
void main() {
  uv = at;
  gl_Position = view * vec4(place, 1);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D photo;
uniform vec4 paint;         // instead of the photo where it isn't see-through
out vec4 colour;
void main() {
  colour = paint.a > 0.0 ? vec4(paint.rgb * paint.a, paint.a) : vec4(texture(photo, uv).rgb, 1);
}`;

const GRAZING = 5; // degrees: a surface that the camera saw at a sharper angle is no surface but the jump from one thing to what is behind it
const EMPTY = [0.827, 0.894, 0.925]; // the colour of the page around the photo

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => add([0, 0, 0], a, 1 / (Math.hypot(...a) || 1));

/** The surface that the photo shows: where each of its points is, and which three belong together. */
export function surface(room) {
  const { width, height, z } = room;
  const places = new Float32Array(width * height * 3), at = new Float32Array(width * height * 2);
  for (let y = 0, i = 0; y < height; y++)
    for (let x = 0; x < width; x++, i++) {
      const across = (x + 0.5) / width, down = (y + 0.5) / height, far = room.metres(z[i]);
      at.set([across, down], 2 * i);
      places.set([((across - 0.5) * (width / height) * far) / room.focal, ((down - 0.5) * far) / room.focal, far], 3 * i);
    }
  const faces = new Uint32Array((width - 1) * (height - 1) * 6);
  let count = 0;
  const torn = 1 + 1 / (room.focal * height * Math.tan((GRAZING * Math.PI) / 180)); // that much deeper from one point of the photo to the next
  const whole = (a, b, c) => Math.max(z[a], z[b], z[c]) < torn * Math.min(z[a], z[b], z[c]);
  for (let y = 0; y < height - 1; y++)
    for (let x = 0; x < width - 1; x++) {
      const a = y * width + x, b = a + width;
      for (const three of [[a, b, a + 1], [a + 1, b, b + 1]]) if (whole(...three)) faces.set(three, count), (count += 3);
    }
  return { places, at, faces: faces.slice(0, count) };
}

/** The room as others see it: `floor` how far below the camera it is, `low` and `high` its reach along right and back, seen from above. */
export function extent({ places }, up, front) {
  const right = cross(up, front), reach = [[], [], []];
  for (let i = 0; i < places.length; i += 3 * 37) {
    const p = [places[i], places[i + 1], places[i + 2]];
    [right, front, up].forEach((way, k) => reach[k].push(dot(p, way)));
  }
  const [across, along, tall] = reach.map((values) => Float64Array.from(values).sort());
  const share = (values, s) => values[Math.floor(s * (values.length - 1))];
  return { right, low: [share(across, 0.01), share(along, 0.01)], high: [share(across, 0.99), share(along, 0.99)], floor: share(tall, 0.005), top: share(tall, 0.995) };
}

export class Space {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext("webgl2", { antialias: true }));
    if (!gl) throw new Error("no webgl2");
    const program = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "webgl2 link");
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.at = Object.fromEntries(["view", "paint"].map((name) => [name, gl.getUniformLocation(program, name)]));
    this.slots = Object.fromEntries(["at", "place"].map((name) => [name, gl.getAttribLocation(program, name)]));
    for (const slot of Object.values(this.slots)) gl.enableVertexAttribArray(slot);
    this.buffers = Object.fromEntries(["places", "at", "faces", "net"].map((name) => [name, gl.createBuffer()]));
    this.texture = gl.createTexture();
  }

  /** `photo`: a bitmap of it. Null keeps the one of last time. */
  load(photo, room) {
    const { gl } = this;
    this.room = room;
    this.mesh = surface(room);
    this.extent = extent(this.mesh, room.up, room.front);
    if (photo) {
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    }
    for (const name of ["places", "at"]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
      gl.bufferData(gl.ARRAY_BUFFER, this.mesh[name], gl.STATIC_DRAW);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers.faces);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.mesh.faces, gl.STATIC_DRAW);
    const net = this.net();
    this.netCount = net.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.net);
    gl.bufferData(gl.ARRAY_BUFFER, net, gl.STATIC_DRAW);
  }

  /** Squares of one metre on the floor. */
  net() {
    const { right, low, high, floor } = this.extent, { up, front } = this.room, lines = [];
    const range = (lo, hi) => {
      const mid = (lo + hi) / 2;
      return [Math.floor(Math.max(lo, mid - 30)), Math.ceil(Math.min(hi, mid + 30))];
    };
    const [fromA, toA] = range(low[0], high[0]), [fromB, toB] = range(low[1], high[1]);
    const put = (a, b) => lines.push(...add(add(add([0, 0, 0], right, a), front, b), up, floor));
    for (let a = fromA; a <= toA; a++) put(a, fromB), put(a, toB);
    for (let b = fromB; b <= toB; b++) put(fromA, b), put(toA, b);
    return new Float32Array(lines);
  }

  /** Where the eye stands to see what the photo shows, and to see the floor plan. An eye looks at `target` from `distance`; `turn` goes round
   *  the room and `rise` over it, both in radians; `roll` is how askew the camera was held. `long`: from that many times farther away through a
   *  lens that is as many times longer, which leaves the size of things as it is and makes near and far things alike, as on a plan. */
  views() {
    const { up, front } = this.room, { right, low, high, floor, top } = this.extent;
    const ahead = [0, 0, 1], level = unit(add(ahead, up, -dot(ahead, up)));
    const rise = Math.asin(-dot(ahead, up)), turn = Math.atan2(-dot(level, right), -dot(level, front));
    const side = cross(ahead, up), roll = Math.atan2(unit(side)[1], unit(side)[0]);
    const distance = this.room.metres(this.room.middle);
    const middle = add(add(add([0, 0, 0], right, (low[0] + high[0]) / 2), front, (low[1] + high[1]) / 2), up, (floor + top) / 2);
    const tall = this.room.focal, wide = tall * (this.room.height / this.room.width);
    const quarter = Math.round(turn / (Math.PI / 2)), sides = [high[0] - low[0], high[1] - low[1]];
    if (quarter % 2) sides.reverse();
    const need = Math.max(sides[1] * tall, sides[0] * wide) * 1.08 + (top - floor) / 2;
    return {
      photo: { target: [0, 0, distance], distance, turn, rise, roll, long: 1 },
      above: { target: middle, distance: need, turn: quarter * (Math.PI / 2), rise: Math.PI / 2 - 0.001, roll: 0, long: 12 },
      middle: { target: [0, 0, distance], distance: distance * 1.15, turn: turn + 0.45, rise: rise + 0.3, roll: 0, long: 1 },
    };
  }

  /** The matrix of an eye, by columns, and where it stands. */
  matrix({ target, distance, turn, rise, roll, long }) {
    const { up, front } = this.room, { right, low, high, floor, top } = this.extent;
    const level = add(add([0, 0, 0], right, -Math.sin(turn)), front, -Math.cos(turn));
    const ahead = unit(add(add([0, 0, 0], level, Math.cos(rise)), up, -Math.sin(rise)));
    let side = unit(cross(ahead, add(add([0, 0, 0], level, Math.sin(rise)), up, Math.cos(rise))));
    let below = cross(ahead, side);
    [side, below] = [add(add([0, 0, 0], side, Math.cos(roll)), below, -Math.sin(roll)), add(add([0, 0, 0], below, Math.cos(roll)), side, Math.sin(roll))];
    const eye = add(target, ahead, -distance * long);
    const span = Math.max(60, Math.hypot(high[0] - low[0], high[1] - low[1], top - floor) * 3);
    const near = Math.max(0.02, (distance * long) / 200), far = distance * long + span, { focal, width, height } = this.room;
    const x = (2 * focal * long * height) / width, y = -2 * focal * long, a = (far + near) / (far - near), b = (-2 * far * near) / (far - near);
    const rows = [[...side.map((v) => v * x), -x * dot(side, eye)], [...below.map((v) => v * y), -y * dot(below, eye)], [...ahead.map((v) => v * a), -a * dot(ahead, eye) + b], [...ahead, -dot(ahead, eye)]];
    return { eye, all: new Float32Array([0, 1, 2, 3].flatMap((column) => rows.map((row) => row[column]))) };
  }

  /** Where the eye sees a point, as shares of the canvas, or null behind it. */
  seen(point, { all }) {
    const [x, y, , w] = [0, 1, 2, 3].map((row) => all[row] * point[0] + all[4 + row] * point[1] + all[8 + row] * point[2] + all[12 + row]);
    return w > 0.01 ? [(x / w + 1) / 2, (1 - y / w) / 2] : null;
  }

  draw(matrix, floor = true, share = 1) {
    const { gl, canvas, slots, buffers } = this;
    const scale = Math.min(devicePixelRatio, 2) * share;
    const [width, height] = [canvas.clientWidth, canvas.clientHeight].map((side) => Math.max(1, Math.round(side * scale)));
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.viewport(0, 0, width, height);
    gl.clearColor(...EMPTY, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(this.at.view, false, matrix.all);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    const feed = (name, slot, size) => (gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]), gl.vertexAttribPointer(slots[slot], size, gl.FLOAT, false, 0, 0));
    if (floor && this.netCount) {
      gl.disableVertexAttribArray(slots.at);
      feed("net", "place", 3);
      gl.uniform4f(this.at.paint, 0.07, 0.25, 0.42, 0.35);
      gl.enable(gl.BLEND);
      gl.depthMask(false);
      gl.drawArrays(gl.LINES, 0, this.netCount);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enableVertexAttribArray(slots.at);
    }
    gl.uniform4f(this.at.paint, 0, 0, 0, 0);
    feed("places", "place", 3);
    feed("at", "at", 2);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.faces);
    gl.enable(gl.CULL_FACE); // from outside one looks through the walls, the ceiling and the floor into the room
    gl.drawElements(gl.TRIANGLES, this.mesh.faces.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.CULL_FACE);
  }
}

/** The room as a GLB file, in metres, standing upright with the floor at height 0. `photo`: the bytes of a JPEG. */
export function toGlb(room, photo) {
  const { places, at, faces } = surface(room), { right, floor } = extent({ places }, room.up, room.front);
  const turned = new Float32Array(places.length), low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < places.length; i += 3) {
    const p = [places[i], places[i + 1], places[i + 2]], q = [dot(p, right), dot(p, room.up) - floor, dot(p, room.front)].map(Math.fround);
    turned.set(q, i);
    for (let k = 0; k < 3; k++) (low[k] = Math.min(low[k], q[k])), (high[k] = Math.max(high[k], q[k]));
  }
  const parts = [turned, at, faces, photo].map((part) => new Uint8Array(part.buffer ?? part, part.byteOffset ?? 0, part.byteLength));
  const views = [];
  let length = 0;
  for (const part of parts) views.push({ buffer: 0, byteOffset: length, byteLength: part.length }), (length += (part.length + 3) & ~3);
  views[0].target = views[1].target = 34962;
  views[2].target = 34963;
  const json = {
    asset: { version: "2.0", generator: "Do Sau" },
    extensionsUsed: ["KHR_materials_unlit"],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: "Phong" }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 1 }, extensions: { KHR_materials_unlit: {} } }],
    textures: [{ source: 0, sampler: 0 }],
    samplers: [{ magFilter: 9729, minFilter: 9987, wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: 3, mimeType: "image/jpeg" }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: turned.length / 3, type: "VEC3", min: low, max: high },
      { bufferView: 1, componentType: 5126, count: at.length / 2, type: "VEC2" },
      { bufferView: 2, componentType: 5125, count: faces.length, type: "SCALAR" },
    ],
    bufferViews: views,
    buffers: [{ byteLength: length }],
  };
  let head = new TextEncoder().encode(JSON.stringify(json));
  const padded = new Uint8Array((head.length + 3) & ~3).fill(32);
  padded.set(head);
  const file = new Uint8Array(12 + 8 + padded.length + 8 + length), numbers = new DataView(file.buffer);
  const write = (place, ...values) => values.forEach((value, i) => numbers.setUint32(place + 4 * i, value, true));
  write(0, 0x46546c67, 2, file.length, padded.length, 0x4e4f534a);
  file.set(padded, 20);
  write(20 + padded.length, length, 0x004e4942);
  parts.forEach((part, i) => file.set(part, 28 + padded.length + views[i].byteOffset));
  return file;
}
