// The 3D view: the photo as a relief behind a window, seen by an eye that moves sideways.
// Things at middle depth stay put, nearer ones move against the eye and farther ones move with it. Where a near thing moves
// aside, a second relief shows through that holds only what lies behind; see behind.js.
import { behind } from "./behind.js";

const VERTEX = `#version 300 es
precision highp float;
in vec2 at;                      // 0..1 across the photo, top left first
uniform sampler2D depth;
uniform float aspect, relief;
uniform vec2 eye;                // where the eye is, sideways and up; the photo is 2 tall
uniform float zoom;
out vec2 uv;
const float FAR = 3.0;           // from the eye to the window
void main() {
  uv = at;
  float z = (textureLod(depth, at, 0.0).r - 0.5) * relief;
  float w = FAR - z;
  // Each point sits on its own line of sight, so with the eye in the middle this is exactly the photo.
  vec2 p = vec2((at.x * 2.0 - 1.0) * aspect, 1.0 - at.y * 2.0) * w / FAR;
  vec2 seen = (p * FAR - eye * z) * zoom;
  gl_Position = vec4(seen.x / aspect, seen.y, -z * 0.5 * w, w);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
uniform sampler2D photo;
uniform float aspect, zoom, tall; // tall: height of the canvas in pixels
uniform bool front, grey;
out vec4 colour;
void main() {
  // The surface is torn where it would have to stretch from a near thing to what is behind it.
  vec2 right = dFdx(uv) * vec2(aspect, 1), down = dFdy(uv) * vec2(aspect, 1);
  float share = abs(right.x * down.y - right.y * down.x) * tall * tall * zoom * zoom; // of the photo per point drawn, usually 1
  float solid = front ? smoothstep(0.35, 0.6, share) : 1.0;
  if (solid <= 0.0) discard;
  colour = vec4(texture(photo, uv).rgb, solid);
  // Through the red glass the left eye gets how light things are, not how red, or a red thing would be white for it and black for the other one.
  if (grey) colour.rgb = vec3(dot(colour.rgb, vec3(0.3, 0.59, 0.11)));
}`;

const APART = 0.2; // from the middle to either eye, in the units of `eye`: near and far things then lie a few hundredths of the picture apart

export class Solid {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext("webgl2", { antialias: true }));
    if (!gl) throw new Error("no webgl2");
    const program = (this.program = gl.createProgram());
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
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); // the canvas itself stays opaque
    this.at = Object.fromEntries(["photo", "depth", "aspect", "relief", "eye", "zoom", "tall", "front", "grey"].map((n) => [n, gl.getUniformLocation(program, n)]));
    this.corner = gl.getAttribLocation(program, "at");
    gl.enableVertexAttribArray(this.corner);
    const layer = () => ({ textures: [gl.createTexture(), gl.createTexture()], points: gl.createBuffer(), faces: gl.createBuffer(), count: 0 });
    this.front = layer();
    this.back = layer();
    this.coarse = { ...layer(), textures: this.front.textures }; // the front one with fewer meshes, for slow computers
  }

  load(photo, depth) {
    const { gl } = this;
    this.aspect = photo.width / photo.height;
    this.keep(this.front, [photo, depth]);
    this.keep(this.back, background(photo, depth, 640));
    this.weave(this.front, 640);
    this.weave(this.coarse, 240);
    this.weave(this.back, 240);
    gl.uniform1i(this.at.photo, 0);
    gl.uniform1i(this.at.depth, 1);
  }

  /** Put a layer's pictures on the graphics chip. */
  keep(layer, images) {
    const { gl } = this;
    images.forEach((image, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, layer.textures[unit]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
      for (const zoom of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, zoom, gl.LINEAR);
    });
  }

  /** Give a layer a net of `long` meshes along its long side. */
  weave(layer, long) {
    const { gl } = this;
    const columns = Math.max(2, Math.round(this.aspect >= 1 ? long : long * this.aspect));
    const rows = Math.max(2, Math.round(this.aspect >= 1 ? long / this.aspect : long));
    const points = new Float32Array((columns + 1) * (rows + 1) * 2);
    const faces = new Uint32Array(columns * rows * 6);
    let p = 0, f = 0;
    for (let y = 0; y <= rows; y++) {
      for (let x = 0; x <= columns; x++) {
        points[p++] = x / columns;
        points[p++] = y / rows;
        if (x < columns && y < rows) {
          const a = y * (columns + 1) + x, b = a + columns + 1;
          faces.set([a, b, a + 1, a + 1, b, b + 1], f);
          f += 6;
        }
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.points);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, layer.faces);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    layer.count = faces.length;
  }

  /** `x` and `y` from -1 to 1 say where the eye is; `relief` is how deep the scene is. `size`: draw [width, height] points, not as many as are on screen.
   *  `share`: of that size; well below 1 the net is coarser too, for a computer that can't keep up.
   *  `eyes`: "" for one picture; "glasses" for red-cyan glasses, the left eye in red; "pair" for a picture for each eye, side by side. */
  draw(x, y, relief, size, share = 1, eyes = "") {
    const { gl, canvas } = this;
    if (!this.front.count) return;
    const scale = Math.min(devicePixelRatio, 2);
    const [width, height] = size ?? [canvas.clientWidth, canvas.clientHeight / (eyes === "pair" ? 2 : 1)].map((side) => Math.max(1, Math.round(side * scale * share)));
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.clearColor(0.04, 0.12, 0.24, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(this.at.aspect, this.aspect);
    gl.uniform1f(this.at.relief, relief);
    const reachX = 0.55 * Math.min(1, this.aspect), reachY = 0.35; // less room sideways in a narrow photo
    const apart = eyes ? APART : 0;
    // Just enough closer that the photo's edges stay outside the frame wherever the eye goes.
    const shift = relief / 2 / (3 - relief / 2);
    gl.uniform1f(this.at.zoom, 1 / (1 - shift * Math.max((reachX + apart) / this.aspect, reachY)));
    gl.uniform1f(this.at.tall, height);
    for (const side of eyes ? [-1, 1] : [0]) {
      const left = side < 0, half = Math.floor(width / 2);
      if (eyes === "pair") gl.viewport(left ? 0 : width - half, 0, half, height);
      else gl.viewport(0, 0, width, height);
      if (eyes === "glasses") gl.colorMask(left, !left, !left, true);
      gl.uniform1i(this.at.grey, eyes === "glasses" && left);
      gl.uniform2f(this.at.eye, x * reachX + side * apart, y * reachY);
      this.layers(share);
    }
    gl.colorMask(true, true, true, true);
  }

  layers(share) {
    const { gl } = this;
    for (const layer of [this.back, share < 0.7 ? this.coarse : this.front]) {
      gl.uniform1i(this.at.front, layer !== this.back);
      layer !== this.back ? gl.enable(gl.BLEND) : gl.disable(gl.BLEND);
      gl.clear(gl.DEPTH_BUFFER_BIT); // the front one always covers the back one
      layer.textures.forEach((texture, unit) => (gl.activeTexture(gl.TEXTURE0 + unit), gl.bindTexture(gl.TEXTURE_2D, texture)));
      gl.bindBuffer(gl.ARRAY_BUFFER, layer.points);
      gl.vertexAttribPointer(this.corner, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, layer.faces);
      gl.drawElements(gl.TRIANGLES, layer.count, gl.UNSIGNED_INT, 0);
    }
  }
}

/** The photo and its depth, shrunk, without the rims of the near things. */
function background(photo, depth, long) {
  const scale = Math.min(1, long / Math.max(photo.width, photo.height));
  const [width, height] = [photo.width, photo.height].map((side) => Math.max(1, Math.round(side * scale)));
  const [colours, greys] = [photo, depth].map((image) => {
    const pen = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
    pen.drawImage(image, 0, 0, width, height);
    return pen.getImageData(0, 0, width, height).data;
  });
  const made = behind(colours, Float32Array.from({ length: width * height }, (_, i) => greys[i * 4] / 255), width, height);
  const grey = new Uint8ClampedArray(width * height * 4).fill(255);
  made.depth.forEach((value, i) => grey.fill(Math.round(value * 255), i * 4, i * 4 + 3));
  return [new ImageData(made.rgba, width, height), new ImageData(grey, width, height)];
}
