// The 3D view: the photo as a relief behind a window, seen by an eye that moves sideways.
// Things at middle depth stay put, nearer ones move against the eye and farther ones move with it.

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
precision mediump float;
in vec2 uv;
uniform sampler2D photo;
out vec4 colour;
void main() { colour = texture(photo, uv); }`;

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
    this.at = Object.fromEntries(["photo", "depth", "aspect", "relief", "eye", "zoom"].map((n) => [n, gl.getUniformLocation(program, n)]));
    this.textures = [gl.createTexture(), gl.createTexture()];
    this.points = gl.createBuffer();
    this.faces = gl.createBuffer();
    this.count = 0;
  }

  load(photo, depth) {
    const { gl } = this;
    this.aspect = photo.width / photo.height;
    [photo, depth].forEach((image, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[unit]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
      for (const zoom of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, zoom, gl.LINEAR);
    });
    gl.uniform1i(this.at.photo, 0);
    gl.uniform1i(this.at.depth, 1);

    const long = 640;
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
    gl.bindBuffer(gl.ARRAY_BUFFER, this.points);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    const at = gl.getAttribLocation(this.program, "at");
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.faces);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    this.count = faces.length;
  }

  /** `x` and `y` from -1 to 1 say where the eye is; `relief` is how deep the scene is. */
  draw(x, y, relief) {
    const { gl, canvas } = this;
    if (!this.count) return;
    const scale = Math.min(devicePixelRatio, 2);
    const width = Math.round(canvas.clientWidth * scale), height = Math.round(canvas.clientHeight * scale);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.04, 0.12, 0.24, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(this.at.aspect, this.aspect);
    gl.uniform1f(this.at.relief, relief);
    const reachX = 0.55 * Math.min(1, this.aspect), reachY = 0.35; // less room sideways in a narrow photo
    gl.uniform2f(this.at.eye, x * reachX, y * reachY);
    // Just enough closer that the photo's edges stay outside the frame wherever the eye goes.
    const shift = relief / 2 / (3 - relief / 2);
    gl.uniform1f(this.at.zoom, 1 / (1 - shift * Math.max(reachX / this.aspect, reachY)));
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}
