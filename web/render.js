// WebGL2 renderer: the video seen only through discs at the joints.
//
// Every disc is pasted where it was cut, so all discs share one mapping from source pixels to canvas pixels
// (canvas = zoom * source + offset). One full-canvas pass therefore draws them all: per pixel, the union of the
// discs' antialiased coverage, then the video at the mapped position. The cost is one shader pass over the
// canvas whatever the disc size.
// Pixel conventions follow the earlier Python renderer: pixel (x, y) has its centre at integer (x, y),
// y down, and a disc of radius r covers a pixel at distance d with clamp(r - d + 0.5, 0, 1).

const VERT = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const MAX_DISCS = 128;            // 13 per person; uniform vectors are plentiful (WebGL2 guarantees 224)
const COMPOSITE = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec2 uSrcSize;    // video size in source px (the original's, whatever size the texture is)
uniform float uCanvasH;
uniform float uZoom;
uniform vec2 uOffset;     // canvas px = zoom * source px + offset
uniform int uN;
uniform vec3 uDiscs[${MAX_DISCS}];   // centre x, centre y, radius (canvas px)
uniform vec3 uBg;
out vec4 o;
void main() {
  vec2 p = vec2(gl_FragCoord.x - 0.5, uCanvasH - gl_FragCoord.y - 0.5);
  vec2 s = (p - uOffset) / uZoom;                       // source px
  float keep = 1.0;
  for (int j = 0; j < uN; j++) {
    vec3 d = uDiscs[j];
    keep *= 1.0 - clamp(d.z - distance(p, d.xy) + 0.5, 0.0, 1.0);
  }
  float a = 1.0 - keep;
  vec3 c = uBg;
  if (a > 0.0) c = mix(uBg, textureLod(uSrc, (s + 0.5) / uSrcSize, 0.0).rgb, a);   // edge: replicate
  o = vec4(c, 1.0);
}`;

function compile(gl, vs, fs) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const loc = {};
  const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const name = gl.getActiveUniform(prog, i).name.replace(/\[0\]$/, '');
    loc[name] = gl.getUniformLocation(prog, name);
  }
  return { prog, loc };
}

function texture(gl) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);   // = replicate the edge
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

export class DiscRenderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false,
                                             premultipliedAlpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl;
    this.canvas = canvas;
    this.comp = compile(gl, VERT, COMPOSITE);
    this.vao = gl.createVertexArray();
    this.video = texture(gl);
    this.size = [0, 0];            // video size
    this.discBuf = new Float32Array(MAX_DISCS * 3);
    this.hasFrame = false;
  }

  static get maxDiscs() { return MAX_DISCS; }

  /** Upload the frame the video element shows now. */
  upload(video) {
    if (video.readyState < 2 || !video.videoWidth) return false;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.video);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    // source px: the original's size when given (a light copy of the video maps to the same source px)
    this.size = this.srcSize?.[0] ? this.srcSize : [video.videoWidth, video.videoHeight];
    this.hasFrame = true;
    return true;
  }

  /**
   * Draw one frame into the canvas.
   * discs: Float32Array of (cx, cy, r) in canvas px; n: how many; zoom, offset: canvas = zoom * source + offset;
   * bg: [r, g, b] 0-255.
   */
  render({ discs, n, zoom, offset, bg = [0, 0, 0] }) {
    const gl = this.gl;
    const cw = this.canvas.width, ch = this.canvas.height;
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND);
    if (!this.hasFrame) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, cw, ch);
      gl.clearColor(bg[0] / 255, bg[1] / 255, bg[2] / 255, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }
    const m = Math.min(n, MAX_DISCS);
    this.discBuf.fill(0);
    this.discBuf.set(discs.subarray(0, m * 3));
    const { prog, loc } = this.comp;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, cw, ch);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.video);
    gl.uniform1i(loc.uSrc, 0);
    gl.uniform2f(loc.uSrcSize, this.size[0], this.size[1]);
    gl.uniform1f(loc.uCanvasH, ch);
    gl.uniform1f(loc.uZoom, zoom);
    gl.uniform2f(loc.uOffset, offset[0], offset[1]);
    gl.uniform1i(loc.uN, m);
    gl.uniform3fv(loc.uDiscs, this.discBuf);
    gl.uniform3f(loc.uBg, bg[0] / 255, bg[1] / 255, bg[2] / 255);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
