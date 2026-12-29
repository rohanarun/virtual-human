/* Virtual Human — 3D anatomy viewer (WebGL2, no dependencies).
 *
 * Draws the scan-derived meshes in web/data/anatomy_*.bin.gz (format:
 * vh/anatomy/codec.py) to scale, in metres. decode() also runs in Node, where
 * web/test_engines.mjs checks it against the Python decoder.
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // decoding
  // ---------------------------------------------------------------------------
  async function decode(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const raw = new Uint8Array(await new Response(stream).arrayBuffer());
    const hn = new DataView(raw.buffer).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + hn)));
    let nv = 0, nt = 0, at = 4 + hn;
    for (const p of head.parts) { p.v0 = nv; p.i0 = 3 * nt; nv += p.nv; nt += p.nt; }
    const pos = new Int16Array(3 * nv), idx = new Uint32Array(3 * nt);
    for (let a = 0; a < 3; a++, at += 2 * nv) for (const p of head.parts) {
      let q = 0;
      for (let i = p.v0, e = p.v0 + p.nv; i < e; i++) {
        const z = raw[at + i] | (raw[at + nv + i] << 8);
        q += z & 1 ? -((z + 1) >> 1) : z >> 1;
        pos[3 * i + a] = q;
      }
    }
    const ni = 3 * nt;
    for (const p of head.parts) {
      let next = 0;
      for (let i = p.i0, e = p.i0 + 3 * p.nt; i < e; i++) {
        const c = raw[at + i] | (raw[at + ni + i] << 8);
        idx[i] = p.v0 + next - c;       // absolute, into the shared vertex array
        if (c === 0) next++;
      }
    }
    return { head, pos, idx, nv, nt, grid: head.grid_m };
  }

  function normals(m) {
    const { pos, idx } = m, acc = new Float32Array(pos.length), out = new Int8Array(4 * m.nv);
    for (let i = 0; i < idx.length; i += 3) {
      const a = 3 * idx[i], b = 3 * idx[i + 1], c = 3 * idx[i + 2];
      const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
      const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      acc[a] += x; acc[a + 1] += y; acc[a + 2] += z; acc[b] += x; acc[b + 1] += y; acc[b + 2] += z; acc[c] += x; acc[c + 1] += y; acc[c + 2] += z;
    }
    for (let i = 0; i < m.nv; i++) {
      const x = acc[3 * i], y = acc[3 * i + 1], z = acc[3 * i + 2], s = 127 / (Math.hypot(x, y, z) || 1);
      out[4 * i] = x * s; out[4 * i + 1] = y * s; out[4 * i + 2] = z * s;
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // small matrix helpers (column-major)
  // ---------------------------------------------------------------------------
  function mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[4 * k + r] * b[4 * c + k]; o[4 * c + r] = s; }
    return o;
  }
  function perspective(fy, asp, n, f) {
    const t = 1 / Math.tan(fy / 2), o = new Float32Array(16);
    o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f);
    return o;
  }

  // ---------------------------------------------------------------------------
  // shaders
  // ---------------------------------------------------------------------------
  // Part table texel: rgb = colour, a = 0 hidden, 0.5 see-through, 0.85 solid and never cut, 1 solid.
  const VS = `#version 300 es
  precision highp float; precision highp int; precision highp sampler2D;
  layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNrm; layout(location=2) in uint aPart;
  uniform mat4 uView, uProj; uniform float uGrid; uniform float uPass; uniform sampler2D uTable;
  out vec3 vW, vV, vN; flat out vec3 vCol; flat out uint vPart; flat out float vCuts;
  void main() {
    vec4 t = texelFetch(uTable, ivec2(int(aPart) & 255, int(aPart) >> 8), 0);
    float mode = t.a > 0.75 ? 1.0 : t.a > 0.25 ? 0.5 : 0.0;
    vW = aPos * uGrid; vec4 v = uView * vec4(vW, 1.0); vV = v.xyz; vN = mat3(uView) * aNrm;
    vCol = t.rgb; vPart = aPart; vCuts = t.a > 0.75 && t.a < 0.95 ? 0.0 : 1.0;
    gl_Position = mode == uPass ? uProj * v : vec4(2.0, 2.0, 2.0, 1.0);
  }`;
  const LIGHT = `
  vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }
  vec3 shade(vec3 base, vec3 n, vec3 v) {
    vec3 key = normalize(vec3(-0.45, 0.65, 0.75)), rim = normalize(vec3(0.75, 0.25, -0.55));
    float d = dot(n, key), wrap = max(0.0, (d + 0.25) / 1.25);
    vec3 warm = mix(base * vec3(1.0, 0.82, 0.78), base, smoothstep(0.0, 0.5, wrap));   // light bleeding at the terminator
    vec3 c = warm * wrap * 1.05 * vec3(1.0, 0.97, 0.93);
    c += base * mix(vec3(0.10, 0.10, 0.13), vec3(0.34, 0.37, 0.42), 0.5 + 0.5 * n.y);
    c += base * max(0.0, dot(n, rim)) * vec3(0.35, 0.42, 0.55);
    float s = pow(max(0.0, dot(n, normalize(key + v))), 42.0);
    return c + s * 0.13;
  }`;
  const FS_SOLID = `#version 300 es
  precision highp float; precision highp int;
  in vec3 vW, vV, vN; flat in vec3 vCol; flat in uint vPart; flat in float vCuts; out vec4 o;
  uniform vec4 uCut; ${LIGHT}
  void main() {
    if (vCuts > 0.5 && dot(vW, uCut.xyz) > uCut.w) discard;
    vec3 v = normalize(-vV), n = normalize(vN);
    if (dot(n, v) < 0.0) n = normalize(n - 2.0 * dot(n, v) * v);
    vec3 c = shade(lin(vCol), n, v) * (gl_FrontFacing || dot(uCut.xyz, uCut.xyz) == 0.0 ? 1.0 : 0.5);
    o = vec4(pow(c / (1.0 + 0.18 * c), vec3(1.0 / 2.2)), 1.0);
  }`;
  // The cut face: one large quad on the cutting plane, shown only where the stencil says "inside".
  const VS_CAP = `#version 300 es
  precision highp float; uniform mat4 uView, uProj; uniform vec3 uO, uA, uB;
  void main() { vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; gl_Position = uProj * uView * vec4(uO + q.x * uA + q.y * uB, 1.0); }`;
  const FS_CAP = `#version 300 es
  precision highp float; uniform vec3 uCol; out vec4 o;
  void main() { o = vec4(pow(pow(uCol, vec3(2.2)) * 0.86, vec3(1.0 / 2.2)), 1.0); }`;
  const FS_GHOST = `#version 300 es
  precision highp float; precision highp int;
  in vec3 vW, vV, vN; flat in vec3 vCol; flat in uint vPart; flat in float vCuts; out vec4 o;
  uniform vec4 uCut; uniform vec3 uGhost; uniform vec2 uGhostA;
  void main() {
    if (vCuts > 0.5 && dot(vW, uCut.xyz) > uCut.w) discard;
    float f = 1.0 - abs(dot(normalize(vN), normalize(-vV)));
    o = vec4(mix(vCol, uGhost, 0.55), mix(uGhostA.x, uGhostA.y, pow(f, 2.4)));
  }`;
  const FS_ID = `#version 300 es
  precision highp float; precision highp int;
  in vec3 vW, vV, vN; flat in vec3 vCol; flat in uint vPart; flat in float vCuts; out vec4 o;
  uniform vec4 uCut;
  void main() { if (vCuts > 0.5 && dot(vW, uCut.xyz) > uCut.w) discard; uint i = vPart + 1u; o = vec4(float(i & 255u), float(i >> 8), 0.0, 255.0) / 255.0; }`;
  const VS_Q = `#version 300 es
  out vec2 uv; void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
  const FS_AO = `#version 300 es
  precision highp float; in vec2 uv; out vec4 o;
  uniform sampler2D uDepth; uniform vec4 uP; uniform vec2 uPx; uniform float uRad;   // uP: P00, P11, P22, P32
  vec3 pos(vec2 t) { float z = texture(uDepth, t).r * 2.0 - 1.0; float vz = -uP.w / (z + uP.z); return vec3((t * 2.0 - 1.0) * -vz / uP.xy, vz); }
  void main() {
    if (texture(uDepth, uv).r > 0.9999) { o = vec4(1.0); return; }
    vec3 p = pos(uv);
    vec3 r = pos(uv + vec2(uPx.x, 0.0)) - p, l = p - pos(uv - vec2(uPx.x, 0.0)), u = pos(uv + vec2(0.0, uPx.y)) - p, d = p - pos(uv - vec2(0.0, uPx.y));
    vec3 n = normalize(cross(abs(r.z) < abs(l.z) ? r : l, abs(u.z) < abs(d.z) ? u : d));
    float a0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2832, occ = 0.0;
    float R = uRad * uP.y * 0.5 / -p.z;
    for (int i = 0; i < 14; i++) {
      float f = (float(i) + 0.5) / 14.0, a = a0 + float(i) * 2.39996;
      vec3 w = pos(uv + vec2(cos(a), sin(a)) * R * sqrt(f) * vec2(uPx.x / uPx.y, 1.0)) - p;
      float dd = dot(w, w);
      occ += max(0.0, dot(w, n) - 0.0006) / (sqrt(dd) + 1e-5) * max(0.0, 1.0 - dd / (uRad * uRad));
    }
    o = vec4(clamp(1.0 - occ / 14.0 * 2.3, 0.0, 1.0));
  }`;
  const FS_OUT = `#version 300 es
  precision highp float; in vec2 uv; out vec4 o;
  uniform sampler2D uCol, uAO, uDepth; uniform vec2 uPx; uniform vec3 uBg;
  void main() {
    vec4 c = texture(uCol, uv); float a = 0.0;
    for (int y = -1; y <= 2; y++) for (int x = -1; x <= 2; x++) a += texture(uAO, uv + (vec2(x, y) - 0.5) * uPx).r;
    a /= 16.0;
    vec2 q = uv - vec2(0.5, 0.52);
    vec3 bg = uBg * (1.0 + 0.55 * exp(-dot(q, q) * 7.0));
    o = vec4(bg * (1.0 - c.a) + c.rgb * mix(vec3(0.62, 0.52, 0.52) * a + 0.38 * a * a, vec3(1.0), a), 1.0);
  }`;

  function program(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }

  // ---------------------------------------------------------------------------
  // viewer
  // ---------------------------------------------------------------------------
  const FOV = 0.46, NOCUT = [0, 0, 0, 1];

  function Viewer(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available");
    this.canvas = canvas; this.gl = gl; this.model = null; this.dirty = true;
    this.cam = { yaw: 0, pitch: 0, dist: 4.2, target: [0, 0.86, 0] }; this.goal = null;
    this.bg = [0.05, 0.07, 0.1]; this.ghost = [0.72, 0.82, 0.95]; this.ghostA = [0.035, 0.5]; this.cut = null;
    this.buffers = {};
    this.setup();
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => { this.setup(); this.buffers = {}; this.size = null; if (this.model) this.show(this.model); });
  }

  Viewer.prototype.setup = function () {
    const gl = this.gl;
    this.pr = { solid: program(gl, VS, FS_SOLID), cap: program(gl, VS_CAP, FS_CAP), ghost: program(gl, VS, FS_GHOST), id: program(gl, VS, FS_ID), ao: program(gl, VS_Q, FS_AO), out: program(gl, VS_Q, FS_OUT) };
    this.empty = gl.createVertexArray();
    this.pickFb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFb);
    const c = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, c); gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, 1, 1);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, c);
    const d = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, d); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, 1, 1);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, d);
  };

  // Turn decoded meshes into something drawable. Bounds are kept per part for framing.
  Viewer.prototype.prepare = function (m) {
    const N = normals(m), inter = new ArrayBuffer(12 * m.nv), s16 = new Int16Array(inter), u16 = new Uint16Array(inter), s8 = new Int8Array(inter);
    m.head.parts.forEach((p, k) => {
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      for (let i = p.v0; i < p.v0 + p.nv; i++) {
        for (let a = 0; a < 3; a++) { const q = m.pos[3 * i + a]; s16[6 * i + a] = q; if (q < lo[a]) lo[a] = q; if (q > hi[a]) hi[a] = q; s8[12 * i + 8 + a] = N[4 * i + a]; }
        u16[6 * i + 3] = k;
      }
      p.lo = lo.map((x) => x * m.grid); p.hi = hi.map((x) => x * m.grid);
    });
    return { head: m.head, grid: m.grid, vertices: inter, idx: m.idx, table: new Uint8Array(4 * 256 * Math.ceil(m.head.parts.length / 256)), scale: 1 };
  };

  Viewer.prototype.show = function (model) {
    const gl = this.gl, key = model.head.sex;
    if (!this.buffers[key]) {
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, model.vertices, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.SHORT, false, 12, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.BYTE, true, 12, 8);
      gl.enableVertexAttribArray(2); gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_SHORT, 12, 6);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, model.idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 256, model.table.length / 1024);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.buffers[key] = { vao, tex };
    }
    this.model = model; this.tableDirty = this.dirty = true;
  };

  // style(part) -> [r, g, b, mode] with colours 0-255 and mode 0 hidden, 1 see-through, 2 solid, 3 solid and left whole by a cut
  Viewer.prototype.style = function (fn) {
    const t = this.model.table; let changed = false, ghosts = false;
    this.model.head.parts.forEach((p, i) => {
      const s = fn(p), v = [s[0] | 0, s[1] | 0, s[2] | 0, [0, 128, 255, 217][s[3]]];
      if (s[3] === 1) ghosts = true;
      for (let a = 0; a < 4; a++) if (t[4 * i + a] !== v[a]) { t[4 * i + a] = v[a]; changed = true; }
      p.mode = s[3];
    });
    this.ghosts = ghosts;
    if (changed) this.tableDirty = this.dirty = true;
  };

  // cut: null or { normal: [x, y, z], at: metres }. The side the normal points to is removed.
  Viewer.prototype.setCut = function (c) { this.cut = c; this.dirty = true; };

  Viewer.prototype.targets = function (w, h) {
    if (this.size && this.size[0] === w && this.size[1] === h) return;
    const gl = this.gl; if (this.size) for (const x of this.trash) x();
    this.size = [w, h]; this.trash = [];
    const tex = (ifmt, ww, hh, filter) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, ifmt, ww, hh);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, filter);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      this.trash.push(() => gl.deleteTexture(t)); return t;
    };
    const fbo = (bind) => { const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); bind(); this.trash.push(() => gl.deleteFramebuffer(f)); return f; };
    const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    const rb = (fmt, att) => { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, fmt, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, att, gl.RENDERBUFFER, r); this.trash.push(() => gl.deleteRenderbuffer(r)); };
    this.ms = fbo(() => { rb(gl.RGBA8, gl.COLOR_ATTACHMENT0); rb(gl.DEPTH24_STENCIL8, gl.DEPTH_STENCIL_ATTACHMENT); });
    this.tCol = tex(gl.RGBA8, w, h, gl.LINEAR); this.tDep = tex(gl.DEPTH24_STENCIL8, w, h, gl.NEAREST);
    this.rs = fbo(() => { gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tCol, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.TEXTURE_2D, this.tDep, 0); });
    this.aoSize = [Math.max(1, w >> 1), Math.max(1, h >> 1)]; this.tAO = tex(gl.R8, this.aoSize[0], this.aoSize[1], gl.LINEAR);
    this.aoFb = fbo(() => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tAO, 0));
  };

  Viewer.prototype.matrices = function (asp) {
    const { yaw, pitch, dist, target: t } = this.cam, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = [cy, 0, -sy], z = [sy * cp, sp, cy * cp], y = [-sy * sp, cp, -cy * sp], dot = (a) => a[0] * t[0] + a[1] * t[1] + a[2] * t[2];
    const V = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x), -dot(y), -dot(z) - dist, 1]);
    return { V, P: perspective(FOV, asp, Math.max(0.03, dist - 1.7), dist + 1.7), right: x, up: y };
  };

  Viewer.prototype.draw = function (prog, M, pass) {
    const gl = this.gl, b = this.buffers[this.model.head.sex], u = prog.u;
    gl.useProgram(prog.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, b.tex); gl.uniform1i(u.uTable, 0);
    gl.uniformMatrix4fv(u.uView, false, M.V); gl.uniformMatrix4fv(u.uProj, false, M.P);
    gl.uniform1f(u.uGrid, this.model.grid * this.model.scale); gl.uniform1f(u.uPass, pass);
    if (u.uCut) gl.uniform4fv(u.uCut, this.cut ? [...this.cut.normal, this.cut.at * this.model.scale] : NOCUT);
    gl.bindVertexArray(b.vao); gl.drawElements(gl.TRIANGLES, this.model.idx.length, gl.UNSIGNED_INT, 0);
  };

  // Fill the cut faces. For each closed structure the plane crosses, count its surfaces
  // behind the plane along every view ray (back faces +1, front faces -1): non-zero means
  // the ray starts inside it, and the plane is painted there. Larger structures go first,
  // so that nested ones (vessels in the liver, chambers in the heart) end up on top.
  Viewer.prototype.caps = function (M, w, h) {
    const gl = this.gl, s = this.model.scale, nrm = this.cut.normal, at = this.cut.at * s, ax = nrm.indexOf(1), t = this.model.table;
    const list = [];
    this.model.head.parts.forEach((p, i) => {
      if (p.mode === 2 && p.solid && p.lo[ax] * s < at && p.hi[ax] * s > at) list.push([(p.hi[0] - p.lo[0]) * (p.hi[1] - p.lo[1]) * (p.hi[2] - p.lo[2]), p, i]);
    });
    list.sort((a, b) => b[0] - a[0]);
    const VP = mul(M.P, M.V), solid = this.pr.solid, cap = this.pr.cap, b = this.buffers[this.model.head.sex];
    const O = [0, 0.9, 0], A = [0, 0, 0], B = [0, 0, 0]; O[ax] = at; A[(ax + 1) % 3] = 1.5; B[(ax + 2) % 3] = 1.5;
    gl.useProgram(cap.p); gl.uniformMatrix4fv(cap.u.uView, false, M.V); gl.uniformMatrix4fv(cap.u.uProj, false, M.P);
    gl.uniform3fv(cap.u.uO, O); gl.uniform3fv(cap.u.uA, A); gl.uniform3fv(cap.u.uB, B);
    gl.enable(gl.STENCIL_TEST); gl.enable(gl.SCISSOR_TEST);
    for (const [, p, i] of list) {
      let x0 = 1, x1 = -1, y0 = 1, y1 = -1;       // screen box of the structure
      for (let k = 0; k < 8; k++) {
        const v = [(k & 1 ? p.hi : p.lo)[0] * s, (k & 2 ? p.hi : p.lo)[1] * s, (k & 4 ? p.hi : p.lo)[2] * s], q = [0, 1, 3].map((r) => VP[r] * v[0] + VP[4 + r] * v[1] + VP[8 + r] * v[2] + VP[12 + r]);
        if (q[2] <= 0.01) { x0 = y0 = -1; x1 = y1 = 1; break; }
        x0 = Math.min(x0, q[0] / q[2]); x1 = Math.max(x1, q[0] / q[2]); y0 = Math.min(y0, q[1] / q[2]); y1 = Math.max(y1, q[1] / q[2]);
      }
      const sx = Math.max(0, Math.floor((x0 + 1) / 2 * w) - 1), sy = Math.max(0, Math.floor((y0 + 1) / 2 * h) - 1), ex = Math.min(w, Math.ceil((x1 + 1) / 2 * w) + 1), ey = Math.min(h, Math.ceil((y1 + 1) / 2 * h) + 1);
      if (ex <= sx || ey <= sy) continue;
      gl.scissor(sx, sy, ex - sx, ey - sy);
      gl.colorMask(false, false, false, false); gl.depthMask(false); gl.depthFunc(gl.ALWAYS); gl.stencilFunc(gl.ALWAYS, 0, 255);
      gl.stencilOpSeparate(gl.BACK, gl.KEEP, gl.KEEP, gl.INCR_WRAP); gl.stencilOpSeparate(gl.FRONT, gl.KEEP, gl.KEEP, gl.DECR_WRAP);
      gl.useProgram(solid.p); gl.bindVertexArray(b.vao); gl.drawElements(gl.TRIANGLES, 3 * p.nt, gl.UNSIGNED_INT, 4 * p.i0);
      gl.colorMask(true, true, true, true); gl.depthMask(true); gl.depthFunc(gl.LEQUAL); gl.stencilFunc(gl.NOTEQUAL, 0, 255); gl.stencilOp(gl.KEEP, gl.ZERO, gl.ZERO);
      gl.useProgram(cap.p); gl.uniform3f(cap.u.uCol, t[4 * i] / 255, t[4 * i + 1] / 255, t[4 * i + 2] / 255);
      gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    gl.disable(gl.STENCIL_TEST); gl.disable(gl.SCISSOR_TEST);
  };

  Viewer.prototype.uploadTable = function () {
    if (!this.tableDirty) return;
    const gl = this.gl; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.buffers[this.model.head.sex].tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, this.model.table.length / 1024, gl.RGBA, gl.UNSIGNED_BYTE, this.model.table);
    this.tableDirty = false;
  };

  Viewer.prototype.render = function (dt) {
    this.animate(dt || 0);
    const gl = this.gl, c = this.canvas, d = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(c.clientWidth * d)), h = Math.max(1, Math.round(c.clientHeight * d));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; this.dirty = true; }
    if (!this.dirty || !this.model || gl.isContextLost()) return false;
    this.dirty = false;
    this.targets(w, h); this.uploadTable();
    const M = this.matrices(w / h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms); gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    this.draw(this.pr.solid, M, 1);
    if (this.cut) this.caps(M, w, h);
    // depth of the solid structures only, for ambient occlusion
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.rs);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.ms);
    if (this.ghosts) {      // nearest see-through surface only: depth first, then colour
      gl.colorMask(false, false, false, false); this.draw(this.pr.ghost, M, 0.5); gl.colorMask(true, true, true, true);
      gl.useProgram(this.pr.ghost.p); gl.uniform3fv(this.pr.ghost.u.uGhost, this.ghost); gl.uniform2fv(this.pr.ghost.u.uGhostA, this.ghostA);
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      this.draw(this.pr.ghost, M, 0.5); gl.depthMask(true); gl.disable(gl.BLEND);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.rs);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(this.empty);
    const bind = (unit, t, loc) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(loc, unit); };
    let q = this.pr.ao; gl.useProgram(q.p); gl.bindFramebuffer(gl.FRAMEBUFFER, this.aoFb); gl.viewport(0, 0, ...this.aoSize);
    bind(0, this.tDep, q.u.uDepth); gl.uniform4f(q.u.uP, M.P[0], M.P[5], M.P[10], M.P[14]); gl.uniform2f(q.u.uPx, 1 / w, 1 / h);
    gl.uniform1f(q.u.uRad, Math.min(0.03, 0.009 * this.cam.dist)); gl.drawArrays(gl.TRIANGLES, 0, 3);
    q = this.pr.out; gl.useProgram(q.p); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
    bind(0, this.tCol, q.u.uCol); bind(1, this.tAO, q.u.uAO); gl.uniform2f(q.u.uPx, 1 / this.aoSize[0], 1 / this.aoSize[1]); gl.uniform3fv(q.u.uBg, this.bg);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  };

  // Structure under a point in CSS pixels. See-through structures count only when nothing solid is there.
  Viewer.prototype.pick = function (x, y) {
    if (!this.model) return null;
    const gl = this.gl, w = this.canvas.clientWidth, h = this.canvas.clientHeight, M = this.matrices(w / h);
    this.uploadTable();
    const nx = 2 * x / w - 1, ny = 1 - 2 * y / h;
    M.P = mul(new Float32Array([w, 0, 0, 0, 0, h, 0, 0, 0, 0, 1, 0, -nx * w, -ny * h, 0, 1]), M.P);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFb); gl.viewport(0, 0, 1, 1); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    const px = new Uint8Array(4);
    for (const pass of [1, 0.5]) {
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); this.draw(this.pr.id, M, pass);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const i = px[0] | (px[1] << 8); if (i) return this.model.head.parts[i - 1];
    }
    return null;
  };

  // --- camera
  Viewer.prototype.frame = function (parts, yaw, pitch, margin) {
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], s = this.model.scale;
    for (const p of parts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p.lo[a] * s); hi[a] = Math.max(hi[a], p.hi[a] * s); }
    if (lo[0] > hi[0]) return;
    const y = yaw === undefined ? this.cam.yaw : yaw, ph = pitch === undefined ? this.cam.pitch : pitch;
    const asp = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight), tan = Math.tan(FOV / 2);
    const wx = Math.abs(Math.cos(y)) * (hi[0] - lo[0]) + Math.abs(Math.sin(y)) * (hi[2] - lo[2]), wd = Math.abs(Math.sin(y)) * (hi[0] - lo[0]) + Math.abs(Math.cos(y)) * (hi[2] - lo[2]);
    const dist = (margin || 1.12) * Math.max((hi[1] - lo[1]) / 2 / tan, wx / 2 / (tan * asp)) + wd / 2;
    this.goal = { yaw: y, pitch: ph, dist: Math.max(0.12, dist), target: lo.map((v, a) => (v + hi[a]) / 2) };
  };
  Viewer.prototype.snap = function () { if (this.goal) { Object.assign(this.cam, this.goal); this.goal = null; this.dirty = true; } };
  Viewer.prototype.animate = function (dt) {
    const g = this.goal, c = this.cam; if (!g) return;
    const k = 1 - Math.exp(-dt * 7); let turn = (g.yaw - c.yaw) % (2 * Math.PI);
    if (turn > Math.PI) turn -= 2 * Math.PI; if (turn < -Math.PI) turn += 2 * Math.PI;
    c.yaw += turn * k; c.pitch += (g.pitch - c.pitch) * k; c.dist *= Math.pow(g.dist / c.dist, k);
    for (let a = 0; a < 3; a++) c.target[a] += (g.target[a] - c.target[a]) * k;
    this.dirty = true;
    if (Math.abs(turn) < 1e-3 && Math.abs(g.dist / c.dist - 1) < 1e-3 && Math.hypot(...g.target.map((v, a) => v - c.target[a])) < 1e-3) this.goal = null;
  };
  Viewer.prototype.orbit = function (dx, dy) { this.goal = null; this.cam.yaw -= dx * 0.008; this.cam.pitch = Math.max(-1.5, Math.min(1.5, this.cam.pitch + dy * 0.008)); this.dirty = true; };
  Viewer.prototype.zoom = function (f) { this.goal = null; this.cam.dist = Math.max(0.1, Math.min(7, this.cam.dist * f)); this.dirty = true; };
  Viewer.prototype.pan = function (dx, dy) {
    this.goal = null; const M = this.matrices(1), s = 2 * this.cam.dist * Math.tan(FOV / 2) / this.canvas.clientHeight;
    for (let a = 0; a < 3; a++) this.cam.target[a] += (-dx * M.right[a] + dy * M.up[a]) * s;
    this.dirty = true;
  };

  const api = { decode, normals, Viewer };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.VHBody3D = api;
})(typeof window !== "undefined" ? window : globalThis);
