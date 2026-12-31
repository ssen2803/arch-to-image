/* מודל תלת-ממד שמסובבים בדפדפן. קורא את הקובץ של src/mesh.py. WebGL2 בלבד, בלי ספריות ובלי פנייה לרשת.
   VIEWER(canvas, bytes, {pick, view}) -> {mode, hide, cut, reset, info}. view(at, {hide, cut}) נקראת אחרי כל ציור;
   at([x, y, z]) -> [ימינה, למטה, מרחק], בפיקסלים.
   MODEL(root, bytes, 'he'|'en'): אותו דבר עם סרגל כלים, ועם סימונים (info.places) שלחיצה עליהם מראה מה הדו"ח אומר על
   המקום. */
const VIEWER = (() => {
  const COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DShadow;
precision highp usampler2D;
uniform vec3 COL[20], SRC[7], DOME;
uniform vec3 eye, sun;
uniform mat4 M, SM;
uniform float cell, unit, cut, rough;
uniform int hide, mode, pass_, wet, lead, paved;
uniform vec2 sz;
uniform sampler2D near_;
uniform sampler2DShadow sh;
uniform usampler2D land;
uniform float landCell;
`;
  const LIGHT = `
float h(float a, float b) {
  return abs(fract(sin(mod(a * 127.1 + b * 311.7, 6283.185)) * 43758.5453));
}

float soft(vec2 p) {
  vec2 a = floor(p), f = p - a;
  f = f * f * (3. - 2. * f);
  return mix(mix(h(a.x, a.y), h(a.x + 1., a.y), f.x), mix(h(a.x, a.y + 1.), h(a.x + 1., a.y + 1.), f.x), f.y);
}

float shade(vec3 p, vec3 n) {
  // קיר אלכסוני בנוי ממדרגות: בלי ההזזה כל מדרגה מטילה צל על שכנתה
  vec4 q = SM * vec4(p + n * (n.z > .5 ? .06 : .22) + sun * .03, 1.);
  vec3 c = q.xyz * .5 + .5;
  if (any(lessThan(c, vec3(0))) || any(greaterThan(c, vec3(1)))) return 1.;
  vec2 e = vec2(1. / float(textureSize(sh, 0).x), 0);
  float s = 0.;
  for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) s += texture(sh,
      vec3(c.xy + vec2(i, j) * e.x, c.z - .0006));
  return s / 9.;
}

vec3 lit(vec3 c, vec3 p, vec3 n) {
  float a = 1. - clamp(texture(near_, p.xy / sz).r - p.z, 0., 3.) / 5.;
  float l = max(dot(n, sun), 0.) * shade(p, n);
  return pow(clamp(c * (l * .95 * vec3(1., .93, .80) + a * (.36 + .1 * n.z) * vec3(.86, .95, 1.1)), 0., 1.), vec3(.92));
}

float fine(vec2 p, float w) {
  return clamp(1.5 - 8. * w, 0., 1.) * (soft(p * 4.3 + vec2(3, 0)) + .7 * soft(p * 9.7 + vec2(0, 5)) - .85);
}  // מרקם של טיח ואדמה, נעלם מרחוק. w: כמה מטרים בפיקסל

vec3 by(vec3 q, vec3 c) {
  return q * clamp(.45 + .75 * (c.r + c.g + c.b) / 3., 0., 1.);
}`;
  const VS = COMMON + `
layout(location = 0) in vec3 at;
layout(location = 1) in vec2 size;
layout(location = 2) in uint attr;
layout(location = 3) in vec3 nrm;
out vec3 P;
flat out vec3 N;
flat out uint A;
out float B;
void main() {
  int d = int(attr >> 14 & 7u), src = int(attr >> 5 & 7u), cov = int(attr >> 11 & 7u);
  uint a = attr;
  if (wet > 0 && (int(attr & 31u) == 9 || (src == 3 && int(attr >> 8 & 7u) == 0))) {
    src = wet;
    a = (attr & ~224u) | uint(wet) << 5;
  }  // מים ודופן של בור: המקור שלהם הוא wet
  vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec3 p = at * vec3(cell, cell, unit), D;
  // כל מלבן גדול בשבריר פיקסל, כדי שלא יישארו סדקים בין מלבנים שכנים
  vec2 g = pass_ == 1 ? vec2(0) : (c * 2. - 1.) * distance(eye, p) * 2e-4;
  if (d < 2) {
    p += vec3(0, c.x * size.x * cell + g.x, c.y * size.y * unit + g.y);
    D = vec3(d == 0 ? 1 : -1, 0, 0);
  } else if (d < 4) {
    p += vec3(c.x * size.x * cell + g.x, 0, c.y * size.y * unit + g.y);
    D = vec3(0, d == 2 ? 1 : -1, 0);
  } else {
    p += vec3(c * size * cell + g, 0);
    D = vec3(0, 0, d == 4 ? 1 : -1);
  }
  bool off = (hide >> src & 1) == 1 || (cov > 0 && (hide >> cov & 1) == 0) || (d > 3 && p.z > cut);
  p.z = min(p.z, cut);
  P = p;
  N = nrm;
  A = a;
  B = dot(D, eye - p);
  // בלי חתך ובלי הסתרה אי אפשר לראות פנים של קיר, והן רק היו מציצות מבעד לסדקים שבין הפאות
  if (B < 0. && pass_ != 1 && hide == 0 && cut > 999.) off = true;
  gl_Position = off ? vec4(2, 2, 2, 1) : M * vec4(p, 1);
}`;
  const FS = COMMON + LIGHT + `
in vec3 P;
flat in vec3 N;
flat in uint A;
in float B;
out vec4 o;
vec3 tint(int s) {
  float v = float(A >> 17 & 127u);
  return s == 2 && v > 0. ? mix(mix(SRC[2], vec3(1), .68), SRC[2] * vec3(.80, .68, .5), (v - 1.) / 100.) : SRC[s];
}  // קיר מוצע: כהה יותר ככל שיותר הצעות מסכימות

void main() {
  int m = int(A & 31u), s = int(A >> 5 & 7u), b = int(A >> 8 & 7u), d = int(A >> 14 & 7u);
  bool back = B < 0.;
  vec2 px = fwidth(P.xy);
  float w = max(px.x, px.y);
  if (pass_ == 1) {
    o = vec4(1);
    return;
  }
  if (pass_ == 2) {
    o = vec4(float(m), float(back ? b : s), float(A >> 17 & 127u) * 2. + (back ? 1. : 0.), 255.) / 255.;
    return;
  }
  if (back) {
    o = vec4(tint(b) * .94, 1);
    return;
  }  // חתך: רואים את פנים הקיר, בצבע המקור של הבסיס שלו
  vec3 n = normalize(N), c = COL[m];
  bool flat_ = d > 3, dome = m == 3 && n.z > .05 && n.z < .9999;
  float t;
  if (dome) c = DOME;  // כיפה: הצבע מגיע מהמודל (dome ב-render3d.py). במודל ישן אין צבע כזה, והכיפה נשארת בצבע הגג
  // משקוף: אבן אחת. בקיר האבנים נמדדות לאורך הציר הקרוב, ועל הדופן הצרה של מדרגת רשת אין מישק אנכי (כמו tex
  // ב-render3d.py)
  if (!flat_ && m == 10) t = 1.02;
  else if (!flat_ && (m == 2 || m == 14)) {
    float r = P.z / .32, v = abs(n.y) > abs(n.x) ? P.x : P.y, u = v / .55 + .5 * mod(floor(r), 2.),
        f = clamp(1.2 - 1.6 * max(fwidth(P.z / .32), fwidth(u)), 0., 1.);
    t = .9 + .2 * mix(.5, h(floor(u), floor(r)), f) - .22 * f * float(fract(r) < .09
        || (fract(u) < .05 && abs(v / cell - round(v / cell)) > .02));
    if (m == 2) t = .96 + (t - .96) * rough;
  // רעפי חרס: שורות לפי הגובה, וטורים במורד גג שמקביל לצירים (כמו shingles ב-render3d.py)
  } else if (m == 12 && flat_ && n.z < .99) {
    vec2 g = normalize(n.xy);
    float r = -P.z / .21, u = (P.y * g.x - P.x * g.y) / .4, e = float(min(abs(g.x), abs(g.y)) < .04),
        f = clamp(1.4 - 5. * w, 0., 1.);
    if (lead == 1) {
      float q = fract(u * .5);
      t = mix(1., .94 + .12 * h(floor(u * .5), floor(r / 4.)), e * f);
      n = normalize(n + vec3(-g.y, g.x, 0) * (.7 * e * f * (float(q < .07) - float(q >= .07 && q < .14))));
    }  // גג עופרת: לוחות חלקים ותפרים
    else {
      t = .9 + .2 * mix(.5, h(floor(u), floor(r)), e * f) - .18 * f * float(fract(r) < .2);
      n = normalize(n + vec3(-g.y, g.x, 0) * (.45 * e * f * sin(6.28319 * u)));
    }
  } else t = .93 + .12 * (.4 * soft(P.xy * 1.5) + .6 * soft(P.xy * .22) + (m == 3
      || m == 13 ? .8 * fine(P.xy, w) : 0.));
  vec3 k = lit(c * t, P, n);
  o = vec4(mode == 1 ? by(tint(s), k) : k, 1);
}`;
  const GV = COMMON + `
layout(location = 0) in vec3 at;
out vec3 P;
void main() {
  P = at;
  gl_Position = M * vec4(at, 1);
}`;
  const GF = COMMON + LIGHT + `
in vec3 P;
out vec4 o;
void main() {
  if (pass_ == 1) {
    o = vec4(1);
    return;
  }
  ivec2 n = textureSize(land, 0);
  vec2 q = P.xy / landCell - .5;
  ivec2 a = ivec2(floor(q));
  vec2 f = q - vec2(a);
  ivec2 c = clamp(ivec2(round(q)), ivec2(0), n - 1);
  uint m = texelFetch(land, c, 0).r;
  if (m == 9u) {
    if (wet == 0 || (hide >> wet & 1) == 0) discard;
    m = 1u;
  }
  if (pass_ == 2) {
    o = vec4(float(m), 4., 0., 255.) / 255.;
    return;
  }
  vec3 k = vec3(0);
  float w = 0.;
  for (int i = 0; i < 4; i++) {
    ivec2 e = ivec2(i & 1, i >> 1);
    uint v = texelFetch(land, clamp(a + e, ivec2(0), n - 1), 0).r;
    if (v == 9u) v = 1u;
    float g = (e.x == 1 ? f.x : 1. - f.x) * (e.y == 1 ? f.y : 1. - f.y);
    k += COL[v] * g;
    w += g;
  }
  float t = .4 * soft(P.xy * 1.5) + .6 * soft(P.xy * .22) + 1.1 * (soft(P.xy * .06 + vec2(7, 0)) - .5);
  vec3 dx = dFdx(P), dy = dFdy(P);
  t += .8 * fine(P.xy, max(length(dx.xy), length(dy.xy)));
  vec3 nn = normalize(cross(dx, dy));
  nn *= sign(nn.z);
  t = .93 + .12 * t;
  if (paved == 1 && m == 4u) {
    float v = P.y / .9, r = floor(v), u = P.x / 1.3 + 7. * h(r, 3.),
        f = clamp(1.4 - 10. * max(length(dx.xy), length(dy.xy)), 0., 1.);
    t = .93 + .13 * mix(.5, h(floor(u), r), f) - .2 * f * float(fract(v) < .05 || fract(u) < .035);
  }  // לוחות ריצוף (כמו tex ב-render3d.py), נעלמים מרחוק
  k = lit(k / w * t, P, nn);
  o = vec4(mode == 1 ? by(SRC[4], k) : k, 1);
}`;
  const V = {
    sub: (a, b) => a.map((v, i) => v - b[i]),
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
    unit: a => {
      const n = Math.hypot(...a);
      return a.map(v => v / n);
    }
  };

  const mul = (a, b) => {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return o;
  };

  /* מבט אל f. מזרח מימין כשמביטים צפונה: בסצנה y גדל דרומה */
  function look(e, f) {
    const r = V.unit(V.cross([0, 0, 1], f)), u = V.cross(f, r), c = (v, i) => v[i];
    return new Float32Array([
      r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -V.dot(r, e), -V.dot(u, e), V.dot(f, e), 1
    ]);
  }

  async function open(bytes) {
    const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    const b = await new Response(s).arrayBuffer();
    const n = new DataView(b).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n)));
    return { head, b, at: 4 + n };
  }

  /* הראש של מה שנבנה, בלי אווירה מומצאת (מקור 4). משם מתחיל החתך, ועץ גבוה לא מאריך אותו */
  function tallest(b, at, n, unit) {
    const q = new DataView(b, at, n * 20);
    let z = 0;
    for (let i = 0; i < n * 20; i += 20) {
      const a = q.getUint32(i + 12, true);
      if ((a >> 5 & 7) !== 4 && (a >> 14 & 7) === 4) z = Math.max(z, q.getInt16(i + 4, true));
    }
    return z * unit;
  }

  return async function (canvas, bytes, on = {}) {
    const { head: H, b, at } = await open(bytes);
    const A = H.arrays;
    const part = (k, T) => new T(
      b.slice(
        at + A[k][0],
        at + A[k][0] + A[k].slice(1).reduce((x, y) => x * y, 1) * (k === 'quads' ? 20 : T.BYTES_PER_ELEMENT)
      )
    );
    const g = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: false });
    if (!g) throw new Error('webgl2');

    const prog = (v, f) => {
      const p = g.createProgram();
      for (const [t, s] of [[g.VERTEX_SHADER, v], [g.FRAGMENT_SHADER, f]]) {
        const q = g.createShader(t);
        g.shaderSource(q, s);
        g.compileShader(q);
        if (!g.getShaderParameter(q, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(q));
        g.attachShader(p, q);
      }
      g.linkProgram(p);
      if (!g.getProgramParameter(p, g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(p));
      const u = {};
      for (let i = 0; i < g.getProgramParameter(p, g.ACTIVE_UNIFORMS); i++) {
        const n = g.getActiveUniform(p, i).name;
        u[n.replace('[0]', '')] = g.getUniformLocation(p, n);
      }
      return { p, u };
    };

    const main = prog(VS, FS);
    const soil = prog(GV, GF);
    const W = H.size[0] * H.cell;
    const D = H.size[1] * H.cell;
    const sun = V.unit([-.62, .45, .62]);
    const n = A.quads[1];
    const box = g.createVertexArray();
    g.bindVertexArray(box);
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer());
    g.bufferData(g.ARRAY_BUFFER, part('quads', Uint8Array), g.STATIC_DRAW);
    g.vertexAttribPointer(0, 3, g.SHORT, false, 20, 0);
    g.vertexAttribPointer(1, 2, g.UNSIGNED_SHORT, false, 20, 6);
    g.vertexAttribIPointer(2, 1, g.UNSIGNED_INT, 20, 12);
    g.vertexAttribPointer(3, 3, g.BYTE, true, 20, 16);
    for (let i = 0; i < 4; i++) {
      g.enableVertexAttribArray(i);
      g.vertexAttribDivisor(i, 1);
    }
    const high = part('high', Int16Array);
    const hr = A.high[1];
    const hc = A.high[2];
    const rows = high.length ? hr : 2;
    const cols = high.length ? hc : 2;
    const z = (i, j) => high.length ? high[i * cols + j] * H.unit : 0;
    const pts = new Float32Array(rows * cols * 3);
    const tri = [];
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        pts.set([j / (cols - 1) * W, i / (rows - 1) * D, z(i, j)], (i * cols + j) * 3);
        if (i && j) {
          const q = i * cols + j;
          tri.push(q - cols - 1, q - cols, q - 1, q - cols, q, q - 1);
        }
      }
    const ground = g.createVertexArray();
    g.bindVertexArray(ground);
    g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer());
    g.bufferData(g.ARRAY_BUFFER, pts, g.STATIC_DRAW);
    g.enableVertexAttribArray(0);
    g.vertexAttribPointer(0, 3, g.FLOAT, false, 0, 0);
    g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer());
    g.bufferData(g.ELEMENT_ARRAY_BUFFER, new Uint32Array(tri), g.STATIC_DRAW);

    const tex = (unit, f) => {
      const t = g.createTexture();
      g.activeTexture(g.TEXTURE0 + unit);
      g.bindTexture(g.TEXTURE_2D, t);
      f();
      for (const [k, v] of [[g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE], [g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE]])
        g.texParameteri(g.TEXTURE_2D, k, v);
      return t;
    };

    g.pixelStorei(g.UNPACK_ALIGNMENT, 1);
    tex(0, () => {
      const q = part('near', Int16Array);
      g.texImage2D(
        g.TEXTURE_2D, 0, g.R16F, A.near[2], A.near[1], 0, g.RED, g.FLOAT, Float32Array.from(q, v => v * H.unit)
      );
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
    });
    tex(1, () => {
      g.texImage2D(
        g.TEXTURE_2D, 0, g.R8UI, A.land[2], A.land[1], 0, g.RED_INTEGER, g.UNSIGNED_BYTE, part('land', Uint8Array)
      );
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.NEAREST);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.NEAREST);
    });
    const SN = Math.min(g.getParameter(g.MAX_TEXTURE_SIZE), Math.max(W, D) > 90 ? 4096 : 2048);
    const dark = tex(2, () => {
      g.texStorage2D(g.TEXTURE_2D, 1, g.DEPTH_COMPONENT24, SN, SN);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_COMPARE_MODE, g.COMPARE_REF_TO_TEXTURE);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
      g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
    });
    const sf = g.createFramebuffer();
    g.bindFramebuffer(g.FRAMEBUFFER, sf);
    g.framebufferTexture2D(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.TEXTURE_2D, dark, 0);
    g.drawBuffers([g.NONE]);
    const pf = g.createFramebuffer(), rb = [g.createRenderbuffer(), g.createRenderbuffer()];
    g.bindFramebuffer(g.FRAMEBUFFER, pf);
    [[g.RGBA8, g.COLOR_ATTACHMENT0], [g.DEPTH_COMPONENT24, g.DEPTH_ATTACHMENT]].forEach(([f, a], i) => {
      g.bindRenderbuffer(g.RENDERBUFFER, rb[i]);
      g.renderbufferStorage(g.RENDERBUFFER, f, 1, 1);
      g.framebufferRenderbuffer(g.FRAMEBUFFER, a, g.RENDERBUFFER, rb[i]);
    });
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    const mid = [W / 2, D / 2, H.top / 4];
    const R = Math.hypot(W, D) / 2 + H.top;
    const view = look(mid, sun.map(v => -v));
    const SM = mul(new Float32Array([1 / R, 0, 0, 0, 0, 1 / R, 0, 0, 0, 0, -1 / R, 0, 0, 0, 0, 1]), view);
    const st = { mode: 0, hide: 0, cut: 1e3 };
    const cam0 = (() => {
      const [e, l] = H.camera || [[W / 2, D * 1.1, W * .6], mid], v = V.sub(e, l), d = Math.hypot(...v);
      return { at: l.slice(), d, az: Math.atan2(v[0], -v[1]), el: Math.asin(v[2] / d) };
    })();
    let cam = { ...cam0, at: cam0.at.slice() }, stale = true, ask = 0;
    const eye = () => [
      cam.at[0] + cam.d * Math.cos(cam.el) * Math.sin(cam.az),
      cam.at[1] - cam.d * Math.cos(cam.el) * Math.cos(cam.az),
      cam.at[2] + cam.d * Math.sin(cam.el)
    ];

    function matrix(asp, px) {
      const e = eye();
      const f = V.unit(V.sub(cam.at, e));
      const t = Math.tan(20 * Math.PI / 180) * Math.max(1, asp / 1.5);
      const a = Math.max(.3, cam.d * .03);
      const z = cam.d * 3 + R * 3;
      let P = new Float32Array([
        1 / t, 0, 0, 0, 0, asp / t, 0, 0, 0, 0, -(z + a) / (z - a), -1, 0, 0, -2 * z * a / (z - a), 0
      ]);
      if (px) {
        const [x, y, w, h] = px;
        const s = new Float32Array([w, 0, 0, 0, 0, h, 0, 0, 0, 0, 1, 0, -(2 * x - w + 1), (2 * y - h + 1), 0, 1]);
        P = mul(s, P);
      }
      return [mul(P, look(e, f)), e];
    }

    function run(q, M, e, pass) {
      g.useProgram(q.p);
      const u = q.u;
      const s = (k, f, ...v) => {
        if (u[k] != null) g[f](u[k], ...v);
      };
      s('COL', 'uniform3fv', H.colors.flat().map(v => v / 255));
      s('DOME', 'uniform3fv', (H.dome || H.colors[3]).map(v => v / 255));
      s('SRC', 'uniform3fv', H.sources.flat().map(v => v / 255));
      s('M', 'uniformMatrix4fv', false, M);
      s('SM', 'uniformMatrix4fv', false, SM);
      s('eye', 'uniform3fv', e);
      s('sun', 'uniform3fv', sun);
      s('cell', 'uniform1f', H.cell);
      s('unit', 'uniform1f', H.unit);
      s('cut', 'uniform1f', st.cut);
      s('rough', 'uniform1f', H.rough ?? 1);
      s('hide', 'uniform1i', st.hide);
      s('mode', 'uniform1i', st.mode);
      s('lead', 'uniform1i', H.lead ? 1 : 0);
      s('paved', 'uniform1i', H.paved ? 1 : 0);
      // באתר שהוזן בו דו"ח, הבור בא מהטקסט. כשמסתירים את מה שכתוב בדו"ח, הקרקע נסגרת מעליו
      s('wet', 'uniform1i', H.has.includes(5) ? 5 : 0);
      s('pass_', 'uniform1i', pass);
      s('sz', 'uniform2f', W, D);
      s('landCell', 'uniform1f', H.land_cell);
      s('near_', 'uniform1i', 0);
      s('land', 'uniform1i', 1);
      s('sh', 'uniform1i', 2);
    }

    function scene(M, e, pass) {
      run(main, M, e, pass);
      g.bindVertexArray(box);
      g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, 4, n);
      if (pass !== 1) {
        run(soil, M, e, pass);
        g.bindVertexArray(ground);
        g.enable(g.POLYGON_OFFSET_FILL);
        g.polygonOffset(1, 1);
        g.drawElements(g.TRIANGLES, tri.length, g.UNSIGNED_INT, 0);
        g.disable(g.POLYGON_OFFSET_FILL);
      }
    }

    function draw() {
      ask = 0;
      const r = Math.min(2, devicePixelRatio || 1);
      const w = Math.round(canvas.clientWidth * r);
      const h = Math.round(canvas.clientHeight * r);
      if (!w || !h) return;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      g.enable(g.DEPTH_TEST);
      if (stale) {
        stale = false;
        g.activeTexture(g.TEXTURE2);
        g.bindTexture(g.TEXTURE_2D, null);
        g.bindFramebuffer(g.FRAMEBUFFER, sf);
        g.viewport(0, 0, SN, SN);
        g.clear(g.DEPTH_BUFFER_BIT);
        g.enable(g.POLYGON_OFFSET_FILL);
        g.polygonOffset(1.5, 2);
        scene(SM, mid.map((v, i) => v + sun[i] * R), 1);
        g.disable(g.POLYGON_OFFSET_FILL);
        g.bindTexture(g.TEXTURE_2D, dark);
        g.bindFramebuffer(g.FRAMEBUFFER, null);
      }
      g.viewport(0, 0, w, h);
      g.clearColor(0, 0, 0, 0);
      g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
      const [M, e] = matrix(w / h);
      scene(M, e, 0);
      if (on.view)
        on.view(
          p => {
            const [x, y, q] = [0, 1, 3].map(i => M[i] * p[0] + M[4 + i] * p[1] + M[8 + i] * p[2] + M[12 + i]);
            return q > 0 ? [(x / q + 1) / 2 * canvas.clientWidth, (1 - y / q) / 2 * canvas.clientHeight, q] : null;
          },
          st
        );
    }

    const later = () => {
      if (!ask) ask = requestAnimationFrame(draw);
    };

    function pick(x, y) {
      const r = canvas.getBoundingClientRect();
      const w = canvas.width;
      const h = canvas.height;
      const q = [(x - r.left) / r.width * w | 0, (y - r.top) / r.height * h | 0, w, h];
      const [M, e] = matrix(w / h, q);
      const o = new Uint8Array(4);
      g.bindFramebuffer(g.FRAMEBUFFER, pf);
      g.viewport(0, 0, 1, 1);
      g.clearColor(0, 0, 0, 0);
      g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
      scene(M, e, 2);
      g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, o);
      g.bindFramebuffer(g.FRAMEBUFFER, null);
      later();
      return o[3] ? { mat: o[0], src: o[1], cut: !!(o[2] & 1), share: o[2] > 1 ? (o[2] >> 1) - 1 : null } : null;
    }

    const turn = (dx, dy) => {
      cam.az -= dx * .006;
      cam.el = Math.min(1.55, Math.max(.05, cam.el + dy * .005));
      later();
    };
    const zoom = k => {
      cam.d = Math.min(R * 4, Math.max(5, cam.d * k));
      later();
    };
    const pan = (dx, dy) => {
      const k = cam.d * .0011, c = Math.cos(cam.az), s = Math.sin(cam.az);
      cam.at[0] = Math.min(W, Math.max(0, cam.at[0] + (dx * c - dy * s) * k * 1));
      cam.at[1] = Math.min(D, Math.max(0, cam.at[1] + (dx * s + dy * c) * k * 1));
      later();
    };

    const P = new Map();
    let moved = 0, gap = 0;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', e => {
      canvas.setPointerCapture(e.pointerId);
      P.set(e.pointerId, [e.clientX, e.clientY]);
      moved = 0;
      gap = 0;
    });
    canvas.addEventListener('pointermove', e => {
      const o = P.get(e.pointerId);
      if (!o) return;
      const dx = e.clientX - o[0], dy = e.clientY - o[1];
      moved += Math.abs(dx) + Math.abs(dy);
      P.set(e.pointerId, [e.clientX, e.clientY]);
      if (P.size === 2) {
        const [a, c] = [...P.values()], d = Math.hypot(a[0] - c[0], a[1] - c[1]);
        if (gap) zoom(gap / d);
        gap = d;
        pan(dx / 2, dy / 2);
      } else if (e.buttons & 2 || e.shiftKey) pan(dx, dy);
      else turn(dx, dy);
    });
    for (const k of ['pointerup', 'pointercancel'])
      canvas.addEventListener(k, e => {
        P.delete(e.pointerId);
        gap = 0;
        if (k === 'pointerup' && moved < 5 && on.pick) on.pick(pick(e.clientX, e.clientY));
      });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener(
      'wheel',
      e => {
        e.preventDefault();
        zoom(Math.exp(e.deltaY * .001));
      },
      { passive: false }
    );
    canvas.addEventListener('keydown', e => {
      const k =
        {
          ArrowLeft: () => turn(-30, 0),
          ArrowRight: () => turn(30, 0),
          ArrowUp: () => turn(0, 30),
          ArrowDown: () => turn(0, -30),
          '+': () => zoom(.85),
          '=': () => zoom(.85),
          '-': () => zoom(1.18)
        }[e.key];
      if (k) {
        e.preventDefault();
        k();
      }
    });
    new ResizeObserver(later).observe(canvas);
    later();
    return {
      info: H,
      tall: tallest(b, at + A.quads[0], n, H.unit) || H.top,
      mode: v => {
        st.mode = v;
        later();
      },
      hide: (s, off) => {
        st.hide = off ? st.hide | 1 << s : st.hide & ~(1 << s);
        stale = true;
        later();
      },
      cut: v => {
        st.cut = v;
        stale = true;
        later();
      },
      reset: () => {
        cam = { ...cam0, at: cam0.at.slice() };
        later();
      },
      pick,
      close: () => {
        const x = g.getExtension('WEBGL_lose_context');
        if (x) x.loseContext();
      },
      camera: v => {
        if (v) {
          cam = { ...cam, ...v };
          later();
        }
        return cam;
      },
      quads: n
    };
  };
})();

const MODEL = (() => {
  const T = {
    he: {
      dir: 'rtl',
      look: 'מראה',
      by: 'לפי מקור',
      show: 'להציג:',
      src: ['', 'נחפר', 'הצעת המודל', 'כלל: גובה, גג, פתחים', 'אווירה מומצאת', 'כתוב בדו"ח', 'קו מתאר ממפה'],
      cut: 'חתך בגובה',
      none: 'בלי חתך',
      m: " מ'",
      reset: 'חזרה למבט הראשון',
      play: 'הצגה בשלבים',
      step: [
        'השחזור כולו. זו אחת מכמה אפשרויות.',
        'כחול: מה שנחפר. רק זה נמדד בשטח.',
        'כתום: הקירות שהמודל מציע.',
        'צבע חול: כללים מוסיפים גובה, גג ופתחים.',
        'אפור-ירוק: אווירה מומצאת, כמו עצים ואנשים.',
        'ירוק: מה שכתוב בדו"ח.',
        'סגול: קווי מתאר שנמדדו ממפה.'
      ],
      ruled: ['הארכת הקווים, בלי הרשתות', 'כתום: הקירות שנמצאו, מוארכים בקו ישר. בלי הרשתות.'],
      whole: ['קירות התוכנית', 'השחזור כולו. הקירות מהתוכנית, הגובה והגג משוערים.', 'כחול: הקירות שבתוכנית.'],
      tip: 'גרירה מסובבת, הגלגלת מקרבת, גרירה עם Shift מזיזה. לחיצה על חלק מספרת מה הוא ועל מה הוא נשען.',
      nums: 'משפטים מהדו"ח',
      tap: ' לחיצה על סימון ירוק מראה מה הדו"ח אומר על המקום הזה.',
      guess: g => 'לא כתוב בדו"ח, ולכן הונח: ' + g.join(', ') + '.',
      thing: { stairs: 'מדרגות', cistern: 'בור מים', oven: 'תנור', winepress: 'גת', pool: 'בריכה', square: 'כיכר' },
      of: n => ' (דו"ח ' + n + ')',
      again: n => 'ועוד ' + n + ' אזכורים',
      twice: n => 'המספר הזה כתוב על התוכנית ב-' + n + ' מקומות.',
      sect: 'חתך בקיר',
      share: p => 'ב-' + p + '% מהצעות המודל יש כאן קיר',
      trust: (p, n) => 'קיר כזה היה שם באמת ב-' + p + '% מהמקרים, בבדיקה על ' + n + ' מבנים אמיתיים',
      tone: 'כתום כהה: רוב הצעות המודל מסכימות שהיה כאן קיר. כתום בהיר: רק מעטות.',
      likely: n => 'כתום כהה: סביר שהיה כאן קיר. כתום בהיר: ניחוש. לפי בדיקה על ' + n + ' מבנים אמיתיים.',
      field: ([a, b, n]) =>
        ' בחפירות אמיתיות האחוז ' + (a > b ? 'גבוה' : 'נמוך') + ' מדי: ב-' + n + ' תוכניות כאלה הובטחו ' + a +
          '%, והקיר היה שם ב-' + b + '% מהמקומות.',
      aria: 'מודל תלת-ממדי של השחזור. חיצים מסובבים, פלוס ומינוס מקרבים ומרחיקים.',
      old: 'הדפדפן הזה לא יכול להציג מודל תלת-ממד (WebGL2).',
      mat: [
        '', 'קרקע', 'קיר', 'גג', 'חצר', 'עץ', 'דמות', 'צמח', 'גזע עץ', 'מים', 'משקוף', 'גפן', 'גג רעפים', 'גג עפר',
        'אבנים', 'תבואה', 'שדה חרוש', 'עשב', 'כבשה', 'שביל'
      ]
    },
    en: {
      dir: 'ltr',
      look: 'Appearance',
      by: 'By source',
      show: 'Show:',
      src: [
        '', 'found in the excavation', 'proposed by the model', 'rule: height, roof, openings', 'invented scenery',
        'written in the report', 'outline from a map'
      ],
      cut: 'Cut at height',
      none: 'no cut',
      m: ' m',
      reset: 'Reset view',
      play: 'Step by step',
      step: [
        'The whole reconstruction. It is one of several options.',
        'Blue: what was found. Only this was measured on the site.',
        'Orange: walls that the model proposes.',
        'Sand: rules add height, roof and openings.',
        'Grey-green: invented scenery, such as trees and people.',
        'Green: what the report says.',
        'Purple: outlines measured on a map.'
      ],
      ruled: [
        'the found walls, extended in straight lines',
        'Orange: the found walls, extended in straight lines. No network.'
      ],
      whole: [
        'walls of the plan',
        'The whole reconstruction. The walls come from the plan, the heights and the roof are estimated.',
        'Blue: the walls of the plan.'
      ],
      tip: 'Drag to turn, scroll to zoom, Shift and drag to move. Click any part to see what it is and what it rests ' +
        'on.',
      nums: 'Sentences of the report',
      tap: ' Click a green tag to read what the report says about that place.',
      guess: () => 'The report does not say everything, so the place or the size is assumed.',
      thing: {
        stairs: 'stairs',
        cistern: 'cistern',
        oven: 'oven',
        winepress: 'winepress',
        pool: 'pool',
        square: 'square'
      },
      of: n => ' (report ' + n + ')',
      again: n => 'and ' + n + ' more mentions',
      twice: n => 'The plan has this number in ' + n + ' places.',
      sect: 'section through a wall',
      share: p => p + '% of the model\'s proposals have a wall here',
      trust: (p, n) =>
        'a wall like this was really there in ' + p + '% of the cases, in a test on ' + n + ' real buildings',
      tone: 'Dark orange: most of the model\'s proposals agree that a wall stood here. Pale orange: only a few do.',
      likely: n =>
        'Dark orange: a wall probably stood here. Pale orange: a guess. From a test on ' + n + ' real buildings.',
      field: ([a, b, n]) =>
        ' On real excavations the percentage is too ' + (a > b ? 'high' : 'low') + ': on ' + n +
          ' such plans it said ' + a + '%, and there was a wall in ' + b + '% of the places.',
      aria: 'Three-dimensional model of the reconstruction. Arrow keys turn it, plus and minus zoom.',
      old: 'This browser cannot show the 3D model (WebGL2).',
      mat: [
        '', 'ground', 'wall', 'roof', 'courtyard', 'wood', 'figure', 'plant', 'trunk', 'water', 'lintel', 'vine',
        'tiled roof', 'earth roof', 'stones', 'grain', 'ploughed field', 'grass', 'sheep', 'path'
      ]
    }
  };
  const E = (t, x, c) => {
    const e = document.createElement(t);
    if (x != null) e.textContent = x;
    if (c) e.className = c;
    return e;
  };
  return async function (root, bytes, lang = 'he') {
    let run = 0, busy = false, t = T[lang], c = E('canvas'), bar = E('div', null, 'mbar'), say = E('p', t.tip, 'msay');
    root.dir = t.dir;
    c.tabIndex = 0;
    c.setAttribute('role', 'img');
    c.setAttribute('aria-label', t.aria);
    root.classList.add('model');
    root.replaceChildren(c, bar, say);
    let v;
    /* info.share: true כשהאחוז של כל קיר הוא כמה הצעות מסכימות עליו. {n} כשהוא כמה פעמים קיר כזה היה שם באמת, לפי n
       מבנים (sure.py). real: מה הובטח ומה היה בתוכניות של חפירות אמיתיות */
    const told = p => v.info.share.n ? t.trust(p, v.info.share.n) : t.share(p);
    const tone = () => v.info.share.n
      ? t.likely(v.info.share.n) + (v.info.share.real ? t.field(v.info.share.real) : '')
      : t.tone;
    let float = () => {}, one = () => {};
    try {
      v = await VIEWER(c, bytes, {
        view: (...q) => float(...q),
        pick: q => {
          one();
          say.textContent = !q
            ? t.tip
            : (
                q.cut
                  ? t.sect + ' · ' + t.src[q.src]
                  : t.mat[q.mat] + (t.src[q.src] && ![0, 1, 4, 9].includes(q.mat) ? ' · ' + t.src[q.src] : '')
              ) +
                (q.share == null ? '' : ' · ' + told(q.share));
        }
      });
    } catch (e) {
      root.replaceChildren(E('p', t.old));
      root.dataset.error = e.message;
      return null;
    }
    if (v.info.ruled)
      t = {
        ...t,
        src: t.src.map((x, i) => i === 2 ? t.ruled[0] : x),
        step: t.step.map((x, i) => i === 2 ? t.ruled[1] : x)
      };  // הקירות המוצעים באים מכלל, ולא מהמודל
    if (v.info.whole)
      t = {
        ...t,
        src: t.src.map((x, i) => i === 1 ? t.whole[0] : x),
        step: t.step.map((x, i) => i < 2 ? t.whole[i + 1] : x)
      };  // בתוכנית רואים את המבנה כולו: היא לא בהכרח מה שנחפר, ואין לה אפשרויות
    const two = [t.look, t.by].map((x, i) => {
      const b = E('button', x, 'alt');
      b.type = 'button';
      b.setAttribute('aria-pressed', i === 0);
      b.onclick = () => {
        v.mode(i);
        say.textContent = i && v.info.share ? tone() : t.tip;
        two.forEach((q, j) => q.setAttribute('aria-pressed', j === i));
      };
      return b;
    });
    const g = E('span', null, 'mgrp');
    g.append(...two);
    bar.append(g);
    const box = new Map(), s = E('span', t.show, 'mgrp');
    for (const i of v.info.has) {
      const l = E('label'), b = E('input'), k = E('i');
      b.type = 'checkbox';
      b.checked = true;
      box.set(i, b);
      b.onchange = () => v.hide(i, !b.checked);
      const q = v.info.sources[i];
      k.style.background = i === 2 && v.info.share
        ? 'linear-gradient(90deg,rgb(' + q.map(x => x + (255 - x) * .68) + '),rgb(' +
            [q[0] * .8, q[1] * .68, q[2] * .5] + '))'
        : 'rgb(' + q + ')';
      l.append(b, k, t.src[i]);
      s.append(l);
    }
    bar.append(s);
    const z = E('label', null, 'mgrp');
    const r = E('input');
    const n = E('span', t.none, 'mnum');
    const top = Math.ceil(v.tall * 5) / 5 + .2;
    r.type = 'range';
    r.min = .2;
    r.max = top;
    r.step = .1;
    r.value = top;
    r.oninput = () => {
      const on = +r.value < top - .05;
      v.cut(on ? +r.value : 1e3);
      n.textContent = on ? (+r.value).toFixed(1) + t.m : t.none;
    };
    z.append(t.cut, r, n);
    bar.append(z);
    const b = E('button', t.reset, 'alt');
    b.type = 'button';
    b.onclick = () => v.reset();
    bar.append(b);
    /* מה שיש עליו משפט בדו"ח: מספר שכתוב גם על התוכנית (name), או מתקן (kind, ו-guess: מה שהונח עליו). כל סימון מרחף
       מעל מה שמוצג במקום שלו (top: הקרקע, והראש של כל מקור), והקרוב מסתיר את מי שמאחוריו */
    const N = (v.info.places || []).flatMap((p, j) => p.at.map((at, i) => {
      const id = p.name || j, tag = p.name || t.thing[p.kind] || p.kind, e = E('button', tag);
      e.type = 'button';
      e.hidden = true;
      e.setAttribute('aria-pressed', false);
      e.onclick = () => {
        stop();
        one(id);
      };
      return { ...p, id, tag, at, top: p.top[i], n: p.name ? p.at.length : 1, e };
    }));
    if (N.length) {
      t = { ...t, tip: t.tip + t.tap };
      say.textContent = t.tip;
      const O = E('div', null, 'mpins');
      const card = E('div', null, 'pcard');
      const l = E('label', null, 'mgrp');
      const k = E('input');
      const many = N.some(p => p.says.some(q => q.src > 1));
      k.type = 'checkbox';
      k.checked = true;
      k.onchange = () => v.camera({});
      l.append(k, t.nums);
      s.after(l);
      O.append(...N.map(p => p.e));
      card.hidden = true;
      card.setAttribute('aria-live', 'polite');
      c.after(O, card);
      one = id => {
        card.hidden = true;
        card.classList.remove('far');
        card.style.top = '';
        for (const p of N) {
          const on = p.id === id;
          p.e.setAttribute('aria-pressed', on);
          if (on) {
            card.hidden = false;
            card.scrollTop = 0;
            card.replaceChildren(
              E('b', p.tag),
              ...p.says.map(q => {
                const x = E('p', q.text + (many ? t.of(q.src) : ''));
                x.dir = 'auto';
                return x;
              }),
              ...(p.more ? [E('p', t.again(p.more), 'mut')] : []),
              ...(p.guess && p.guess.length ? [E('p', t.guess(p.guess), 'mut')] : []),
              ...(p.n > 1 ? [E('p', t.twice(p.n), 'mut')] : [])
            );
          }
        }
        v.camera({});
      };
      float = (at, st) => {
        const W = c.clientWidth, H = c.clientHeight, seen = [], on = k.checked && (!busy || busy === 5);
        for (const p of N) {
          const z = Math.max(p.top[0], ...p.top.map((q, i) => i && !(st.hide >> i & 1) ? q : p.top[0]));
          p.q = on ? at([...p.at, Math.min(z, Math.max(st.cut, p.top[0])) + .3]) : null;
        }
        for (const p of [...N].sort((a, b) =>
          (b.e.ariaPressed === 'true') - (a.e.ariaPressed === 'true') || (a.q ? a.q[2] : 1e9) - (b.q ? b.q[2] : 1e9))) {
          const w = p.tag.length * 8 + 16;
          const q = p.q;
          const r = q && [q[0] - w / 2, q[1] - 32, w, 24];
          const ok =
            r &&
              q[0] > w / 2 &&
              q[0] < W - w / 2 &&
              q[1] > 34 &&
              q[1] < H &&
              !seen.some(o => o[0] < r[0] + r[2] && r[0] < o[0] + o[2] && o[1] < r[1] + r[3] && r[1] < o[1] + o[3]);
          p.e.hidden = !ok;
          if (ok) {
            seen.push(r);
            p.e.style.left = q[0] + 'px';
            p.e.style.top = q[1] + 'px';
          }
        }
        /* הכרטיס לא מסתיר את המספר שהוא מסביר: עובר לצד השני, ובמסך צר לתחתית */
        const m = !card.hidden && N.find(p => p.e.ariaPressed === 'true' && !p.e.hidden);
        if (m) {
          const w = m.tag.length * 8 + 16;
          const [x, y] = m.q;
          const [l, u, cw, ch] = [card.offsetLeft, card.offsetTop, card.offsetWidth, card.offsetHeight];
          if (l < x + w / 2 + 6 && x - w / 2 - 6 < l + cw && u < y + 6 && y - 38 < u + ch) {
            if (cw * 2 + w + 36 < W) card.classList.toggle('far');
            else if (ch * 2 + 60 < H) card.style.top = (u > 12 ? 12 : H - ch - 12) + 'px';
          }
        }
      };
      v.place = name => {
        if (N.some(p => p.id === name)) {
          stop();
          one(name);
        }
      };
    }

    /* הצגה בשלבים: שכבה אחרי שכבה לפי מקור, ובסוף המראה. נגיעה במודל עוצרת ומחזירה את הכול */
    const set = (i, on) => {
      const q = box.get(i);
      if (q.checked !== on) {
        q.checked = on;
        v.hide(i, !on);
      }
    };
    const stop = () => {
      if (!busy) return;
      busy = false;
      run++;
      say.classList.remove('now');
      for (const i of box.keys()) set(i, true);
      say.textContent = t.tip;
    };
    const end = v.close;

    v.close = () => {
      stop();
      end();
    };
    c.addEventListener('pointerdown', stop);
    const p = E('button', t.play, 'alt');
    p.type = 'button';
    bar.prepend(p);
    p.onclick = async () => {
      stop();
      const me = ++run;
      const S = [1, 6, 5, 2, 3, 4].filter(i => box.has(i));
      const D = 2600;
      const t0 = performance.now();
      const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
      busy = S[0];
      say.classList.add('now');
      r.value = top;
      r.oninput();
      v.reset();
      const az = v.camera().az;
      two[1].click();
      for (const i of box.keys()) set(i, false);

      const spin = () => {
        if (me !== run) return;
        const u = Math.min(1, (performance.now() - t0) / (S.length * D));
        v.camera({ az: az - 1.1 * (1 - u) ** 2 });
        if (u < 1) requestAnimationFrame(spin);
      };

      if (!still) spin();
      for (const i of S) {
        busy = i;
        set(i, true);
        say.textContent = t.step[i] + (i === 2 && v.info.share ? ' ' + tone() : '');
        await new Promise(q => setTimeout(q, D));
        if (me !== run) return;
      }
      busy = false;
      say.classList.remove('now');
      two[0].click();
      say.textContent = t.step[0];
    };
    return v;
  };
})();
