"""A rotatable 3D view of the finished model, as one HTML file that opens offline in any browser.

unfold.py writes <name>_viewer.html next to the PDF. It shows the model in its printed colours, or
tinted and numbered by piece (the build step, as in <name>_instructions.txt). Drag to turn, scroll
or pinch to zoom. Everything, the textures included, is inside the file: no network, no libraries.
"""

import base64
import io
import json

import numpy as np
from PIL import Image

import instructions

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#f3f1ec;font:14px system-ui,sans-serif;color:#222;overflow:hidden}
#gl,#labels{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
#labels{pointer-events:none}
#bar{position:absolute;left:12px;top:12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#bar b{margin-right:6px}
button{font:inherit;padding:6px 12px;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#222;color:#fff;border-color:#222}
#hint{position:absolute;left:12px;bottom:10px;color:#666}
</style></head><body>
<canvas id="gl"></canvas><canvas id="labels"></canvas>
<div id="bar"><b>__TITLE__</b>
<button id="mColour" class="on">Colour</button><button id="mPieces">Pieces</button>
<button id="spin" class="on">Turning</button><button id="reset">Reset view</button></div>
<div id="hint">Drag to turn, scroll to zoom. Piece numbers are the build steps.</div>
<script>
const D = __DATA__;
const cv = document.getElementById('gl'), lab = document.getElementById('labels');
const gl = cv.getContext('webgl', {antialias: true});
const vs = `attribute vec3 p; attribute vec3 n; attribute vec2 t; attribute vec3 c;
uniform mat4 m; uniform mat3 r; varying vec2 vt; varying vec3 vc; varying float sh;
void main(){ gl_Position = m * vec4(p, 1.0); vt = t; vc = c;
  sh = 0.72 + 0.28 * abs(normalize(r * n).z); }`;
const fs = `precision mediump float; varying vec2 vt; varying vec3 vc; varying float sh;
uniform sampler2D tex; uniform float useTex;
void main(){ vec3 col = mix(vc, texture2D(tex, vt).rgb, useTex); gl_FragColor = vec4(col * sh, 1.0); }`;
function shader(type, src){ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
function buffer(name, data, size){
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); return b;
}
buffer('p', D.pos, 3); buffer('n', D.nrm, 3); buffer('t', D.uv, 2);
const cLoc = gl.getAttribLocation(prog, 'c');
const cFlat = gl.createBuffer(), cPiece = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, cFlat); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D.flat), gl.STATIC_DRAW);
gl.bindBuffer(gl.ARRAY_BUFFER, cPiece); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D.tint), gl.STATIC_DRAW);
gl.enableVertexAttribArray(cLoc);
const texs = D.textures.map(src => {
  if (!src) return null;
  const t = gl.createTexture(), im = new Image();
  im.onload = () => { gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);   // no mipmaps: they blur the
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);   // texture's empty parts into the pieces
    draw(); };
  im.src = src; return t;
});
let yaw = 0.6, pitch = 0.15, zoom = 1, pieces = false, spin = true, drag = null;
function mat(){
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  // rotate about y (yaw) then x (pitch)
  return [cy, 0, -sy,  sy * sp, cp, cy * sp,  sy * cp, -sp, cy * cp];   // rows
}
function draw(){
  const w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (cv.width !== w * dpr || cv.height !== h * dpr){ cv.width = lab.width = w * dpr; cv.height = lab.height = h * dpr; }
  gl.viewport(0, 0, cv.width, cv.height);
  gl.clearColor(0.953, 0.945, 0.925, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  const R = mat(), s = 1.7 * zoom / D.size, ax = Math.min(1, h / w), ay = Math.min(1, w / h);
  // column-major 4x4: scale * rotation, depth squeezed into the clip range
  const m = [R[0]*s*ax, R[3]*s*ay, -R[6]*s*0.4/zoom, 0,  R[1]*s*ax, R[4]*s*ay, -R[7]*s*0.4/zoom, 0,
             R[2]*s*ax, R[5]*s*ay, -R[8]*s*0.4/zoom, 0,  0, 0, 0, 1];
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'm'), false, m);
  gl.uniformMatrix3fv(gl.getUniformLocation(prog, 'r'), false, [R[0],R[3],R[6], R[1],R[4],R[7], R[2],R[5],R[8]]);
  gl.bindBuffer(gl.ARRAY_BUFFER, pieces ? cPiece : cFlat); gl.vertexAttribPointer(cLoc, 3, gl.FLOAT, false, 0, 0);
  for (const g of D.groups){
    const t = pieces ? null : texs[g.material];
    gl.uniform1f(gl.getUniformLocation(prog, 'useTex'), t ? 1 : 0);
    if (t) gl.bindTexture(gl.TEXTURE_2D, t);
    gl.drawArrays(gl.TRIANGLES, g.first, g.count);
  }
  const c = lab.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
  if (!pieces) return;
  c.font = '12px system-ui,sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
  for (const L of D.labels){
    const nz = R[6]*L.n[0] + R[7]*L.n[1] + R[8]*L.n[2];
    if (nz < 0.25) continue;                       // facing away
    const x = (R[0]*L.p[0] + R[1]*L.p[1] + R[2]*L.p[2]) * s * ax, y = (R[3]*L.p[0] + R[4]*L.p[1] + R[5]*L.p[2]) * s * ay;
    const px = (x + 1) / 2 * w, py = (1 - y) / 2 * h;
    c.beginPath(); c.arc(px, py, 10, 0, 6.2832); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = '#000'; c.stroke();
    c.fillStyle = '#000'; c.fillText(L.step, px, py);
  }
}
let last = 0;
function tick(now){   // one turn in about 40 seconds, whatever the screen's refresh rate
  if (spin && !drag){ yaw += Math.min(now - last, 100) * 0.00016; draw(); }
  last = now; requestAnimationFrame(tick); }
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => { if (!drag) return;
  // across the whole view = one full turn; top to bottom = a quarter turn of tilt
  yaw += (e.clientX - drag[0]) / cv.clientWidth * 6.2832;
  pitch = Math.max(-1.2, Math.min(1.2, pitch - (e.clientY - drag[1]) / cv.clientHeight * 1.5708));
  drag = [e.clientX, e.clientY]; draw(); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(6, zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, {passive: false});
function mode(p){ pieces = p; document.getElementById('mColour').className = p ? '' : 'on';
  document.getElementById('mPieces').className = p ? 'on' : ''; draw(); }
document.getElementById('mColour').onclick = () => mode(false);
document.getElementById('mPieces').onclick = () => mode(true);
document.getElementById('spin').onclick = e => { spin = !spin; e.target.className = spin ? 'on' : ''; };
document.getElementById('reset').onclick = () => { yaw = 0.6; pitch = 0.15; zoom = 1; draw(); };
window.addEventListener('resize', draw); draw(); requestAnimationFrame(tick);
</script></body></html>
"""


def _data_url(tex, size: int = 2048) -> str:
    """A texture as an embedded JPEG, resized to a power of two so it may repeat."""
    im = tex if isinstance(tex, Image.Image) else Image.fromarray(np.asarray(tex))
    buf = io.BytesIO()
    im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def viewer_html(mesh, net: dict, rows: list[dict], title: str) -> str:
    faces = np.array(net["faces"], int)
    piece = np.array(net["piece"], int)
    v3 = np.array(net["verts3d_mm"], float)
    centre = (v3.min(0) + v3.max(0)) / 2
    tri = v3[faces] - centre
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(area, 1e-12)[:, None]
    step_of = {r["piece"]: r["step"] for r in rows}
    order = np.argsort(mesh.mats, kind="stable")  # one draw call per material
    groups, first = [], 0
    for mat in np.unique(mesh.mats):
        count = int((mesh.mats == mat).sum())
        groups.append({"material": int(mat), "first": first * 3, "count": count * 3})
        first += count
    n_mats = int(mesh.mats.max()) + 1
    textures = [
        _data_url(mesh.textures[i]) if i < len(mesh.textures) and mesh.textures[i] is not None else None
        for i in range(n_mats)
    ]
    flat = np.array([mesh.colors[m] if m < len(mesh.colors) else (235, 235, 235) for m in mesh.mats]) / 255
    tint = np.array([instructions.piece_color(step_of[int(p)]) for p in piece]) / 255
    labels = []
    for p, step in step_of.items():
        idx = np.nonzero(piece == p)[0]
        w = area[idx] / max(area[idx].sum(), 1e-12)
        mean = (tri[idx].mean(1) * w[:, None]).sum(0)
        best = idx[np.argmin(np.linalg.norm(tri[idx].mean(1) - mean, axis=1))]  # a point on the piece
        labels.append({"step": step, "p": np.round(tri[best].mean(0), 2).tolist(),
                       "n": np.round(nrm[best], 3).tolist()})  # fmt: skip
    data = {
        "size": float(np.ptp(v3, axis=0).max()),
        "pos": np.round(tri[order], 2).ravel().tolist(),
        "nrm": np.round(np.repeat(nrm[order], 3, 0), 3).ravel().tolist(),
        "uv": np.round(np.asarray(mesh.uvs, float)[order], 4).ravel().tolist(),
        "flat": np.round(np.repeat(flat[order], 3, 0), 3).ravel().tolist(),
        "tint": np.round(np.repeat(tint[order], 3, 0), 3).ravel().tolist(),
        "groups": groups,
        "textures": textures,
        "labels": labels,
    }
    return PAGE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
