"""A rotatable 3D view of the finished model, as one HTML file that opens offline in any browser.

unfold.py writes <name>_viewer.html next to the PDF. It shows the model in its printed colours, or
tinted and numbered by piece (the build step, as in <name>_instructions.txt), or, for a model that
knows its body parts (one read from a game), tinted by part with a list of their names. A part's
name shows where the pointer is on the model; Names writes them all. Drag to turn, scroll to zoom.
Everything, the textures included, is inside the file: no network, no libraries.

Shown inside another page (serve.py's species page), it also listens to that page: a message
{source: "papercraft-page", highlight: [names], pending: [[name, typed name], ...], view: "parts"}
fades all but the first named part that exists here and labels parts with the names typed for them
that are not built yet; it answers {source: "papercraft-viewer", ready, parts} once and {over: name}
as the pointer moves. Only its parent is listened to, and what arrives is only ever drawn as text.
Opened from disk it never hears anything and works as before. model_viewer.html#parts,names opens
on the parts with their names written (either word alone does that much).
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
#bar{position:absolute;left:12px;top:12px;right:12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;pointer-events:none}
#bar>*{pointer-events:auto}
#bar b{margin-right:6px}
#bar i{width:1px;height:20px;background:#bbb}
button{font:inherit;padding:6px 12px;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#222;color:#fff;border-color:#222}
button:focus-visible,#legend li:focus-visible{outline:2px solid #1a6fd0;outline-offset:1px}
[hidden]{display:none!important}
#hint{position:absolute;left:12px;bottom:10px;color:#666;right:12px}
#legend{position:absolute;right:12px;top:52px;margin:0;padding:6px;list-style:none;max-height:calc(100% - 100px);overflow:auto;
  background:rgba(255,255,255,.92);border:1px solid #bbb;border-radius:6px;font-size:13px;max-width:45%}
#legend li{display:flex;gap:7px;align-items:center;padding:3px 8px 3px 5px;border-radius:4px;cursor:pointer;white-space:nowrap}
#legend li:hover,#legend li.hot{background:#e9e6de}
#legend li.pin{background:#222;color:#fff}
#legend li span{width:13px;height:13px;border-radius:3px;border:1px solid rgba(0,0,0,.45);flex:none}
#legend li small{color:#a15c00;font-size:11.5px}
#legend li.pin small{color:#ffcf8a}
@media (max-width:560px){   /* a small frame in another page: the model first */
  #bar{left:6px;top:6px;right:6px;gap:4px} #bar b,#bar i,#hint,#legend,#reset{display:none}
  button{padding:3px 8px;font-size:12.5px}
}
</style></head><body>
<canvas id="gl"></canvas><canvas id="labels"></canvas>
<div id="bar"><b>__TITLE__</b>
<button id="mColour" class="on" aria-pressed="true">Colour</button><button id="mPieces" aria-pressed="false">Pieces</button><button
 id="mParts" aria-pressed="false" hidden title="Tint each part of the model and list their names">Parts</button>
<i id="sep" hidden></i><button id="names" aria-pressed="false" hidden title="Write each part's name on the model">Names</button>
<i></i><button id="spin" class="on" aria-pressed="true">Turning</button><button id="reset">Reset view</button></div>
<ul id="legend" hidden aria-label="The model's parts"></ul>
<div id="hint">Drag to turn, scroll to zoom. Piece numbers are the build steps.</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const cv = $('gl'), lab = $('labels');
const gl = cv.getContext('webgl', {antialias: true});
const vs = `attribute vec3 p; attribute vec3 n; attribute vec2 t; attribute vec3 c; attribute float q;
uniform mat4 m; uniform mat3 r; varying vec2 vt; varying vec3 vc; varying float sh; varying float vq;
void main(){ gl_Position = m * vec4(p, 1.0); vt = t; vc = c; vq = q;
  sh = 0.72 + 0.28 * abs(normalize(r * n).z); }`;
const fs = `precision mediump float; varying vec2 vt; varying vec3 vc; varying float sh; varying float vq;
uniform sampler2D tex; uniform float useTex; uniform float hi;
void main(){ vec3 col = mix(vc, texture2D(tex, vt).rgb, useTex) * sh;
  if (hi > -0.5 && abs(vq - hi) > 0.5) col = mix(col, vec3(0.953, 0.945, 0.925), 0.8);   // not the part pointed at
  gl_FragColor = vec4(col, 1.0); }`;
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
// ---- the model's parts (a model read from a game knows them): D.parts, and D.part for each triangle
const P = D.parts || [], nTri = D.pos.length / 9;
const triPart = D.part && D.part.length === nTri ? D.part : new Array(nTri).fill(-1);
const PALETTE = ['#4e79a7', '#f28e2b', '#e15759', '#59a14f', '#b07aa1', '#edc948', '#76b7b2', '#ff9da7', '#9c755f',
                 '#d37295', '#86bcb6', '#8cd17d', '#f1ce63', '#499894', '#fabfd2', '#b6992d'];
let nextColour = 0;
for (const part of P) part.colour = /^body$/i.test(part.name) ? '#cdcbc3' : PALETTE[nextColour++ % PALETTE.length];
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
const partTint = new Float32Array(nTri * 9), partOf = new Float32Array(nTri * 3);
for (let f = 0; f < nTri; f++){
  const c = triPart[f] >= 0 && P[triPart[f]] ? rgb(P[triPart[f]].colour) : [0.86, 0.86, 0.84];
  for (let k = 0; k < 3; k++){ partTint.set(c, f * 9 + k * 3); partOf[f * 3 + k] = triPart[f]; }
}
buffer('p', D.pos, 3); buffer('n', D.nrm, 3); buffer('t', D.uv, 2); buffer('q', partOf, 1);
const cLoc = gl.getAttribLocation(prog, 'c');
const cFlat = gl.createBuffer(), cPiece = gl.createBuffer(), cPart = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, cFlat); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D.flat), gl.STATIC_DRAW);
gl.bindBuffer(gl.ARRAY_BUFFER, cPiece); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D.tint), gl.STATIC_DRAW);
gl.bindBuffer(gl.ARRAY_BUFFER, cPart); gl.bufferData(gl.ARRAY_BUFFER, partTint, gl.STATIC_DRAW);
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
// what is shown: view is colour, pieces or parts; names writes every part's name on the model
let yaw = 0.6, pitch = 0.15, zoom = 1, view = 'colour', names = false, spin = true, drag = null;
// a part pointed at: in the list beside the model (hot), by the pointer on the model (over), held
// by a click in the list (pin), or by the page this viewer is shown in (asked). pending: names
// typed in that page for a part and not built yet, by the part's place in P.
let hot = -1, over = -1, pin = -1, asked = -1, pending = new Map();
function mat(){
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  // rotate about y (yaw) then x (pitch)
  return [cy, 0, -sy,  sy * sp, cp, cy * sp,  sy * cp, -sp, cy * cp];   // rows
}
function frame(){
  const w = cv.clientWidth, h = cv.clientHeight;
  return {w, h, R: mat(), s: 1.7 * zoom / D.size, ax: Math.min(1, h / w), ay: Math.min(1, w / h)};
}
function pill(c, text, x, y, o){   // a name on the model: o = {fill, ink, line, dash, bold}
  c.font = (o.bold ? '600 ' : '') + '12.5px system-ui,sans-serif';
  const tw = c.measureText(text).width, bw = tw + 14, bh = 20;
  c.beginPath();
  if (c.roundRect) c.roundRect(x - bw / 2, y - bh / 2, bw, bh, 5); else c.rect(x - bw / 2, y - bh / 2, bw, bh);
  c.fillStyle = o.fill; c.fill(); c.setLineDash(o.dash || []); c.lineWidth = o.dash ? 1.5 : 1; c.strokeStyle = o.line; c.stroke();
  c.setLineDash([]); c.lineWidth = 1; c.fillStyle = o.ink; c.fillText(text, x, y + 0.5);
}
function draw(){
  const {w, h, R, s, ax, ay} = frame(), dpr = window.devicePixelRatio || 1;
  if (cv.width !== w * dpr || cv.height !== h * dpr){ cv.width = lab.width = w * dpr; cv.height = lab.height = h * dpr; }
  gl.viewport(0, 0, cv.width, cv.height);
  gl.clearColor(0.953, 0.945, 0.925, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  // column-major 4x4: scale * rotation, depth squeezed into the clip range
  const m = [R[0]*s*ax, R[3]*s*ay, -R[6]*s*0.4/zoom, 0,  R[1]*s*ax, R[4]*s*ay, -R[7]*s*0.4/zoom, 0,
             R[2]*s*ax, R[5]*s*ay, -R[8]*s*0.4/zoom, 0,  0, 0, 0, 1];
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'm'), false, m);
  gl.uniformMatrix3fv(gl.getUniformLocation(prog, 'r'), false, [R[0],R[3],R[6], R[1],R[4],R[7], R[2],R[5],R[8]]);
  const lit = asked >= 0 ? asked : hot >= 0 ? hot : pin;   // the others are faded
  gl.uniform1f(gl.getUniformLocation(prog, 'hi'), lit);
  gl.bindBuffer(gl.ARRAY_BUFFER, view === 'pieces' ? cPiece : view === 'parts' ? cPart : cFlat);
  gl.vertexAttribPointer(cLoc, 3, gl.FLOAT, false, 0, 0);
  for (const g of D.groups){
    const t = view === 'colour' ? texs[g.material] : null;
    gl.uniform1f(gl.getUniformLocation(prog, 'useTex'), t ? 1 : 0);
    if (t) gl.bindTexture(gl.TEXTURE_2D, t);
    gl.drawArrays(gl.TRIANGLES, g.first, g.count);
  }
  const c = lab.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
  c.textAlign = 'center'; c.textBaseline = 'middle';
  if (view === 'pieces'){
    c.font = '12px system-ui,sans-serif';
    for (const L of D.labels){
      const nz = R[6]*L.n[0] + R[7]*L.n[1] + R[8]*L.n[2];
      if (nz < 0.25) continue;                       // facing away
      const x = (R[0]*L.p[0] + R[1]*L.p[1] + R[2]*L.p[2]) * s * ax, y = (R[3]*L.p[0] + R[4]*L.p[1] + R[5]*L.p[2]) * s * ay;
      const px = (x + 1) / 2 * w, py = (1 - y) / 2 * h;
      c.beginPath(); c.arc(px, py, 10, 0, 6.2832); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = '#000'; c.stroke();
      c.fillStyle = '#000'; c.fillText(L.step, px, py);
    }
  }
  // part names: all of them (Names), or only the part pointed at and the ones with a name not built yet
  const shown = [];
  P.forEach((part, i) => {
    const strong = i === lit || i === over;
    if (!names && !strong && !pending.has(i)) return;
    const q = part.p, x = (R[0]*q[0] + R[1]*q[1] + R[2]*q[2]) * s * ax, y = (R[3]*q[0] + R[4]*q[1] + R[5]*q[2]) * s * ay;
    shown.push({i, strong, x: (x + 1) / 2 * w, y: (1 - y) / 2 * h, z: R[6]*q[0] + R[7]*q[1] + R[8]*q[2]});
  });
  shown.sort((a, b) => a.y - b.y);
  let floor = -1e9;
  for (const L of shown){ L.ly = Math.max(L.y, floor); floor = L.ly + 23; }   // names do not sit on each other
  shown.sort((a, b) => (a.strong - b.strong) || (a.z - b.z));                // the nearest and the pointed-at on top
  for (const L of shown){
    const part = P[L.i], waits = pending.get(L.i);
    c.beginPath(); c.arc(L.x, L.y, 3, 0, 6.2832); c.fillStyle = '#111'; c.fill();
    if (L.ly !== L.y){ c.beginPath(); c.moveTo(L.x, L.y); c.lineTo(L.x, L.ly); c.strokeStyle = '#111'; c.stroke(); }
    const text = waits ? waits + ' (pending)' : part.name;
    const x = Math.max(8, Math.min(w - 8, L.x));
    pill(c, text, x, L.ly - 16, waits ? {fill: '#fff4dc', ink: '#5c3a00', line: '#b36b00', dash: [4, 3], bold: L.strong}
      : L.strong ? {fill: '#222', ink: '#fff', line: '#222', bold: true} : {fill: 'rgba(255,255,255,.93)', ink: '#111', line: '#555'});
  }
}
function partAt(px, py){   // the part of the triangle nearest the eye under a point of the view, or -1
  const {w, h, R, s, ax, ay} = frame(), pos = D.pos;
  const X = (px / w * 2 - 1) / (s * ax), Y = (1 - py / h * 2) / (s * ay);
  let best = -1, depth = -1e30;
  for (let f = 0, i = 0; f < nTri; f++, i += 9){
    const x0 = R[0]*pos[i] + R[1]*pos[i+1] + R[2]*pos[i+2] - X, y0 = R[3]*pos[i] + R[4]*pos[i+1] + R[5]*pos[i+2] - Y;
    const x1 = R[0]*pos[i+3] + R[1]*pos[i+4] + R[2]*pos[i+5] - X, y1 = R[3]*pos[i+3] + R[4]*pos[i+4] + R[5]*pos[i+5] - Y;
    const x2 = R[0]*pos[i+6] + R[1]*pos[i+7] + R[2]*pos[i+8] - X, y2 = R[3]*pos[i+6] + R[4]*pos[i+7] + R[5]*pos[i+8] - Y;
    const a = x0 * y1 - x1 * y0, b = x1 * y2 - x2 * y1, c2 = x2 * y0 - x0 * y2, sum = a + b + c2;
    if (!((a >= 0 && b >= 0 && c2 >= 0) || (a <= 0 && b <= 0 && c2 <= 0)) || Math.abs(sum) < 1e-12) continue;
    const z = (b * (R[6]*pos[i] + R[7]*pos[i+1] + R[8]*pos[i+2]) + c2 * (R[6]*pos[i+3] + R[7]*pos[i+4] + R[8]*pos[i+5])
             + a * (R[6]*pos[i+6] + R[7]*pos[i+7] + R[8]*pos[i+8])) / sum;
    if (z > depth){ depth = z; best = triPart[f]; }
  }
  return best;
}
// ---- the list of parts, and what the page around this viewer says and is told
const legend = $('legend');
function fillLegend(){
  legend.replaceChildren(...P.map((part, i) => {
    const li = document.createElement('li'), sw = document.createElement('span');
    sw.style.background = part.colour; li.append(sw, part.name);
    if (pending.has(i)){ const s = document.createElement('small'); s.textContent = '\u2192 ' + pending.get(i) + ' (pending)'; li.append(s); }
    li.tabIndex = 0; li.className = (i === pin ? 'pin' : '') + (i === over || i === asked ? ' hot' : '');
    li.setAttribute('aria-pressed', String(i === pin));
    li.onmouseenter = li.onfocus = () => { hot = i; draw(); };
    li.onmouseleave = li.onblur = () => { hot = -1; draw(); };
    li.onclick = () => { pin = pin === i ? -1 : i; fillLegend(); draw(); };
    li.onkeydown = e => { if (e.key === 'Enter' || e.key === ' '){ e.preventDefault(); li.onclick(); } };
    return li;
  }));
}
const inPage = window.parent !== window;
function tell(message){   // to the page this viewer sits in, if any: only part names go out
  if (inPage) window.parent.postMessage({source: 'papercraft-viewer', ...message}, location.origin === 'null' ? '*' : location.origin);
}
function setOver(i){
  if (i === over) return;
  over = i; cv.style.cursor = i >= 0 ? 'default' : '';
  for (const [k, li] of [...legend.children].entries()) li.classList.toggle('hot', k === over || k === asked);
  tell({over: i >= 0 ? P[i].name : null}); draw();
}
const find = name => P.findIndex(part => part.name.toLowerCase() === String(name).trim().toLowerCase());
window.addEventListener('message', e => {
  const d = e.data;
  if (e.source !== window.parent || !inPage || !d || d.source !== 'papercraft-page') return;
  if ('highlight' in d){   // the first of these names that is a part here
    asked = -1;
    for (const name of Array.isArray(d.highlight) ? d.highlight.slice(0, 8) : []){
      if (typeof name === 'string' && find(name) >= 0){ asked = find(name); break; }
    }
  }
  if (Array.isArray(d.pending)){   // [[a part's name on this model, the name typed for it], ...]
    pending = new Map();
    for (const row of d.pending.slice(0, 200)){
      if (!Array.isArray(row) || typeof row[0] !== 'string' || typeof row[1] !== 'string') continue;
      const i = find(row[0]);
      if (i >= 0 && row[1].trim()) pending.set(i, row[1].trim().slice(0, 40));
    }
  }
  if (d.view === 'parts' && P.length) mode('parts');
  fillLegend(); draw();
});
let last = 0;
function tick(now){   // one turn in about 40 seconds, whatever the screen's refresh rate
  if (spin && !drag){ yaw += Math.min(now - last, 100) * 0.00016; draw(); }
  last = now; requestAnimationFrame(tick); }
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  if (!drag){ if (P.length){ const r = cv.getBoundingClientRect(); setOver(partAt(e.clientX - r.left, e.clientY - r.top)); } return; }
  // across the whole view = one full turn; top to bottom = a quarter turn of tilt
  yaw += (e.clientX - drag[0]) / cv.clientWidth * 6.2832;
  pitch = Math.max(-1.2, Math.min(1.2, pitch - (e.clientY - drag[1]) / cv.clientHeight * 1.5708));
  drag = [e.clientX, e.clientY]; draw(); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('pointerleave', () => setOver(-1));
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(6, zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, {passive: false});
function press(id, on){ $(id).className = on ? 'on' : ''; $(id).setAttribute('aria-pressed', String(on)); }
function mode(v){ view = v; press('mColour', v === 'colour'); press('mPieces', v === 'pieces'); press('mParts', v === 'parts');
  legend.hidden = v !== 'parts'; if (v !== 'parts'){ pin = hot = -1; fillLegend(); } draw(); }
function setNames(on){ names = on; press('names', on); draw(); }
$('mColour').onclick = () => mode('colour');
$('mPieces').onclick = () => mode('pieces');
$('mParts').onclick = () => mode('parts');
$('names').onclick = () => setNames(!names);
$('spin').onclick = () => { spin = !spin; press('spin', spin); };
$('reset').onclick = () => { yaw = 0.6; pitch = 0.15; zoom = 1; draw(); };
if (P.length){
  for (const id of ['mParts', 'names', 'sep']) $(id).hidden = false;
  $('hint').textContent = 'Drag to turn, scroll to zoom. Piece numbers are the build steps. Point at the model for a part\u2019s name.';
  fillLegend();
  const asks = location.hash.slice(1).split(/[,&]/);   // model_viewer.html#parts,names
  if (asks.includes('parts')) mode('parts');
  if (asks.includes('names')) setNames(true);
}
window.addEventListener('resize', draw); draw(); requestAnimationFrame(tick);
tell({ready: true, parts: P.map(part => part.name)});
</script></body></html>
"""


def _data_url(tex, size: int = 2048) -> str:
    """A texture as an embedded JPEG, resized to a power of two so it may repeat."""
    im = tex if isinstance(tex, Image.Image) else Image.fromarray(np.asarray(tex))
    buf = io.BytesIO()
    im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def part_data(mesh, centres: np.ndarray, area: np.ndarray) -> tuple[list[int], list[dict]]:
    """(for each face its part's place in the list, or -1; the parts in use: name and middle).
    The middle is the part's centre of area, where its name is written. Parts of one name are one."""
    part, told = getattr(mesh, "part", None), getattr(mesh, "part_names", None)
    if part is None or not told or len(part) != len(centres):
        return [], []
    part = np.asarray(part, int)
    at: dict[str, int] = {}
    parts: list[dict] = []
    face = np.full(len(part), -1)
    for i in np.unique(part):
        if not 0 <= i < len(told):
            continue
        name = str(told[int(i)])
        if name not in at:
            at[name] = len(parts)
            parts.append({"name": name})
        face[part == i] = at[name]
    for k, row in enumerate(parts):
        idx = np.nonzero(face == k)[0]
        w = area[idx] / max(area[idx].sum(), 1e-12)
        row["p"] = np.round((centres[idx] * w[:, None]).sum(0), 2).tolist()
    return face.tolist(), parts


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
    face_part, parts = part_data(mesh, tri.mean(1), area)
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
        "part": [face_part[i] for i in order] if parts else [],
        "parts": parts,
    }
    return PAGE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
