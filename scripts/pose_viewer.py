"""Play a model's animations in the browser, to pick the pose to build.

    uv run python -I scripts/pose_viewer.py STADIUM2.z64 OUT_DIR --dex 4 94 152     # Stadium 2: by Pokédex number
    uv run python -I scripts/pose_viewer.py XD.iso OUT_DIR --dex 25 --name pkx_achamo pkx_gangar   # XD: number or archive name

Writes OUT_DIR/<species>_poses.html (one file that opens offline) and an index.html listing them.
The model plays an animation and turns; pause, step frame by frame or drag the slider, drag the
model to turn it. The menu lists every animation with what the game plays it for (Stadium: idle,
hit, faint and the numbers of the moves that use it, so Gengar's Lick, move 122, is where its
tongue comes out; XD: idle, physical, special, damage, faint). Under the model is the command that
unfolds the frame on show. Only the model is read, nothing is joined or unfolded.
"""

import argparse
import base64
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_view  # noqa: E402
import stadium  # noqa: E402
import viewer  # noqa: E402

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#f3f1ec;font:14px system-ui,sans-serif;color:#222;overflow:hidden}
#gl{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
#bar,#play{position:absolute;left:12px;right:12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#bar{top:12px} #play{bottom:12px}
button,select{font:inherit;padding:6px 12px;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#222;color:#fff;border-color:#222}
#frame{flex:1;min-width:160px} #at{min-width:7.5em;font-variant-numeric:tabular-nums}
#cmd{flex-basis:100%;font:12px ui-monospace,Consolas,monospace;background:#fff;border:1px solid #ccc;border-radius:6px;
  padding:6px 8px;user-select:all;overflow-wrap:anywhere}
</style></head><body>
<canvas id="gl"></canvas>
<div id="bar"><b>__TITLE__</b><select id="clip"></select>
<button id="spin" class="on">Turning</button><button id="reset">Reset view</button></div>
<div id="play"><button id="go" class="on">Playing</button><button id="back">&#9664;</button><button id="fwd">&#9654;</button>
<input id="frame" type="range" min="0" value="0"><span id="at"></span>
<div id="cmd"></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('gl'), gl = cv.getContext('webgl', {antialias: true});
const vs = `attribute vec3 p; attribute vec3 n; attribute vec2 t; attribute vec3 c;
uniform mat4 m; uniform mat3 r; varying vec2 vt; varying vec3 vc; varying float sh;
void main(){ gl_Position = m * vec4(p, 1.0); vt = t; vc = c; sh = 0.72 + 0.28 * abs(normalize(r * n).z); }`;
const fs = `precision mediump float; varying vec2 vt; varying vec3 vc; varying float sh;
uniform sampler2D tex; uniform float useTex;
void main(){ vec3 col = mix(vc, texture2D(tex, vt).rgb, useTex); gl_FragColor = vec4(col * sh, 1.0); }`;
function shader(type, src){ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
function attrib(name, size, data){
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  if (data) gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); return b;
}
const pBuf = attrib('p', 3), nBuf = attrib('n', 3); attrib('t', 2, D.uv); attrib('c', 3, D.flat);
const texs = D.textures.map(src => {
  if (!src) return null;
  const t = gl.createTexture(), im = new Image();
  im.onload = () => { gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); draw(); };
  im.src = src; return t;
});
// each clip: frames x corners x 3 numbers, as 16-bit steps of D.step from D.low
const clips = D.clips.map(c => { const raw = atob(c.data), a = new Int16Array(raw.length / 2);
  for (let i = 0; i < a.length; i++){ const v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8); a[i] = v > 32767 ? v - 65536 : v; }
  return {name: c.name, pose: c.pose, frames: c.frames, every: c.every || 1, data: a}; });
const N = D.corners * 3, pos = new Float32Array(N), nrm = new Float32Array(N);
let clip = 0, frame = 0, playing = true, spin = true, yaw = 0.6, pitch = 0.15, zoom = 1, drag = null;
function show(){
  const c = clips[clip], from = frame * N;
  for (let i = 0; i < N; i++) pos[i] = c.data[from + i] * D.step;
  for (let i = 0; i < N; i += 9){
    const ax = pos[i+3]-pos[i], ay = pos[i+4]-pos[i+1], az = pos[i+5]-pos[i+2];
    const bx = pos[i+6]-pos[i], by = pos[i+7]-pos[i+1], bz = pos[i+8]-pos[i+2];
    let x = ay*bz - az*by, y = az*bx - ax*bz, z = ax*by - ay*bx; const l = Math.hypot(x, y, z) || 1;
    for (let k = 0; k < 9; k += 3){ nrm[i+k] = x/l; nrm[i+k+1] = y/l; nrm[i+k+2] = z/l; }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, nBuf); gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.DYNAMIC_DRAW);
  document.getElementById('frame').value = frame;
  document.getElementById('at').textContent = 'frame ' + frame * c.every + ' of ' + (c.frames - 1) * c.every;
  document.getElementById('cmd').textContent = D.command.replace('POSE', c.pose).replace('FRAME', frame * c.every);
  draw();
}
function draw(){
  const w = cv.clientWidth, h = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (cv.width !== w * dpr || cv.height !== h * dpr){ cv.width = w * dpr; cv.height = h * dpr; }
  gl.viewport(0, 0, cv.width, cv.height);
  gl.clearColor(0.953, 0.945, 0.925, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const R = [cy, 0, -sy,  sy * sp, cp, cy * sp,  sy * cp, -sp, cy * cp];
  const s = 1.5 * zoom / D.size, ax = Math.min(1, h / w), ay = Math.min(1, w / h);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'm'), false,
    [R[0]*s*ax, R[3]*s*ay, -R[6]*s*0.4/zoom, 0,  R[1]*s*ax, R[4]*s*ay, -R[7]*s*0.4/zoom, 0,
     R[2]*s*ax, R[5]*s*ay, -R[8]*s*0.4/zoom, 0,  0, 0, 0, 1]);
  gl.uniformMatrix3fv(gl.getUniformLocation(prog, 'r'), false, [R[0],R[3],R[6], R[1],R[4],R[7], R[2],R[5],R[8]]);
  for (const g of D.groups){
    const t = texs[g.material];
    gl.uniform1f(gl.getUniformLocation(prog, 'useTex'), t ? 1 : 0);
    if (t) gl.bindTexture(gl.TEXTURE_2D, t);
    if (g.twin) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);  // a sheet's two sides: only the near one
    gl.drawArrays(gl.TRIANGLES, g.first, g.count);
  }
}
function pick(i){ clip = i; frame = 0; document.getElementById('frame').max = clips[i].frames - 1; show(); }
function step(d){ const n = clips[clip].frames; frame = (frame + d + n) % n; show(); }
function play(on){ playing = on; const b = document.getElementById('go'); b.className = on ? 'on' : ''; b.textContent = on ? 'Playing' : 'Paused'; }
let last = 0, owed = 0;
function tick(now){
  const dt = Math.min(now - last, 100); last = now;
  if (spin && !drag) yaw += dt * 0.00016;
  if (playing){ owed += dt; if (owed >= 1000 / D.fps){ owed = 0; step(1); } else if (spin && !drag) draw(); }
  else if (spin && !drag) draw();
  requestAnimationFrame(tick);
}
const sel = document.getElementById('clip');
clips.forEach((c, i) => { const o = document.createElement('option'); o.value = i; o.textContent = c.name; sel.appendChild(o); });
sel.onchange = () => pick(+sel.value);
document.getElementById('go').onclick = () => play(!playing);
document.getElementById('back').onclick = () => { play(false); step(-1); };
document.getElementById('fwd').onclick = () => { play(false); step(1); };
document.getElementById('frame').oninput = e => { play(false); frame = +e.target.value; show(); };
document.getElementById('spin').onclick = e => { spin = !spin; e.target.className = spin ? 'on' : ''; };
document.getElementById('reset').onclick = () => { yaw = 0.6; pitch = 0.15; zoom = 1; draw(); };
window.addEventListener('keydown', e => { if (e.key === ' '){ play(!playing); e.preventDefault(); }
  if (e.key === 'ArrowLeft'){ play(false); step(-1); } if (e.key === 'ArrowRight'){ play(false); step(1); } });
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => { if (!drag) return;
  yaw += (e.clientX - drag[0]) / cv.clientWidth * 6.2832;
  pitch = Math.max(-1.2, Math.min(1.2, pitch - (e.clientY - drag[1]) / cv.clientHeight * 1.5708));
  drag = [e.clientX, e.clientY]; draw(); });
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(6, zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, {passive: false});
window.addEventListener('resize', draw); pick(0); requestAnimationFrame(tick);
</script></body></html>
"""


def page(title: str, mesh, clips: list[dict], command: str, fps: int = 30) -> str:
    """The page. mesh: the model with every corner kept; clips: name, pose (as the command wants it) and
    frames (frames, triangles, 3, 3), each frame's triangles in the mesh's order."""
    twin = project_view.twins(mesh)  # faces lying on another: drawn with the far side left out
    order = np.lexsort((twin, mesh.mats))  # one draw call per material, twins apart
    groups, first = [], 0
    for mat in np.unique(mesh.mats):
        for t in (False, True):
            count = int(((mesh.mats == mat) & (twin == t)).sum())
            if count:
                groups.append({"material": int(mat), "first": first * 3, "count": count * 3, "twin": t})
            first += count
    every = np.concatenate([c["frames"].reshape(-1, 3) for c in clips])
    centre = (every.min(0) + every.max(0)) / 2
    size = float(np.ptp(every, axis=0).max())
    step = size / 60000  # 16-bit steps across the largest extent
    data = {
        "size": size,
        "step": step,
        "fps": fps,
        "corners": int(len(mesh.faces) * 3),
        "uv": np.round(np.asarray(mesh.uvs, float)[order], 4).ravel().tolist(),
        "flat": np.round(np.repeat(np.array([mesh.colors[m] for m in mesh.mats[order]]) / 255, 3, 0), 3)
        .ravel()
        .tolist(),
        "groups": groups,
        "textures": [None if t is None else viewer._data_url(t, 256) for t in mesh.textures],
        "command": command,
        "clips": [
            {
                "name": c["name"],
                "pose": str(c["pose"]),
                "frames": len(c["frames"]),
                "every": c.get("every", 1),
                "data": base64.b64encode(
                    np.round((c["frames"][:, order] - centre) / step).astype("<i2").tobytes()
                ).decode("ascii"),
            }
            for c in clips
        ],
    }
    return PAGE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))


def describe(uses: list[str], most: int = 6) -> str:
    """What an animation is played for, short enough for a menu: situations first, then move numbers."""
    named = [u for u in uses if not u.startswith(("move ", "situation "))]
    moves = [u[5:] for u in uses if u.startswith("move ")]
    if moves:
        named.append(
            "moves "
            + ", ".join(moves[:most])
            + (f" and {len(moves) - most} more" if len(moves) > most else "")
        )
    return "; ".join(named) or "not used by a move"


def stadium_page(rom: bytes, dex: int, clips: list, command: str) -> str:
    """The page for a Stadium 2 species. clips: names from stadium.CLIPS or animation numbers."""
    uses = stadium.clip_uses(rom, dex)
    got = []
    for pose in clips:
        try:
            first = stadium.load(rom, dex, pose, 0)
            count = first.clip.frames if first.clip else 1
            frames = []
            for frame in range(count):
                m = (first if frame == 0 else stadium.load(rom, dex, pose, frame)).mesh(weld=False)
                frames.append(m.verts[m.faces])
        except (IndexError, ValueError, struct.error) as e:
            print(f"  {dex}: no clip {pose} ({e})")
            continue
        name = (
            f"{pose} ({count} frames)"
            if isinstance(pose, str)
            else f"{pose}: {describe(uses.get(pose, []))} ({count} frames)"
        )
        got.append({"name": name, "pose": pose, "frames": np.array(frames)})
    if not got:
        raise ValueError(f"species {dex} has none of those animations")
    return page(f"#{dex:03d} poses", stadium.load(rom, dex).mesh(weld=False), got, command)


def xd_page(model, title: str, command: str, most: int = 150) -> str:
    """The page for an XD model: every animation it has, long ones sampled down to `most` frames."""
    got = []
    for clip in model.clips():
        if clip["frames"] < 2 and not clip["uses"]:
            continue
        every = max(1, -(-clip["frames"] // most))
        frames = []
        for f in range(0, clip["frames"], every):
            m = model.mesh(model.pose(clip, f), weld=False)
            frames.append(m.verts[m.faces])
        uses = ", ".join(clip["uses"]) or "not in a slot"
        name = (
            f"{clip['number']}: {uses} ({clip['frames']} frames"
            + (f", every {every}" if every > 1 else "")
            + ")"
        )
        got.append({"name": name, "pose": clip["number"], "frames": np.array(frames), "every": every})
    if not got:
        raise ValueError("the model has no animations")
    got.sort(key=lambda c: "idle" not in str(c["name"]))  # the idle first
    return page(title, model.mesh(weld=False), got, command)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="a Stadium 2 ROM image, or an XD disc image")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dex", type=int, nargs="+", default=[], help="Pokédex numbers")
    ap.add_argument("--name", nargs="+", default=[], help="XD: archive names, such as pkx_gangar")
    ap.add_argument("--clips", nargs="+", default=["all"],
                    help="Stadium: which animations: " + ", ".join(stadium.CLIPS) + ", numbers, or all")  # fmt: skip
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with a.source.open("rb") as f:
        n64 = f.read(4) in (b"\x80\x37\x12\x40", b"\x37\x80\x40\x12", b"\x40\x12\x37\x80")
    if n64:
        rom = stadium.to_z64(a.source.read_bytes())
        for d in a.dex:
            clips = [int(c) if c.isdigit() else c for c in a.clips]
            if clips == ["all"]:  # each animation once (several numbers can name the same clip)
                files = stadium.load(rom, d).clip_files
                clips = [n for n in range(len(files)) if files[n] not in files[:n]]
            command = (f"uv run python -I scripts/stadium.py {a.source} out/stadium --dex {d} --pose POSE --frame FRAME "
                       "--unfold --blender blender")  # fmt: skip
            out = a.out_dir / f"{d:03d}_poses.html"
            out.write_text(stadium_page(rom, d, clips, command), "utf-8")
            print(f"{d}: wrote {out} ({out.stat().st_size // 1024} KB)")
    else:
        import gamecube
        import xd

        disc = gamecube.Disc(a.source)
        table = xd.species_names(disc, a.out_dir)
        for label, name in [(f"{d:03d}", table[d]) for d in a.dex] + [(n, n + ".fsys") for n in a.name]:
            command = (f"uv run python -I scripts/xd.py {a.source} out/xd --name {name[:-5]} --pose POSE --frame FRAME "
                       "--unfold --blender blender")  # fmt: skip
            out = a.out_dir / f"{label}_poses.html"
            out.write_text(xd_page(xd.load(disc, name), f"{label} poses", command), "utf-8")
            print(f"{label}: wrote {out} ({out.stat().st_size // 1024} KB)")
    pages = sorted(a.out_dir.glob("*_poses.html"))  # every species done so far, not only this run's
    links = "".join(f"<li><a href='{p.name}'>{p.name[:-11]}</a></li>" for p in pages)
    (a.out_dir / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>Poses</title><body style='font:16px system-ui;margin:24px'>"
        f"<h1>Poses</h1><ul>{links}</ul>", "utf-8")  # fmt: skip


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    main()
