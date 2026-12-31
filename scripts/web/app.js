// The pages of scripts/serve.py: coverage, one species, and the jobs panel. No build step.
"use strict";

const view = document.getElementById("view");
const crumbs = document.getElementById("crumbs");
const liveMark = document.getElementById("live");

// ---- small helpers

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

// el.replaceChildren, leaving out what is not there (it would write "null")
function put(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
}

const pad3 = (n) => String(n).padStart(3, "0");
const nice = (t) => String(t || "").toLowerCase().replace(/(^|[\s(-])\p{L}/gu, (c) => c.toUpperCase());
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
function fmt(v, digits = 2) {
  if (!isNum(v)) return "–";
  return Number.isInteger(v) ? String(v) : v.toFixed(digits);
}
function plural(n, one, many) {
  return `${fmt(n)} ${n === 1 ? one : many || one + "s"}`;
}
function ago(seconds) {
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 5) return "just now";
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
function bytes(n) {
  return n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} kB` : `${(n / 1048576).toFixed(1)} MB`;
}
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

async function postJSON(url, body) {
  let r;
  try {
    r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    throw new Error("The server did not answer. Is serve.py still running?");
  }
  let data = {};
  try { data = await r.json(); } catch (e) { /* a plain refusal */ }
  if (!r.ok) throw new Error(data.error || `The server refused (${r.status}).`);
  return data;
}
function took(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return s < 90 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}

const SOURCES = {
  stadium: { letter: "S", name: "Pokémon Stadium 2" },
  xd: { letter: "X", name: "Pokémon XD" },
  artwork: { letter: "A", name: "the artwork" },
};
const GAMES = ["stadium", "xd"];
const ours = (s) => s.nets.stadium || s.nets.xd || null;
const canBuild = (s) => !!(s.available && (s.available.stadium || s.available.xd));

// ---- coverage

const STATES = [
  ["all", "All species", () => true],
  ["ours", "Net of ours", (s) => !!ours(s)],
  ["stadium", "From Stadium 2", (s) => !!s.nets.stadium],
  ["xd", "From XD", (s) => !!s.nets.xd],
  ["todo", "In a game, not built", (s) => !ours(s) && canBuild(s)],
  ["designer", "Designer pack", (s) => !!s.designer],
  ["nodesigner", "No designer pack", (s) => !s.designer],
  ["new", "Only ours, no pack", (s) => !!ours(s) && !s.designer],
];

const cover = { data: null, json: "", scroll: 0, fresh: new Set(), sort: ["dex", 1] };

function filters() {
  const p = new URLSearchParams(location.search);
  const gens = (p.get("gen") || "1,2,3").split(",").filter(Boolean).map(Number);
  return { q: p.get("q") || "", state: p.get("state") || "all", gens: new Set(gens), table: p.get("view") === "table" };
}
function setFilters(change) {
  const f = { ...filters(), ...change };
  const p = new URLSearchParams();
  if (f.q) p.set("q", f.q);
  if (f.state !== "all") p.set("state", f.state);
  const gens = [...f.gens].sort((a, b) => a - b).join(",");
  if (gens !== "1,2,3") p.set("gen", gens);
  if (f.table) p.set("view", "table");
  const q = p.toString();
  history.replaceState(null, "", "/" + (q ? "?" + q : ""));
  drawCoverage();
}
function matches(s, q) {
  if (!q) return true;
  q = q.trim().toLowerCase().replace(/^#/, "");
  if (/^\d+$/.test(q)) return String(s.dex) === String(Number(q)) || pad3(s.dex).startsWith(q);
  if (/^\d+\s*-\s*\d+$/.test(q)) {
    const [a, b] = q.split("-").map(Number);
    return s.dex >= a && s.dex <= b;
  }
  return s.name.toLowerCase().includes(q) || s.types.some((t) => t.toLowerCase() === q);
}

// a glue tab per source: filled where the net (or pack) exists, pale where the game holds the
// model and nothing is built from it yet, blank where there is nothing to build from
function gameTab(s, game) {
  const name = SOURCES[game].name, can = s.available ? s.available[game] : false;
  const state = s.nets[game] ? " on" : can ? " can" : "";
  const title = s.nets[game] ? `Net of ours from ${name}`
    : can ? `${name} holds a model of it: not built yet`
    : can === null ? `No net from ${name} (the disc has not been read yet)` : `${name} has no model of it`;
  return h("i", { class: `tab ${game[0]}${state}`, title }, SOURCES[game].letter);
}
function tabs(s) {
  const d = s.designer;
  return h("span", { class: "tabs" },
    h("i", { class: `tab d${d && d.kind !== "standard" ? " part" : ""}${d ? " on" : ""}`,
      title: d ? `Designer pack: ${plural(d.models, "model")}${d.kind === "standard" ? "" : " (chibi or doll only)"}` : "No designer pack" }, "D"),
    gameTab(s, "stadium"), gameTab(s, "xd"));
}

function tile(s) {
  const net = ours(s);
  return h("a", { class: "tile" + (net ? " built" : canBuild(s) ? " can" : ""), href: `/species/${s.dex}`, id: `t${s.dex}`, "data-link": true },
    h("span", { class: "no" }, pad3(s.dex)),
    s.sprite ? h("img", { src: s.sprite, alt: "", loading: "lazy", width: 56, height: 56 }) : h("span", { class: "nosprite" }),
    h("span", { class: "name" }, s.name),
    h("span", { class: "nums" }, net ? `${fmt(net.pieces)} pieces, ${plural(net.pages, "page")}` : "\u00a0"),
    tabs(s));
}

const COLUMNS = [
  ["dex", "No.", (r) => r.s.dex],
  ["name", "Species", (r) => r.s.name],
  ["designer", "Designer pack", (r) => (r.s.designer ? r.s.designer.models : 0)],
  ["source", "Model from", (r) => (r.net ? r.net.source : "")],
  ["triangles", "Triangles", (r) => r.net?.triangles],
  ["pieces", "Pieces", (r) => r.net?.pieces],
  ["pages", "Pages", (r) => r.net?.pages],
  ["gap_mm", "Closure gap, mm", (r) => r.net?.gap_mm],
  ["largest_plug", "Hardest closing piece, edges", (r) => r.net?.largest_plug],
  ["loose_strip_pct", "Cuts on loose strips, %", (r) => r.net?.loose_strip_pct],
  ["updated", "Made", (r) => r.net?.updated],
];

function table(list) {
  const rows = [];
  for (const s of list) {
    const nets = ["stadium", "xd"].map((k) => s.nets[k]).filter(Boolean);
    for (const net of nets.length ? nets : [null]) rows.push({ s, net });
  }
  const [key, dir] = cover.sort;
  const get = COLUMNS.find((c) => c[0] === key)[2];
  rows.sort((a, b) => {
    const x = get(a), y = get(b);
    if (x === y || (x == null && y == null)) return a.s.dex - b.s.dex;
    if (x == null || x === "") return 1;
    if (y == null || y === "") return -1;
    return (x < y ? -1 : 1) * dir;
  });
  const head = h("tr", {}, COLUMNS.map(([k, label]) =>
    h("th", { scope: "col", "aria-sort": k === key ? (dir > 0 ? "ascending" : "descending") : null },
      h("button", { type: "button", onclick: () => { cover.sort = [k, k === key ? -dir : 1]; drawCoverage(); } }, label))));
  const body = rows.map(({ s, net }) => h("tr", { class: net ? "built" : "", id: `t${s.dex}` },
    h("td", { class: "n" }, pad3(s.dex)),
    h("th", { scope: "row" }, h("a", { href: `/species/${s.dex}`, "data-link": true }, s.name)),
    h("td", {}, s.designer ? (s.designer.kind === "standard" ? plural(s.designer.models, "model") : "chibi or doll only") : "–"),
    h("td", {}, net ? SOURCES[net.source].name.replace("Pokémon ", "") + (net.letter ? ", A4 and Letter" : "")
      : canBuild(s) ? h("span", { class: "could" }, "could be " + GAMES.filter((g) => s.available[g]).map((g) => SOURCES[g].name.replace("Pokémon ", "")).join(" or ")) : "–"),
    h("td", { class: "n" }, fmt(net?.triangles)),
    h("td", { class: "n" }, fmt(net?.pieces)),
    h("td", { class: "n" }, fmt(net?.pages)),
    h("td", { class: "n" }, net ? fmt(net.gap_mm, 3) : "–"),
    h("td", { class: "n" }, fmt(net?.largest_plug)),
    h("td", { class: "n" }, net ? fmt(net.loose_strip_pct, 1) : "–"),
    h("td", {}, net?.updated ? ago(net.updated) : "–")));
  return h("div", { class: "tablewrap" }, h("table", { class: "nets" }, h("thead", {}, head), h("tbody", {}, body)));
}

function drawCoverage() {
  const data = cover.data;
  if (!data) return;
  const f = filters();
  const hadFocus = document.activeElement && document.activeElement.id === "q";
  const caret = hadFocus ? document.activeElement.selectionStart : null;
  const allGens = [...new Set(data.species.map((s) => s.gen))].filter((g) => g != null).sort((a, b) => a - b);
  const inGens = data.species.filter((s) => f.gens.has(s.gen));
  const test = (STATES.find((s) => s[0] === f.state) || STATES[0])[2];
  const shown = inGens.filter((s) => test(s) && matches(s, f.q));

  const search = h("input", {
    id: "q", type: "search", value: f.q, placeholder: "Find by name, number, range (1-151) or type", autocomplete: "off",
    spellcheck: "false", "aria-label": "Find a species",
    oninput: (e) => setFilters({ q: e.target.value }),
    onkeydown: (e) => {
      if (e.key === "Enter" && shown.length) go(`/species/${shown[0].dex}`);
      if (e.key === "Escape") { e.target.value = ""; setFilters({ q: "" }); }
    },
  });
  const gens = h("div", { class: "seg", role: "group", "aria-label": "Generations" }, allGens.map((g) =>
    h("button", {
      type: "button", "aria-pressed": String(f.gens.has(g)), title: `Generation ${g}`,
      onclick: (e) => {
        const next = new Set(f.gens);
        if (e.shiftKey || e.ctrlKey) { next.has(g) ? next.delete(g) : next.add(g); } else { next.clear(); next.add(g); }
        setFilters({ gens: next.size ? next : new Set([g]) });
      },
    }, g)),
    h("button", { type: "button", class: "wide", "aria-pressed": String([1, 2, 3].every((g) => f.gens.has(g)) && f.gens.size === 3),
      title: "The generations the two games hold", onclick: () => setFilters({ gens: new Set([1, 2, 3]) }) }, "1–3"),
    h("button", { type: "button", class: "wide", "aria-pressed": String(f.gens.size === allGens.length),
      onclick: () => setFilters({ gens: new Set(allGens) }) }, "All"));
  const views = h("div", { class: "seg", role: "group", "aria-label": "Layout" },
    h("button", { type: "button", class: "wide", "aria-pressed": String(!f.table), onclick: () => setFilters({ table: false }) }, "Grid"),
    h("button", { type: "button", class: "wide", "aria-pressed": String(f.table), onclick: () => setFilters({ table: true }) }, "Table"));

  const counts = h("div", { class: "counts", role: "group", "aria-label": "Show" }, STATES.map(([key, label, fn]) => {
    const n = inGens.filter(fn).length;
    return h("button", { type: "button", class: "count c-" + key, "aria-pressed": String(f.state === key),
      onclick: () => setFilters({ state: f.state === key ? "all" : key }) },
      h("b", {}, n), h("span", {}, label),
      h("i", { class: "share", style: `--share:${inGens.length ? (100 * n / inGens.length).toFixed(1) : 0}%` }));
  }));

  // two lanes of one mark per species in dex order: where the packs are, and where our nets are
  const jump = (s) => () => { const t = document.getElementById(`t${s.dex}`); if (t) { t.scrollIntoView({ block: "center" }); t.focus(); } };
  const lane = (name, cls, n) => h("div", { class: "lane" }, h("span", { class: "lane-name" }, name),
    h("div", { class: "marks" }, inGens.map((s) => h("i", { class: cls(s), title: `${pad3(s.dex)} ${s.name}`, onclick: jump(s) }))),
    h("span", { class: "lane-n" }, `${n} of ${inGens.length}`));
  const perGen = allGens.filter((g) => f.gens.has(g)).map((g) => [g, inGens.filter((s) => s.gen === g)]).filter(([, l]) => l.length);
  const built = inGens.filter((s) => ours(s)).length, packed = inGens.filter((s) => s.designer).length;
  const ribbon = h("div", { class: "ribbon", role: "img",
    "aria-label": `${built} of ${inGens.length} species have a net of ours; ${packed} have a designer pack` },
    lane("Designer packs", (s) => (s.designer ? (s.designer.kind === "standard" ? "d" : "d part") : ""), packed),
    lane("Our nets", (s) => (s.nets.stadium && s.nets.xd ? "s x" : s.nets.stadium ? "s" : s.nets.xd ? "x" : canBuild(s) ? "" : "na"), built),
    h("div", { class: "lane axis", "aria-hidden": "true" }, h("span", { class: "lane-name" }),
      h("div", { class: "marks" }, perGen.map(([g, l]) => h("span", { style: `flex:${l.length}` }, `Gen ${g}`, h("small", {}, ` ${l[0].dex}–${l[l.length - 1].dex}`)))),
      h("span", { class: "lane-n" })));

  const legend = h("p", { class: "legend" },
    h("span", {}, `${shown.length} of ${inGens.length} shown.`),
    h("span", {}, h("i", { class: "tab d on" }, "D"), "designer pack"),
    h("span", {}, h("i", { class: "tab d part on" }, "D"), "chibi or doll only"),
    h("span", {}, h("i", { class: "tab s on" }, "S"), h("i", { class: "tab x on" }, "X"), "our net from Stadium 2, from XD"),
    h("span", {}, h("i", { class: "tab s can" }, "S"), h("i", { class: "tab x can" }, "X"), "the game holds the model, not built yet"),
    data.xd_known !== false ? null : h("span", {}, "What the XD disc holds is not known until one model is read from it."),
    data.report ? h("a", { href: data.report }, "The written report") : null);

  let body;
  if (!shown.length) {
    body = h("p", { class: "empty" }, f.q ? `Nothing matches “${f.q}” with these filters. ` : "No species in this state. ",
      h("button", { type: "button", class: "linklike", onclick: () => setFilters({ q: "", state: "all" }) }, "Show all species"));
  } else if (f.table) {
    body = table(shown);
  } else {
    body = h("div", { class: "grid" }, shown.map(tile));
  }
  const start = data.totals.ours ? null : h("p", { class: "note" }, h("b", {}, "No net of ours yet. "),
    "Open a species and build its net from there, or run ", h("code", {}, "batch_generate.py rom"), " (see the README); it appears here by itself.");

  const extra = data.xd_models.length ? h("section", { class: "xd" },
    h("h2", {}, data.xd_known === undefined ? "Read from the XD disc, not unfolded" : "Read from the XD disc, species not known"),
    h("div", { class: "xdrow" }, data.xd_models.map((m) => h("figure", {},
      m.idle ? h("img", { src: m.idle, alt: `${m.archive} idle animation`, loading: "lazy" }) : null,
      h("figcaption", {}, h("b", {}, m.archive), ` ${fmt(m.triangles)} triangles, idle of ${fmt(m.frames)} frames. `,
        m.poses_page ? h("a", { href: m.poses_page }, "Every animation") : null))))) : null;

  view.replaceChildren(h("section", { class: "cover" },
    h("div", { class: "controls" }, search, gens, views), counts, ribbon, legend, start, body, extra));
  document.title = "Net coverage";
  crumbs.replaceChildren();
  if (hadFocus) { const q = document.getElementById("q"); q.focus(); q.setSelectionRange(caret, caret); }
  for (const dex of cover.fresh) document.getElementById(`t${dex}`)?.classList.add("fresh");
  cover.fresh.clear();
  markBuilds();
}

async function loadCoverage(changed) {
  const data = await getJSON("/api/coverage");
  const json = JSON.stringify({ ...data, version: 0 });
  if (json === cover.json && view.querySelector(".cover")) return;
  cover.data = data;
  cover.json = json;
  for (const name of changed || []) if (/^\d+$/.test(name)) cover.fresh.add(Number(name));
  drawCoverage();
}

// ---- builds: one at a time on the server, the rest waiting

const builds = { ready: {}, jobs: [], done: [], loaded: false, old: false };
const wantLetter = new Map(); // "dex:game" -> whether the Letter box is ticked
const buildErrors = new Map(); // "dex:game" -> what the server said when asked

const jobOf = (dex, game) => builds.jobs.find((j) => j.dex === dex && j.game === game);
function jobLine(j) {
  if (j.state === "waiting") {
    const ahead = builds.jobs.indexOf(j);
    return ahead > 0 ? `Waiting, ${plural(ahead, "build")} ahead of it` : "Waiting to start";
  }
  return `Building ${j.step || "the net"}, ${took(Date.now() / 1000 - j.started)} so far`;
}
async function startBuild(dex, game, letter) {
  const key = `${dex}:${game}`;
  buildErrors.delete(key);
  try {
    await postJSON("/api/build", { dex, game, letter: !!letter });
  } catch (e) {
    buildErrors.set(key, e.message);
  }
  await loadBuilds();
}
async function cancelBuild(id) {
  try { await postJSON("/api/build/cancel", { id }); } catch (e) { /* it ended by itself meanwhile */ }
  await loadBuilds();
}
function showLog(name) {
  toggleJobs(true);
  const open = () => { const log = logs.get(name); if (log) { log.el.open = true; log.el.scrollIntoView({ block: "nearest" }); } };
  open();
  setTimeout(open, 600);
}

// The build control of one species and game. It is filled again whenever the builds change, so
// the page around it (and anything being typed there) stays as it is.
function buildSlot(sp, game, has, letter) {
  const key = `${sp.dex}:${game}`;
  if (!wantLetter.has(key)) wantLetter.set(key, !!letter);
  const el = h("div", { class: "buildslot", dataset: { dex: sp.dex, game, has: has ? "1" : "", name: sp.name } });
  fillSlot(el);
  return el;
}
function fillSlot(el) {
  const dex = Number(el.dataset.dex), game = el.dataset.game, has = !!el.dataset.has, key = `${dex}:${game}`;
  const job = jobOf(dex, game);
  const last = builds.done.find((j) => j.dex === dex && j.game === game);
  const ready = builds.ready[game];
  if (job) {
    el.replaceChildren(h("div", { class: "progress " + job.state, role: "status" },
      h("p", { class: "state" }, h("b", {}, jobLine(job)), job.letter ? " (with Letter pages)" : ""),
      job.state === "running" ? h("p", { class: "last" }, job.last || "Starting…") : null,
      h("div", { class: "row" },
        h("button", { type: "button", class: "btn", onclick: () => cancelBuild(job.id) }, job.state === "running" ? "Cancel the build" : "Take out of the queue"),
        h("button", { type: "button", class: "linklike", onclick: () => showLog(job.log) }, "Follow the log"))));
    return;
  }
  const off = builds.old ? "This server was started before it could build: stop it and start serve.py again (with --blender)."
    : !builds.loaded ? "Asking the server whether it can build…" : ready && !ready.ok ? ready.why : "";
  const busy = builds.jobs.length ? ` It waits for ${plural(builds.jobs.length, "build")} ahead of it.` : "";
  const error = buildErrors.get(key);
  put(el,
    h("div", { class: "row" },
      h("button", { type: "button", class: "btn" + (has ? "" : " main"), disabled: !!off,
        onclick: (e) => { e.target.disabled = true; startBuild(dex, game, wantLetter.get(key)); } },
        has ? "Rebuild this net" : `Build the net from ${SOURCES[game].name.replace("Pokémon ", "")}`),
      h("label", { class: "check" }, h("input", { type: "checkbox", checked: wantLetter.get(key), disabled: !!off,
        onchange: (e) => wantLetter.set(key, e.target.checked) }), "also on Letter paper")),
    off ? h("p", { class: "why" }, off)
      : h("p", { class: "hint" }, `Runs Blender and the unfolder on this machine: half a minute to a few minutes.${busy}`),
    error ? h("p", { class: "why bad", role: "alert" }, error) : null,
    last && last.state !== "done" ? h("p", { class: "why" + (last.state === "failed" ? " bad" : "") },
      `The last build ${last.state === "failed" ? "failed" : "was cancelled"} ${ago(last.ended)}: ${last.note}. `,
      h("button", { type: "button", class: "linklike", onclick: () => showLog(last.log) }, "Read its log")) : null);
}
function markBuilds() {
  for (const el of view.querySelectorAll(".buildslot")) fillSlot(el);
  for (const el of view.querySelectorAll(".tile.building, .tile.queued, tr.building, tr.queued")) {
    el.classList.remove("building", "queued");
    el.querySelector(".nums")?.replaceChildren(el.dataset.nums || "\u00a0");
  }
  for (const j of builds.jobs) {
    const el = document.getElementById(`t${j.dex}`);
    if (!el) continue;
    el.classList.add(j.state === "running" ? "building" : "queued");
    const nums = el.querySelector(".nums");
    if (nums) {
      if (el.dataset.nums === undefined) el.dataset.nums = nums.textContent;
      nums.textContent = j.state === "running" ? "building…" : "in the queue";
    }
  }
}
function drawBuilds() {
  markBuilds();
  const box = document.getElementById("builds");
  const running = builds.jobs.filter((j) => j.state === "running").length;
  const row = (j, live) => h("li", { class: j.state },
    h("a", { href: `/species/${j.dex}#${j.game}`, "data-link": true }, `${pad3(j.dex)} ${j.name}`),
    h("span", { class: "meta" }, `${SOURCES[j.game].name.replace("Pokémon ", "")}${j.letter ? ", Letter too" : ""}. `,
      live ? jobLine(j) : `${j.state === "done" ? "Built" : j.state === "failed" ? "Failed" : "Cancelled"} ${ago(j.ended)}${j.state === "done" ? "" : ": " + j.note}`),
    live && j.state === "running" && j.last ? h("span", { class: "last" }, j.last) : null,
    live ? h("button", { type: "button", class: "btn small", onclick: () => cancelBuild(j.id) }, j.state === "running" ? "Cancel" : "Remove")
      : h("button", { type: "button", class: "linklike", onclick: () => showLog(j.log) }, "log"));
  const off = GAMES.filter((g) => builds.ready[g] && !builds.ready[g].ok);
  put(box,
    h("h3", {}, builds.jobs.length ? `Builds: ${running ? "1 running" : "none running"}${builds.jobs.length > running ? `, ${builds.jobs.length - running} waiting` : ""}` : "Builds"),
    builds.jobs.length ? h("ol", { class: "queue" }, builds.jobs.map((j) => row(j, true)))
      : h("p", { class: "hint" }, builds.old ? "This server was started before it could build: stop it and start serve.py again."
        : off.length === 2 ? builds.ready.stadium.why.replace("--rom FILE (", "--rom FILE or --disc FILE (")
        : "Nothing is building. Start one from a species' page; they run one at a time."),
    builds.done.length ? h("ul", { class: "queue done" }, builds.done.slice(0, 4).map((j) => row(j, false))) : null);
  showJobsCount();
}
let buildsBusy = false, buildsAgain = false;
async function loadBuilds() {
  if (buildsBusy) { buildsAgain = true; return; }
  buildsBusy = true;
  try {
    const data = await getJSON("/api/builds");
    Object.assign(builds, data, { loaded: true });
    drawBuilds();
  } catch (e) {
    if (/: 404$/.test(e.message) && !builds.old) { builds.old = true; drawBuilds(); } // a server from before builds
  }
  buildsBusy = false;
  if (buildsAgain) { buildsAgain = false; loadBuilds(); }
}

// ---- one species

const species = { dex: null, json: "", tab: null, waiting: false };
const FILE_LABELS = [
  ["pdf", "Net with fold lines", "PDF"],
  ["lineless", "Net without fold lines", "PDF"],
  ["shiny", "Shiny, with fold lines", "PDF"],
  ["shiny_lineless", "Shiny, without fold lines", "PDF"],
  ["pdo", "Pepakura file", "PDO"],
  ["instructions", "Building instructions", "text"],
];
const NAME_OK = /^[\p{L}\p{N}][\p{L}\p{N} '()-]{0,39}$/u;

function metricsTable(net, keys) {
  const theirs = net.designer_metrics;
  const names = Object.keys(net.metrics);
  if (!names.length) return null;
  const first = keys.filter((k) => names.includes(k));
  const rest = names.filter((k) => !first.includes(k));
  const row = (k) => h("tr", {}, h("th", { scope: "row" }, k), h("td", {}, fmt(net.metrics[k])), theirs ? h("td", {}, fmt(theirs[k])) : null);
  const head = h("tr", {}, h("th", {}), h("th", { scope: "col" }, "ours"), theirs ? h("th", { scope: "col" }, "designer's") : null);
  const top = [];
  if (net.designer_model) {
    top.push(h("tr", {}, h("th", { scope: "row" }, "triangles"), h("td", {}, fmt(net.triangles)), h("td", {}, fmt(net.designer_model.triangles))));
    top.push(h("tr", {}, h("th", { scope: "row" }, "pages"), h("td", {}, fmt(net.pages)), h("td", {}, fmt(net.designer_model.pages))));
  }
  return h("div", { class: "measures" },
    h("table", {}, h("thead", {}, head), h("tbody", {}, top, first.map(row))),
    rest.length ? h("details", {}, h("summary", {}, `All ${names.length} measures`),
      h("table", {}, h("thead", {}, head.cloneNode(true)), h("tbody", {}, rest.map(row)))) : null);
}

// What the 3D viewers inside this page say (scripts/viewer.py): each editor of part names
// listens to the viewer beside it. Only a frame of this page, from this server, is heard.
const viewerHeard = new WeakMap(); // an iframe -> what to do with its message
window.addEventListener("message", (e) => {
  const d = e.data;
  if (e.origin !== location.origin || !d || d.source !== "papercraft-viewer") return;
  for (const frame of view.querySelectorAll("iframe")) {
    if (frame.contentWindow === e.source) { viewerHeard.get(frame)?.(d); return; }
  }
});

// The model's parts and the names typed for them. Saved as parts.json beside the net, which the
// next build reads: the sheets on this page keep the old names until then. Beside the table the
// model is shown by part: the row pointed at or typed in is lit there, and a name typed and not
// built yet is written on its part as pending.
function partsEditor(sp, net) {
  const p = net.parts;
  if (!p || !GAMES.includes(net.source)) return null;
  const status = h("p", { class: "status", role: "status" });
  const box = h("section", { class: "parts" });
  const onModel = (r) => r.on_model || r.key; // what the net on this page calls the part
  const clean = (text) => text.trim().replace(/\s+/g, " ");
  // ---- the model beside the table
  const frame = net.files.viewer ? h("iframe", { src: net.files.viewer + "#parts", title: `${sp.name}'s parts in 3D`, loading: "lazy" }) : null;
  const frameNote = h("span", {}, "Its parts, as this net names them. Point at a row, or at the model.");
  let linked = false, hover = null, focus = null;
  const pending = () => {
    const out = [];
    for (const r of p.rows) {
      const input = box.querySelector(`input[data-row="${p.rows.indexOf(r)}"]`);
      const want = (input ? clean(input.value) : r.typed) || r.key; // an empty field: the automatic name again
      if (want.toLowerCase() !== onModel(r).toLowerCase()) out.push([onModel(r), want]);
    }
    return out;
  };
  const tellViewer = () => {
    if (!frame || !linked || !frame.contentWindow) return;
    const r = hover || focus;
    frame.contentWindow.postMessage({ source: "papercraft-page", highlight: r ? [onModel(r), r.key, r.typed].filter(Boolean) : [], pending: pending() }, location.origin);
  };
  if (frame) {
    viewerHeard.set(frame, (d) => {
      if (d.ready) {
        linked = true;
        tellViewer();
      } else if ("over" in d) {
        const name = typeof d.over === "string" ? d.over.toLowerCase() : null;
        p.rows.forEach((r, i) => box.querySelector(`tr[data-row="${i}"]`)?.classList.toggle("hot", name !== null && onModel(r).toLowerCase() === name));
      }
    });
    // a viewer written before it showed parts says nothing
    frame.addEventListener("load", () => setTimeout(() => {
      if (!linked) frameNote.textContent = "This 3D view was made before it could show parts. Rebuild the net to see the names on the model.";
    }, 2500));
  }
  const point = (r) => ({
    onmouseenter: () => { hover = r; tellViewer(); },
    onmouseleave: () => { if (hover === r) { hover = null; tellViewer(); } },
    onfocusin: () => { focus = r; tellViewer(); },
    onfocusout: () => { if (focus === r) { focus = null; tellViewer(); } },
  });
  const field = (attrs) => h("input", { type: "text", maxlength: 40, spellcheck: "false", autocomplete: "off",
    oninput: (e) => { box.classList.add("dirty"); e.target.removeAttribute("aria-invalid"); status.textContent = "Not saved yet."; status.className = "status"; tellViewer(); }, ...attrs });
  const rows = p.rows.map((r, i) => h("tr", { class: r.known ? "" : "unknown", "data-row": i, ...point(r) },
    h("th", { scope: "row" }, r.key, r.known ? null : h("small", {}, " not a part of this model")),
    h("td", { class: "n" }, r.pieces ? fmt(r.pieces) : "–"),
    h("td", {}, field({ value: r.typed, placeholder: r.key, "data-key": r.key, "data-row": i, "aria-label": `Name for ${r.key}` }))));
  const otherKey = field({ placeholder: "Another part: name or number", class: "key", "aria-label": "Another part's automatic name or number" });
  const otherName = field({ placeholder: "Its name", "aria-label": "The name for that part" });
  const save = async () => {
    const names = {};
    let bad = null;
    const check = (input, value, empty) => {
      if ((value || !empty) && !NAME_OK.test(value)) { input.setAttribute("aria-invalid", "true"); bad = bad || input; }
    };
    for (const input of box.querySelectorAll("input[data-key]")) {
      const value = clean(input.value);
      check(input, value, true);
      names[input.dataset.key] = value;
    }
    const key = clean(otherKey.value), name = clean(otherName.value);
    if (key || name) { check(otherKey, key, false); check(otherName, name, false); names[key] = name; }
    if (bad) {
      status.textContent = "A name is 1 to 40 letters, digits, spaces or - ' ( ), starting with a letter or digit.";
      status.className = "status bad";
      bad.focus();
      return;
    }
    button.disabled = true;
    try {
      const done = await postJSON("/api/parts", { dex: sp.dex, game: net.source, names });
      box.classList.remove("dirty");
      status.textContent = done.unchanged ? "These names are saved already; nothing changed." : `Saved to ${done.file}.`;
      status.className = "status good";
      await loadSpecies(sp.dex, true);
    } catch (e) {
      status.textContent = e.message;
      status.className = "status bad";
      if (/^no part of this model/.test(e.message) && key) { otherKey.setAttribute("aria-invalid", "true"); otherKey.focus(); }
    }
    button.disabled = false;
  };
  const button = h("button", { type: "button", class: "btn", onclick: save }, "Save the names");
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.tagName === "INPUT") save(); });
  put(box,
    h("div", { class: "names" },
      h("h3", {}, "Part names"),
      h("p", { class: "hint" }, "The names printed on the sheets, in the instructions and on the “goes here” marks",
        p.marks ? ` (${plural(p.marks, "mark")} on this net)` : "", ". Type a better one where the automatic name is wrong; give two parts the same name to make them one. ",
        h("b", {}, "Names apply at the next build"), ": until then the model beside shows a new one as pending."),
      h("div", { class: "tablewrap" }, h("table", { class: "partnames" },
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Automatic name"), h("th", { scope: "col", class: "n" }, "Pieces"), h("th", { scope: "col" }, "Call it"))),
        h("tbody", {}, rows, h("tr", { class: "other" }, h("th", { scope: "row", colspan: 2 }, otherKey), h("td", {}, otherName))))),
      h("div", { class: "row" }, button, status),
      net.names_waiting ? h("p", { class: "names-waiting" }, "Names saved after this net was made are waiting for a build. ",
        h("button", { type: "button", class: "linklike", onclick: () => startBuild(sp.dex, net.source, wantLetter.get(`${sp.dex}:${net.source}`)) }, "Rebuild now")) : null),
    frame ? h("div", { class: "viewer" }, frame, frameNote) : null);
  return box;
}

// the files of a net: one link each, or one for each paper size where there are Letter pages too
function fileLinks(sp, net) {
  const f = net.files, lf = net.letter_files || {}, two = !!lf.pdf;
  const link = (url, k, paper, text) => h("a", { class: "file" + (two ? " mini" : ""), href: url, target: k === "pdo" ? null : "_blank", rel: "noopener",
    title: two ? `${text}, on ${paper} paper` : null,
    download: k === "pdo" ? `${pad3(sp.dex)}_${sp.name.toLowerCase()}${paper === "Letter" ? "_letter" : ""}.pdo` : null }, text);
  const rows = FILE_LABELS.filter(([k]) => f[k] || lf[k]).map(([k, label, kind]) => two
    ? h("div", { class: "filerow" }, h("span", {}, label, h("small", {}, kind)),
      f[k] ? link(f[k], k, "A4", "A4") : h("span", {}), lf[k] ? link(lf[k], k, "Letter", "Letter") : h("span", {}))
    : link(f[k], k, "A4", [h("span", {}, label), h("small", {}, kind)]));
  if (net.poses_page) rows.push(h("a", { class: "file", href: net.poses_page, target: "_blank", rel: "noopener" },
    h("span", {}, "Every animation, frame by frame"), h("small", {}, "page")));
  return rows.length ? h("div", { class: "files" + (two ? " two" : "") }, rows) : null;
}

function netSection(sp, net) {
  const f = net.files;
  const source = SOURCES[net.source] || SOURCES.stadium;
  const title = net.source === "artwork" ? "Generated from the artwork" : `From ${net.game}`;
  const facts = [];
  if (net.failed) facts.push(["Not generated", net.failed]);
  if (isNum(net.triangles)) facts.push(["Triangles", fmt(net.triangles)]);
  if (isNum(net.pieces)) facts.push(["Pieces", fmt(net.pieces)]);
  if (isNum(net.pages)) facts.push(["Pages", isNum(net.letter_pages) ? `${fmt(net.pages)} on A4, ${fmt(net.letter_pages)} on Letter` : fmt(net.pages)]);
  if (isNum(net.gap_mm)) facts.push(["Closure gap", `${fmt(net.gap_mm, 3)} mm`]);
  if (isNum(net.largest_plug)) facts.push(["Hardest closing piece", `${fmt(net.largest_plug)} edges`]);
  if (isNum(net.loose_strip_pct)) facts.push(["Cuts on loose strips", `${fmt(net.loose_strip_pct, 1)}%`]);
  if (net.pose) facts.push(["Pose", net.pose]);
  const j = net.joined;
  if (j && isNum(j["parts before"])) {
    facts.push(["Joined", `${plural(j["parts before"], "part")} into one surface, ${fmt(j["hidden triangles dropped"])} hidden fragments dropped, ${plural(j["holes filled"] || 0, "gap")} closed`]);
  }
  if (net.painted_from) facts.push(["Painted from", Object.entries(net.painted_from).map(([k, v]) => `${k} ${fmt(v, 0)}%`).join(", ")]);
  if (net.colour_distance) facts.push(["Colour distance to the artwork", Object.entries(net.colour_distance).map(([k, v]) => `${k} ${fmt(v, 1)}`).join(", ")]);

  const downloads = fileLinks(sp, net);

  const pictures = [];
  const pic = (url, caption, cls) => url && pictures.push(h("figure", { class: cls || "" },
    h("a", { href: url, target: "_blank", rel: "noopener" }, h("img", { src: url, alt: caption, loading: "lazy" })), h("figcaption", {}, caption)));
  pic(f.idle, "Its idle animation, as the game plays it", "small");
  pic(f.page1, "First page of the net", "small");
  pic(f.sheet, "The joined model from four sides");
  pic(f.guide, "Tinted and numbered by piece, in building order");
  pic(f.poses, "Frames of its idle animation");
  for (const url of net.pictures || []) pic(url, url.endsWith("artwork.png") ? "The artwork" : url.endsWith("model_pose.png") ? "Artwork beside the painted model" : "The generated model from four sides", url.endsWith("artwork.png") ? "small" : "");

  const instructions = f.instructions ? h("details", { class: "instructions",
    ontoggle: async (e) => {
      const pre = e.target.querySelector("pre");
      if (!e.target.open || pre.textContent) return;
      try {
        const r = await fetch(f.instructions);
        pre.textContent = r.ok ? await r.text() : "The instructions are not there any more; a build may be replacing them.";
      } catch (err) { pre.textContent = "The server did not answer."; }
    } }, h("summary", {}, "Read the building instructions here"), h("pre", {})) : null;

  const theirs = sp.designer_net && net.designer_model;
  const game = GAMES.includes(net.source);
  return h("section", { class: `net src-${net.source}`, id: net.source, dataset: { tab: net.source } },
    h("header", {}, h("i", { class: `tab ${net.source[0]} on` }, source.letter), h("h2", {}, title),
      net.updated ? h("span", { class: "when" }, `made ${ago(net.updated)}`) : null),
    h("div", { class: "stage" },
      f.viewer ? h("div", { class: "viewer" }, h("iframe", { src: f.viewer, title: `${sp.name} in 3D`, loading: "lazy" }),
        h("a", { href: f.viewer, target: "_blank", rel: "noopener" }, "Open the 3D viewer in its own tab")) : h("p", { class: "empty" }, net.failed ? "No model was made." : "No 3D viewer yet for this net."),
      h("div", { class: "side" },
        h("dl", { class: "facts" }, facts.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
        downloads,
        game ? buildSlot(sp, net.source, true, net.letter) : null)),
    instructions,
    pictures.length ? h("div", { class: "pictures" }, pictures) : null,
    game ? partsEditor(sp, net) : null,
    Object.keys(net.metrics).length ? h("div", { class: "against" },
      h("div", {}, h("h3", {}, net.designer_model ? `Against the designer's ${nice(net.designer_model.title)}` : "Measures of this net"), metricsTable(net, sp.keys)),
      theirs && sp.designer_net.viewer ? h("div", { class: "viewer" },
        h("iframe", { src: sp.designer_net.viewer, title: "The designer's model in 3D", loading: "lazy" }),
        h("span", {}, "The designer's model, unfolded the designer's way")) : null) : null);
}

// a game that holds the model, with no net made from it yet
function unbuiltSection(sp, game) {
  const name = SOURCES[game].name, m = game === "xd" ? sp.xd_model : null;
  const unknown = sp.available[game] === null;
  const command = game === "stadium"
    ? `uv run python -I scripts/batch_generate.py rom . --dex ${sp.dex} --rom stadium2.z64 --blender blender`
    : `uv run python -I scripts/batch_generate.py rom . --dex ${sp.dex} --disc XD.iso --blender blender`;
  return h("section", { class: `net none src-${game}`, id: game, dataset: { tab: game } },
    h("header", {}, h("i", { class: `tab ${game[0]} can` }, SOURCES[game].letter), h("h2", {}, `Not built from ${name} yet`)),
    h("p", { class: "lead" }, unknown ? "The XD disc has not been read here yet, so whether it holds this species is not known; a build finds out."
      : `${name} holds a model of ${sp.name}${sp.available.xd_archive && game === "xd" ? ` (${sp.available.xd_archive})` : ""}. Nothing has been unfolded from it.`),
    m ? h("div", { class: "pictures plain" },
      m.idle ? h("figure", { class: "small" }, h("img", { src: m.idle, alt: "Its idle animation", loading: "lazy" }), h("figcaption", {}, `Its idle animation on the disc, ${fmt(m.frames)} frames`)) : null,
      m.sheet ? h("figure", {}, h("img", { src: m.sheet, alt: "The model from four sides", loading: "lazy" }),
        h("figcaption", {}, `The game's model, ${fmt(m.triangles)} triangles. `, m.poses_page ? h("a", { href: m.poses_page, target: "_blank", rel: "noopener" }, "Every animation, frame by frame") : null)) : null) : null,
    buildSlot(sp, game, false, false),
    h("details", { class: "byhand" }, h("summary", {}, "Or run it yourself"), h("pre", {}, command),
      h("p", {}, "The page fills in by itself when the files appear.")));
}

function showTab(tab, push) {
  const panels = [...view.querySelectorAll("section.net[data-tab]")];
  if (!panels.length) return;
  if (!panels.some((p) => p.dataset.tab === tab)) tab = panels[0].dataset.tab;
  species.tab = tab;
  for (const p of panels) p.hidden = p.dataset.tab !== tab;
  for (const b of view.querySelectorAll(".switch button")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  if (push && location.hash !== "#" + tab) history.replaceState(null, "", location.pathname + "#" + tab);
}

function drawSpecies(sp) {
  const link = (n, cls, label) => n ? h("a", { class: "step " + cls, href: `/species/${n.dex}`, "data-link": true, title: label },
    h("small", {}, pad3(n.dex)), n.name) : h("span", { class: "step " + cls });
  const has = Object.fromEntries(sp.nets.map((n) => [n.source, n]));
  // a server started before it knew what the games hold says nothing: offer only what is built
  if (!sp.available) sp.available = { stadium: false, xd: false };
  const pseudo = { designer: sp.designer_models.length ? { kind: sp.designer_models.some((m) => m.kind === "standard") ? "standard" : "other", models: sp.designer_models.length } : null, nets: has, available: sp.available };
  const head = h("header", { class: "who" },
    sp.sprite ? h("img", { src: sp.sprite, alt: "", width: 96, height: 96 }) : null,
    h("div", { class: "id" }, h("p", { class: "no" }, `No. ${pad3(sp.dex)}`), h("h1", {}, sp.name),
      h("p", { class: "types" }, [sp.gen ? `Generation ${sp.gen}` : null, ...sp.types].filter(Boolean).join(", "))),
    tabs(pseudo),
    h("span", { class: "grow" }),
    h("nav", { class: "steps", "aria-label": "Neighbouring species" },
      link(sp.previous, "prev", "Previous species (left arrow)"), link(sp.next, "next", "Next species (right arrow)")));

  // one panel per source: a net, or the offer to build one where the game holds the model
  const panels = [];
  for (const game of GAMES) {
    if (has[game]) panels.push([game, SOURCES[game].name.replace("Pokémon ", ""), `${fmt(has[game].pieces)} pieces`, netSection(sp, has[game])]);
    else if (sp.available[game] !== false) panels.push([game, SOURCES[game].name.replace("Pokémon ", ""), "not built", unbuiltSection(sp, game)]);
  }
  if (has.artwork) panels.push(["artwork", "From the artwork", has.artwork.failed ? "not generated" : `${fmt(has.artwork.pieces)} pieces`, netSection(sp, has.artwork)]);
  const bar = panels.length > 1 ? h("div", { class: "switch", role: "tablist", "aria-label": "Where the model came from" },
    panels.map(([key, label, note]) => h("button", { type: "button", role: "tab", dataset: { tab: key }, class: has[key] ? "made" : "",
      onclick: () => showTab(key, true) }, h("i", { class: `tab ${key[0]} ${has[key] ? "on" : "can"}` }, SOURCES[key].letter), h("span", {}, label), h("small", {}, note)))) : null;
  const none = panels.length ? null : h("section", { class: "net none" }, h("h2", {}, "Nothing to build this one from"),
    h("p", { class: "lead" }, `Neither Pokémon Stadium 2 (numbers 1 to 251) nor Pokémon XD holds a model of ${sp.name}, so no net can be made from the games.`,
      sp.designer_models.length ? " The designers' own are below." : ""));

  const packs = h("section", { class: "packs" }, h("h2", {}, sp.designer_models.length ? "The designers' models" : "No designer pack"),
    sp.designer_models.length ? h("div", { class: "packrow" }, sp.designer_models.map((m) => h("article", {},
      m.image ? h("a", { href: m.image, target: "_blank", rel: "noopener" }, h("img", { src: m.image, alt: `${nice(m.title)}, built`, loading: "lazy" })) : null,
      h("div", {},
        h("h3", {}, nice(m.title), m.kind !== "standard" ? h("small", {}, ` ${m.kind}`) : null),
        h("p", {}, [m.difficulty.join(" / "), m.designers.length ? "by " + m.designers.join(", ") : null, m.date ? m.date.slice(0, 4) : null].filter(Boolean).join(", ")),
        h("p", {}, [isNum(m.pieces) ? plural(m.pieces, "piece") : null, isNum(m.pages) ? plural(m.pages, "page") : null].filter(Boolean).join(" on "),
          m.on_disk ? `. Pack in the archive (${m.packs.join(", ")}).` : m.packs.length ? ". Pack not downloaded." : ""),
        m.notes ? h("p", { class: "notes" }, m.notes) : null,
        m.url ? h("p", {}, h("a", { href: m.url, target: "_blank", rel: "noopener noreferrer" }, "Its page on pokemonpapercraft.net")) : null))))
      : h("p", {}, panels.length ? "The archive has no Paperpokés model of this species, so a net of ours is the only one."
        : "The archive has no Paperpokés model of this species either."),
    sp.designer_net && (sp.designer_net.pdf || sp.designer_net.page1) ? h("p", { class: "theirs" }, "The designer's net as measured here: ",
      sp.designer_net.pdf ? h("a", { href: sp.designer_net.pdf, target: "_blank", rel: "noopener" }, "its pages") : null,
      sp.designer_net.pdf && sp.designer_net.instructions ? ", " : null,
      sp.designer_net.instructions ? h("a", { href: sp.designer_net.instructions, target: "_blank", rel: "noopener" }, "the build order found for it") : null, ".") : null);

  view.replaceChildren(h("article", { class: "species" }, head, bar, panels.map((p) => p[3]), none, packs));
  const asked = location.hash.slice(1);
  showTab(panels.some((p) => p[0] === asked) ? asked : panels.some((p) => p[0] === species.tab) ? species.tab : (panels.find((p) => has[p[0]]) || panels[0] || [])[0]);
  document.title = `${sp.name} – net coverage`;
  crumbs.replaceChildren(h("a", { href: "/" + (sessionStorage.getItem("coverQuery") || ""), "data-link": true }, "Coverage"), h("span", {}, `${pad3(sp.dex)} ${sp.name}`));
}

async function loadSpecies(dex, fromEvent) {
  let sp;
  try {
    sp = await getJSON(`/api/species/${dex}`);
  } catch (e) {
    if (fromEvent) return;
    const gone = /: 404$/.test(e.message);
    view.replaceChildren(h("p", { class: "empty" }, gone ? `There is no species number ${dex} here. ` : "The server did not answer. Is serve.py still running? ",
      h("a", { href: "/", "data-link": true }, "Back to coverage")));
    crumbs.replaceChildren(h("a", { href: "/", "data-link": true }, "Coverage"));
    document.title = "Net coverage";
    species.dex = null;
    return;
  }
  const json = JSON.stringify({ ...sp, version: 0 });
  if (fromEvent && species.dex === dex && json === species.json) return;
  // names being typed are not thrown away because a file changed: the page is drawn again after the save
  if (fromEvent && species.dex === dex && view.querySelector(".parts.dirty")) return;
  const y = window.scrollY;
  if (species.dex !== dex) species.tab = null;
  species.dex = dex;
  species.json = json;
  drawSpecies(sp);
  if (fromEvent) window.scrollTo(0, y);
}

// ---- routing

function current() {
  const m = location.pathname.match(/^\/species\/(\d+)$/);
  return m ? { species: Number(m[1]) } : {};
}
async function render(fromEvent, changed) {
  const at = current();
  try {
    if (at.species) await loadSpecies(at.species, fromEvent);
    else await loadCoverage(changed);
  } catch (e) {
    if (!fromEvent) view.replaceChildren(h("p", { class: "empty" }, "The server did not answer. Is serve.py still running? ",
      h("button", { type: "button", class: "linklike", onclick: () => render() }, "Try again")));
  }
}
function go(url) {
  if (!current().species) {
    cover.scroll = window.scrollY;
    sessionStorage.setItem("coverQuery", location.search);
  }
  history.pushState(null, "", url);
  const back = !current().species;
  render().then(() => window.scrollTo(0, back ? cover.scroll : 0));
}
document.addEventListener("click", (e) => {
  const a = e.target.closest && e.target.closest("a[data-link]");
  if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  go(a.getAttribute("href"));
});
window.addEventListener("popstate", () => {
  const back = !current().species;
  render().then(() => back && window.scrollTo(0, cover.scroll));
});
window.addEventListener("hashchange", () => { if (current().species) showTab(location.hash.slice(1)); });

const help = document.getElementById("help");
function toggleHelp() { if (help.open) help.close(); else help.showModal(); }
document.getElementById("help-toggle").addEventListener("click", toggleHelp);
help.addEventListener("click", (e) => { if (e.target === help) help.close(); }); // the backdrop
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (help.open) { if (e.key === "?") help.close(); return; }
  if (e.key === "?" && !typing) {
    toggleHelp();
  } else if (e.key === "/" && !typing) {
    e.preventDefault();
    if (current().species) go("/" + (sessionStorage.getItem("coverQuery") || ""));
    setTimeout(() => document.getElementById("q")?.focus(), 50);
  } else if (typing) {
    return;
  } else if (e.key === "j" || e.key === "J") {
    toggleJobs();
  } else if (e.key === "t" || e.key === "T") {
    themeButton.click();
  } else if (!current().species && (e.key === "g" || e.key === "G")) {
    setFilters({ table: !filters().table });
  } else if (current().species && /^[1-3]$/.test(e.key)) {
    view.querySelectorAll(".switch button")[Number(e.key) - 1]?.click();
  } else if (current().species && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
    view.querySelector(e.key === "ArrowLeft" ? "a.step.prev" : "a.step.next")?.click();
  } else if (current().species && e.key === "Escape") {
    go("/" + (sessionStorage.getItem("coverQuery") || ""));
  }
});

// ---- jobs

const jobsPanel = document.getElementById("jobs");
const jobsList = document.getElementById("jobs-list");
const jobsToggle = document.getElementById("jobs-toggle");
const logs = new Map(); // name -> {offset, text, el, pre, meta, open}

function logLines(text) {
  return text.split("\n").map((l) => { l = l.replace(/\r$/, ""); return l.slice(l.lastIndexOf("\r") + 1); }).join("\n");
}
async function follow(log) {
  if (log.busy) return;
  log.busy = true;
  try {
    for (;;) {
      const r = await getJSON(`/api/log?name=${encodeURIComponent(log.name)}${log.offset == null ? "" : "&from=" + log.offset}`);
      const atEnd = log.pre.scrollTop + log.pre.clientHeight >= log.pre.scrollHeight - 24;
      log.text = (r.reset ? "" : log.text) + r.text;
      if (log.text.length > 400000) log.text = log.text.slice(-300000);
      log.offset = r.offset;
      log.pre.textContent = logLines(log.text) || "Nothing written yet.";
      if (atEnd || r.reset) log.pre.scrollTop = log.pre.scrollHeight;
      if (r.offset >= r.size || !r.text) break;
    }
  } catch (e) { /* the log went away; the next list drops it */ }
  log.busy = false;
}
let logsRunning = 0;
function showJobsCount() {
  // a build's log is one of the running logs; what is waiting is counted beside them
  const waiting = builds.jobs.filter((j) => j.state === "waiting").length;
  const running = Math.max(logsRunning, builds.jobs.length - waiting);
  jobsToggle.classList.toggle("running", running > 0);
  jobsToggle.textContent = "Jobs" + (running ? `, ${running} running` : "") + (waiting ? `, ${waiting} waiting` : "");
}
async function loadJobs() {
  let list;
  try { list = (await getJSON("/api/logs")).logs; } catch (e) { return; }
  logsRunning = list.filter((l) => l.running).length;
  showJobsCount();
  if (jobsPanel.hidden) return;
  const names = new Set(list.map((l) => l.name));
  for (const [name, log] of logs) if (!names.has(name)) { log.el.remove(); logs.delete(name); }
  list.forEach((l, i) => {
    let log = logs.get(l.name);
    if (!log) {
      const pre = h("pre", { tabindex: "0" });
      const meta = h("span", { class: "meta" });
      const el = h("details", { class: "log" }, h("summary", {}, h("b", {}, l.name), meta), pre);
      log = { name: l.name, offset: null, text: "", el, pre, meta };
      el.addEventListener("toggle", () => { if (el.open) follow(log); });
      logs.set(l.name, log);
      if (i === 0 || l.running) el.open = true;
    }
    log.el.classList.toggle("running", l.running);
    log.meta.textContent = `${l.running ? "running, " : ""}${ago(l.modified)}, ${bytes(l.size)}`;
    jobsList.append(log.el); // keeps them newest first
    if (log.el.open) follow(log);
  });
  if (!list.length && !jobsList.querySelector(".empty")) {
    jobsList.replaceChildren(h("p", { class: "empty" }, "No logs yet. A long job that writes to out/research/NAME.log shows up here as it runs."));
  } else if (list.length) {
    jobsList.querySelector(".empty")?.remove();
  }
}
function toggleJobs(show) {
  jobsPanel.hidden = show === undefined ? !jobsPanel.hidden : !show;
  jobsToggle.setAttribute("aria-expanded", String(!jobsPanel.hidden));
  document.body.classList.toggle("with-jobs", !jobsPanel.hidden);
  try { localStorage.setItem("jobs", jobsPanel.hidden ? "0" : "1"); } catch (e) {}
  loadJobs();
}
jobsToggle.addEventListener("click", () => toggleJobs());

// ---- theme

const themeButton = document.getElementById("theme");
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}
function showTheme() { themeButton.textContent = isDark() ? "Light" : "Dark"; }
themeButton.addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) {}
  showTheme();
});
showTheme();

// ---- following the files

function listen() {
  const es = new EventSource("/api/events");
  let first = true;
  es.addEventListener("hello", () => {
    liveMark.textContent = "live";
    liveMark.className = "live on";
    if (!first) { render(true); loadJobs(); loadBuilds(); } // came back after the server was away
    first = false;
  });
  es.addEventListener("change", (e) => render(true, JSON.parse(e.data).changed));
  es.addEventListener("logs", () => { loadJobs(); if (builds.jobs.length) loadBuilds(); }); // a build's last line
  es.addEventListener("builds", () => loadBuilds());
  es.onerror = () => { liveMark.textContent = "reconnecting"; liveMark.className = "live off"; };
}

let wide = true;
try { wide = localStorage.getItem("jobs") !== "0" && window.innerWidth >= 1180; } catch (e) {}
render().then(() => { toggleJobs(wide); loadBuilds(); listen(); });
setInterval(() => { loadJobs(); if (builds.jobs.length || builds.done.length) drawBuilds(); }, 20000); // "running" and the ages go stale without it
document.getElementById("jobs-close").addEventListener("click", () => toggleJobs(false));
