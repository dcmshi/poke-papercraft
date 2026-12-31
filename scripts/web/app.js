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

const SOURCES = {
  stadium: { letter: "S", name: "Pokémon Stadium 2" },
  xd: { letter: "X", name: "Pokémon XD" },
  artwork: { letter: "A", name: "the artwork" },
};
const ours = (s) => s.nets.stadium || s.nets.xd || null;

// ---- coverage

const STATES = [
  ["all", "All species", () => true],
  ["ours", "Net of ours", (s) => !!ours(s)],
  ["stadium", "From Stadium 2", (s) => !!s.nets.stadium],
  ["xd", "From XD", (s) => !!s.nets.xd],
  ["designer", "Designer pack", (s) => !!s.designer],
  ["nodesigner", "No designer pack", (s) => !s.designer],
  ["new", "Ours, no designer pack", (s) => !!ours(s) && !s.designer],
  ["todo", "Not built yet", (s) => !ours(s)],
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

function tabs(s) {
  const d = s.designer;
  const mark = (cls, on, letter, title) => h("i", { class: `tab ${cls}${on ? " on" : ""}`, title }, letter);
  return h("span", { class: "tabs" },
    mark("d" + (d && d.kind !== "standard" ? " part" : ""), !!d, "D",
      d ? `Designer pack: ${plural(d.models, "model")}${d.kind === "standard" ? "" : " (chibi or doll only)"}` : "No designer pack"),
    mark("s", !!s.nets.stadium, "S", s.nets.stadium ? "Net of ours from Pokémon Stadium 2" : "No net from Stadium 2"),
    mark("x", !!s.nets.xd, "X", s.nets.xd ? "Net of ours from Pokémon XD" : "No net from XD"));
}

function tile(s) {
  const net = ours(s);
  return h("a", { class: "tile" + (net ? " built" : ""), href: `/species/${s.dex}`, id: `t${s.dex}`, "data-link": true },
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
    h("td", {}, net ? SOURCES[net.source].name.replace("Pokémon ", "") : "–"),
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

  const counts = h("div", { class: "counts", role: "group", "aria-label": "Show" }, STATES.map(([key, label, fn]) =>
    h("button", { type: "button", class: "count c-" + key, "aria-pressed": String(f.state === key),
      onclick: () => setFilters({ state: f.state === key ? "all" : key }) },
      h("b", {}, inGens.filter(fn).length), h("span", {}, label))));

  // one mark per species in dex order: where in the dex the nets and packs are
  const ribbon = h("div", { class: "ribbon", role: "img",
    "aria-label": `${inGens.filter((s) => ours(s)).length} of ${inGens.length} species have a net of ours` },
    inGens.map((s) => h("i", {
      class: (ours(s) ? "o" : "") + (s.designer ? " d" : ""), title: `${pad3(s.dex)} ${s.name}`,
      onclick: () => { const t = document.getElementById(`t${s.dex}`); if (t) { t.scrollIntoView({ block: "center" }); t.focus(); } },
    })));

  const legend = h("p", { class: "legend" },
    h("span", {}, `${shown.length} of ${inGens.length} shown.`),
    h("span", {}, h("i", { class: "tab d on" }, "D"), "designer pack in the archive"),
    h("span", {}, h("i", { class: "tab d part on" }, "D"), "chibi or doll only"),
    h("span", {}, h("i", { class: "tab s on" }, "S"), "our net from Stadium 2"),
    h("span", {}, h("i", { class: "tab x on" }, "X"), "our net from XD"),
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

  const extra = data.xd_models.length ? h("section", { class: "xd" },
    h("h2", {}, "Read from the XD disc, not unfolded"),
    h("div", { class: "xdrow" }, data.xd_models.map((m) => h("figure", {},
      m.idle ? h("img", { src: m.idle, alt: `${m.archive} idle animation`, loading: "lazy" }) : null,
      h("figcaption", {}, h("b", {}, m.archive), ` ${fmt(m.triangles)} triangles, idle of ${fmt(m.frames)} frames. `,
        m.poses_page ? h("a", { href: m.poses_page }, "Every animation") : null))))) : null;

  view.replaceChildren(h("section", { class: "cover" },
    h("div", { class: "controls" }, search, gens, views), counts, ribbon, legend, body, extra));
  document.title = "Net coverage";
  crumbs.replaceChildren();
  if (hadFocus) { const q = document.getElementById("q"); q.focus(); q.setSelectionRange(caret, caret); }
  for (const dex of cover.fresh) document.getElementById(`t${dex}`)?.classList.add("fresh");
  cover.fresh.clear();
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

// ---- one species

const species = { dex: null, json: "" };
const FILE_LABELS = [
  ["pdf", "Net with fold lines", "PDF"],
  ["lineless", "Net without fold lines", "PDF"],
  ["shiny", "Shiny, with fold lines", "PDF"],
  ["shiny_lineless", "Shiny, without fold lines", "PDF"],
  ["pdo", "Pepakura file", "PDO"],
  ["instructions", "Building instructions", "text"],
];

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

function netSection(sp, net) {
  const f = net.files;
  const source = SOURCES[net.source] || SOURCES.stadium;
  const title = net.source === "artwork" ? "Generated from the artwork" : `From ${net.game}`;
  const facts = [];
  if (net.failed) facts.push(["Not generated", net.failed]);
  if (isNum(net.triangles)) facts.push(["Triangles", fmt(net.triangles)]);
  if (isNum(net.pieces)) facts.push(["Pieces", fmt(net.pieces)]);
  if (isNum(net.pages)) facts.push(["Pages", fmt(net.pages)]);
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

  const downloads = FILE_LABELS.filter(([k]) => f[k]).map(([k, label, kind]) =>
    h("a", { class: "file", href: f[k], target: k === "pdo" ? null : "_blank", rel: "noopener",
      download: k === "pdo" ? `${pad3(sp.dex)}_${sp.name.toLowerCase()}.pdo` : null }, h("span", {}, label), h("small", {}, kind)));
  if (net.poses_page) downloads.push(h("a", { class: "file", href: net.poses_page, target: "_blank", rel: "noopener" },
    h("span", {}, "Every animation, frame by frame"), h("small", {}, "page")));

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
      if (e.target.open && !pre.textContent) pre.textContent = await (await fetch(f.instructions)).text();
    } }, h("summary", {}, "Read the building instructions here"), h("pre", {})) : null;

  const theirs = sp.designer_net && net.designer_model;
  return h("section", { class: `net src-${net.source}`, id: net.source },
    h("header", {}, h("i", { class: `tab ${net.source[0]} on` }, source.letter), h("h2", {}, title),
      net.updated ? h("span", { class: "when" }, `made ${ago(net.updated)}`) : null),
    h("div", { class: "stage" },
      f.viewer ? h("div", { class: "viewer" }, h("iframe", { src: f.viewer, title: `${sp.name} in 3D`, loading: "lazy" }),
        h("a", { href: f.viewer, target: "_blank", rel: "noopener" }, "Open the 3D viewer in its own tab")) : h("p", { class: "empty" }, net.failed ? "No model was made." : "No 3D viewer yet for this net."),
      h("div", { class: "side" },
        h("dl", { class: "facts" }, facts.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
        downloads.length ? h("div", { class: "files" }, downloads) : null)),
    instructions,
    pictures.length ? h("div", { class: "pictures" }, pictures) : null,
    Object.keys(net.metrics).length ? h("div", { class: "against" },
      h("div", {}, h("h3", {}, net.designer_model ? `Against the designer's ${nice(net.designer_model.title)}` : "Measures of this net"), metricsTable(net, sp.keys)),
      theirs && sp.designer_net.viewer ? h("div", { class: "viewer" },
        h("iframe", { src: sp.designer_net.viewer, title: "The designer's model in 3D", loading: "lazy" }),
        h("span", {}, "The designer's model, unfolded the designer's way")) : null) : null);
}

function drawSpecies(sp) {
  const link = (n, cls, label) => n ? h("a", { class: "step " + cls, href: `/species/${n.dex}`, "data-link": true, title: label },
    h("small", {}, pad3(n.dex)), n.name) : h("span", { class: "step " + cls });
  const has = Object.fromEntries(sp.nets.map((n) => [n.source, n]));
  const pseudo = { designer: sp.designer_models.length ? { kind: sp.designer_models.some((m) => m.kind === "standard") ? "standard" : "other", models: sp.designer_models.length } : null, nets: has };
  const head = h("header", { class: "who" },
    sp.sprite ? h("img", { src: sp.sprite, alt: "", width: 96, height: 96 }) : null,
    h("div", {}, h("p", { class: "no" }, `No. ${pad3(sp.dex)}`), h("h1", {}, sp.name),
      h("p", { class: "types" }, [sp.gen ? `Generation ${sp.gen}` : null, ...sp.types].filter(Boolean).join(", "))),
    tabs(pseudo),
    h("span", { class: "grow" }),
    link(sp.previous, "prev", "Previous species (left arrow)"), link(sp.next, "next", "Next species (right arrow)"));

  const sections = sp.nets.map((n) => netSection(sp, n));
  if (!sp.nets.some((n) => n.source !== "artwork")) {
    sections.unshift(h("section", { class: "net none" }, h("h2", {}, "No net of ours yet"),
      h("p", {}, "Make one from a game you own, then this page fills in by itself:"),
      h("pre", {}, sp.dex <= 251
        ? `uv run python -I scripts/batch_generate.py rom . --dex ${sp.dex} --rom stadium2.z64 --blender blender`
        : `uv run python -I scripts/batch_generate.py rom . --dex ${sp.dex} --disc XD.iso --name pkx_NAME --blender blender`)));
  }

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
      : h("p", {}, "The archive has no Paperpokés model of this species, so a net of ours is the only one."),
    sp.designer_net && (sp.designer_net.pdf || sp.designer_net.page1) ? h("p", { class: "theirs" }, "The designer's net as measured here: ",
      sp.designer_net.pdf ? h("a", { href: sp.designer_net.pdf, target: "_blank", rel: "noopener" }, "its pages") : null,
      sp.designer_net.pdf && sp.designer_net.instructions ? ", " : null,
      sp.designer_net.instructions ? h("a", { href: sp.designer_net.instructions, target: "_blank", rel: "noopener" }, "the build order found for it") : null, ".") : null);

  view.replaceChildren(h("article", { class: "species" }, head, sections, packs));
  document.title = `${sp.name} – net coverage`;
  crumbs.replaceChildren(h("a", { href: "/" + (sessionStorage.getItem("coverQuery") || ""), "data-link": true }, "Coverage"), h("span", {}, `${pad3(sp.dex)} ${sp.name}`));
}

async function loadSpecies(dex, fromEvent) {
  let sp;
  try {
    sp = await getJSON(`/api/species/${dex}`);
  } catch (e) {
    view.replaceChildren(h("p", { class: "empty" }, `There is no species number ${dex} here. `, h("a", { href: "/", "data-link": true }, "Back to coverage")));
    crumbs.replaceChildren(h("a", { href: "/", "data-link": true }, "Coverage"));
    return;
  }
  const json = JSON.stringify({ ...sp, version: 0 });
  if (fromEvent && species.dex === dex && json === species.json) return;
  const y = window.scrollY;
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
    if (!fromEvent) view.replaceChildren(h("p", { class: "empty" }, "The server did not answer. Is serve.py still running?"));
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
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/" && !typing) {
    e.preventDefault();
    if (current().species) go("/" + (sessionStorage.getItem("coverQuery") || ""));
    setTimeout(() => document.getElementById("q")?.focus(), 50);
  } else if (typing) {
    return;
  } else if (e.key === "j" || e.key === "J") {
    toggleJobs();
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
async function loadJobs() {
  let list;
  try { list = (await getJSON("/api/logs")).logs; } catch (e) { return; }
  const running = list.filter((l) => l.running).length;
  jobsToggle.classList.toggle("running", running > 0);
  jobsToggle.textContent = running ? `Jobs, ${running} running` : "Jobs";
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
    if (!first) { render(true); loadJobs(); } // came back after the server was away
    first = false;
  });
  es.addEventListener("change", (e) => render(true, JSON.parse(e.data).changed));
  es.addEventListener("logs", () => loadJobs());
  es.onerror = () => { liveMark.textContent = "reconnecting"; liveMark.className = "live off"; };
}

let wide = true;
try { wide = localStorage.getItem("jobs") !== "0" && window.innerWidth >= 1180; } catch (e) {}
render().then(() => { toggleJobs(wide); listen(); });
setInterval(loadJobs, 20000); // "running" and the ages go stale without it
