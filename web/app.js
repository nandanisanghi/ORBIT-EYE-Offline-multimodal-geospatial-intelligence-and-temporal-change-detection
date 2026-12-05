/* ORBIT-EYE analyst workspace — dependency-free, works fully offline. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, opts = {}) => {
  const r = await fetch(path, opts.body && !(opts.body instanceof FormData)
    ? { ...opts, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) } : opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const fmt = (n, d = 0) => Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const ll = (lat, lon) => `${Number(lat).toFixed(5)}°N, ${Number(lon).toFixed(5)}°E`;
const CAT = {
  new_construction: ["New construction", "#ff3c3c"], road_expansion: ["Road / linear expansion", "#ffaa00"],
  water_contraction: ["Water contraction", "#00dcff"], water_expansion: ["Water expansion / flooding", "#3c5aff"],
  vegetation_clearing: ["Vegetation clearing", "#beff00"], demolition: ["Demolition", "#ff00c8"],
};
const REASON_COLORS = ["#ffffff", "#825ac8", "#ff8c00", "#ffdc00", "#c8c800", "#00c8a0", "#7878ff", "#50dc50", "#a0a0a0", "#ff50a0"];
const state = { sys: null, scenes: [], scene: null, mode: "rgb", run: null, layer: "changes", reviewFilter: "review" };

/* ---------------------------------------------------------------- nav */
$$("#nav button").forEach((b) => b.onclick = () => show(b.dataset.view));
async function show(view) {
  await state.ready;
  $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
  ({ archive: initArchive, change: initChange, review: loadReview, discovery: loadClusters,
     evaluation: loadEval, provenance: loadProv })[view]?.();
}
const modal = (html) => { $("#modalBody").innerHTML = html; $("#modal").classList.remove("hidden"); };
$("#modalClose").onclick = () => $("#modal").classList.add("hidden");
$("#modal").onclick = (e) => { if (e.target.id === "modal") $("#modal").classList.add("hidden"); };

async function boot() {
  try {
    $("#sysStatus").textContent = "loading archive index…";
    state.sys = await api("/api/system");
    const c = state.sys.counts;
    $("#sysStatus").textContent = `${c.scenes} scenes · ${fmt(c.tiles)} tiles · ${fmt(state.sys.indexed_area_km2, 0)} km² indexed · ${c.changes} change objects · v${state.sys.version}`;
    state.scenes = await api("/api/scenes");
    for (const a of state.sys.aois) $("#fAoi").insertAdjacentHTML("beforeend", `<option value="${esc(a.id)}">${esc(a.name)}</option>`);
    refreshReviewCount();
  } catch (e) { $("#sysStatus").textContent = "backend unavailable: " + e.message; }
}
async function refreshReviewCount() {
  const r = await api("/api/changes?status=review&review_status=pending");
  $("#reviewCount").textContent = r.length || "";
}

/* -------------------------------------------------------------- search */
const EXAMPLES = [
  "Find newly constructed buildings near rivers", "Show locations where roads have expanded",
  "Identify where water bodies have contracted over the last six months", "Flooding since June 2026",
  "When did the new construction near the river first become visible?", "Cleared forest",
  "Dense forest near a lake, cloud-free", "Urban areas next to the river",
  "Show changes between April 2026 and July 2026", "Settlements within 3 km of 25.36, 83.30",
];
EXAMPLES.forEach((t) => {
  const c = document.createElement("span"); c.className = "chip"; c.textContent = t;
  c.onclick = () => { $("#q").value = t; runSearch(); }; $("#examples").append(c);
});
$("#qGo").onclick = runSearch;
$("#q").onkeydown = (e) => { if (e.key === "Enter") runSearch(); };
$("#qImg").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  $("#parsed").innerHTML = `<span class="pill">image query: ${esc(f.name)}</span> visual similarity over RGB descriptors`;
  const r = await api("/api/search/upload", { method: "POST", body: fd });
  renderTiles(r.results);
};
async function runSearch() {
  const query = $("#q").value.trim(); if (!query) return;
  $("#results").innerHTML = `<p class="muted">Searching…</p>`;
  try {
    const r = await api("/api/search/text", { method: "POST", body: {
      query, k: 30, aoi: $("#fAoi").value || null, date_from: $("#fFrom").value || null,
      date_to: $("#fTo").value || null, max_cloud: $("#fClear").checked ? 0.1 : null } });
    const ex = r.query.explain.length ? r.query.explain : ["no recognised concepts — try words like buildings, river, road, water, forest, new, expanded, contracted"];
    $("#parsed").innerHTML = `Understood as: ${ex.map((x) => `<span class="pill">${esc(x)}</span>`).join("")}
      <span>${r.total} matches · ${r.latency_ms} ms</span>`;
    renderResults(r.results);
  } catch (e) { $("#results").innerHTML = `<p class="badv">${esc(e.message)}</p>`; }
}
function renderResults(items) {
  if (!items.length) { $("#results").innerHTML = `<p class="muted">No matching locations in the archive.</p>`; return; }
  $("#results").innerHTML = items.map((r) => {
    const t = r.tile, ch = r.changes?.[0];
    const img = ch ? `/api/changes/${encodeURIComponent(ch.id)}/chip.png?which=mask&size=230` : `/api/tiles/${t.id}/image.png?size=230`;
    const matched = Object.entries(r.matched).map(([k, v]) => `${esc(k.replace(/_/g, " "))} ${Math.round(v * 100)}%`).join(" · ");
    const tl = ch?.timeline ? `<div class="kv">earliest visible: <b>${esc(ch.timeline.earliest_visible || "n/a")}</b> ${ch.timeline.window ? "(" + esc(ch.timeline.window) + ")" : ""}</div>` : "";
    return `<div class="card"><img loading="lazy" src="${img}" alt="">
      <div class="body"><div class="t"><span>${ch ? esc(CAT[ch.category][0]) : "Tile " + t.trow + "/" + t.tcol}</span><span>${Math.round(r.score * 100)}%</span></div>
      <div class="bar"><i style="width:${r.score * 100}%"></i></div>
      <div class="kv">${esc(t.aoi)} · <b>${esc(t.date)}</b> · ${ll(t.lat, t.lon)}</div>
      ${ch ? `<div class="kv"><span class="badge st-${ch.status}">${ch.status}</span> conf ${Math.round(ch.confidence * 100)}% · ${fmt(ch.area_m2)} m² · ${esc(ch.date_a)} → ${esc(ch.date_b)}</div>` : ""}
      ${tl}<div class="kv" style="margin-top:4px">${matched}</div>
      <div class="acts">${ch ? `<button onclick="openChange('${esc(ch.id)}')">Evidence</button>` : ""}
        <button onclick="similar(${t.id})">Similar sites</button><button onclick="openTile(${t.id})">Details</button></div></div></div>`;
  }).join("");
}
function renderTiles(items, src) {
  $("#results").innerHTML = (src ? `<div class="card"><img src="/api/tiles/${src.id}/image.png?size=230"><div class="body"><b>Query tile</b><div class="kv">${esc(src.aoi)} · ${esc(src.date)}</div></div></div>` : "") +
    items.map((r) => `<div class="card"><img loading="lazy" src="/api/tiles/${r.tile.id}/image.png?size=230" alt="">
      <div class="body"><div class="t"><span>${esc(r.tile.aoi)} · ${esc(r.tile.date)}</span><span>${(r.score * 100).toFixed(0)}%</span></div>
      <div class="bar"><i style="width:${Math.max(0, r.score) * 100}%"></i></div><div class="kv">${ll(r.tile.lat, r.tile.lon)}</div>
      <div class="acts"><button onclick="similar(${r.tile.id})">Similar</button><button onclick="openTile(${r.tile.id})">Details</button></div></div></div>`).join("");
}
async function similar(id) {
  show("search");
  const r = await api(`/api/search/similar/${id}?k=29`);
  $("#parsed").innerHTML = `<span class="pill">visually similar to tile #${id}</span> other locations only · ${r.latency_ms} ms · backend ${esc(r.backend)}`;
  renderTiles(r.results, r.source);
}
async function openTile(id) {
  const t = await api(`/api/tiles/${id}`);
  const c = Object.entries(t.concepts).sort((a, b) => b[1] - a[1]);
  modal(`<h2>Tile #${t.id} — ${esc(t.scene_id)}</h2><div class="mgrid">
    <div class="chips3" style="grid-template-columns:1fr 1fr">
      <figure><img src="/api/tiles/${id}/image.png?size=300"><figcaption>true colour</figcaption></figure>
      <figure><img src="/api/tiles/${id}/image.png?size=300&mode=false"><figcaption>false colour (NIR)</figcaption></figure>
      <figure><img src="/api/tiles/${id}/image.png?size=300&mode=class"><figcaption>land cover</figcaption></figure></div>
    <div><div class="metric"><span>Acquisition</span><b>${esc(t.date)}</b></div><div class="metric"><span>Centre</span><b>${ll(t.lat, t.lon)}</b></div>
    <div class="metric"><span>Pixel window</span><b>r${t.r0} c${t.c0} (${t.size}px)</b></div>
    <h3>Concept scores</h3>${c.map(([k, v]) => `<div class="metric"><span>${esc(k.replace(/_/g, " "))}</span><b>${Math.round(v * 100)}%</b></div>`).join("")}
    <div class="acts"><button class="primary" onclick="similar(${t.id});$('#modal').classList.add('hidden')">Find similar sites</button></div></div></div>`);
}

/* ------------------------------------------------------------- archive */
let archiveReady = false;
async function initArchive() {
  if (archiveReady) return; archiveReady = true;
  let html = "", aoi = null;
  for (const s of state.scenes) {
    if (s.aoi !== aoi) { aoi = s.aoi; html += `<div class="aoi-h">${esc(aoi)}</div>`; }
    html += `<div class="scene-item" data-id="${esc(s.id)}"><b>${esc(s.date)}</b> <small>${esc(s.sensor)} · ${esc(s.crs_name)}<br>
      cloud ${s.cloud_pct}% · shadow ${s.shadow_pct}% · reg (${s.reg_dy.toFixed(2)}, ${s.reg_dx.toFixed(2)}) px</small></div>`;
  }
  $("#sceneList").innerHTML = html;
  $$(".scene-item").forEach((el) => el.onclick = () => selectScene(el.dataset.id));
  $$("#sceneMode button").forEach((b) => b.onclick = () => { state.mode = b.dataset.m; $$("#sceneMode button").forEach((x) => x.classList.toggle("on", x === b)); drawScene(); });
  $("#gridToggle").onchange = drawGrid;
  if (state.scenes[0]) selectScene(state.scenes[0].id);
}
function selectScene(id) {
  state.scene = state.scenes.find((s) => s.id === id);
  $$(".scene-item").forEach((el) => el.classList.toggle("on", el.dataset.id === id));
  $("#sceneTitle").textContent = `${id} — ${state.scene.rows}×${state.scene.cols} px @ ${state.scene.res} m`;
  drawScene();
}
function drawScene() {
  const s = state.scene; if (!s) return;
  $("#sceneImg").src = `/api/scenes/${encodeURIComponent(s.id)}/image.png?mode=${state.mode}&size=768`;
  $("#sceneImg").onload = drawGrid;
  const leg = { class: [["water", "#286ec8"], ["vegetation", "#3c9646"], ["bare soil", "#bea06e"], ["built-up", "#dc4646"], ["cloud", "#ebebf0"], ["shadow", "#463c6e"]],
    qa: [["cloud mask", "#ffffff"], ["shadow mask", "#7800c8"]], ndvi: [["low NDVI", "#e05030"], ["high NDVI", "#20d040"]] }[state.mode] || [];
  $("#sceneLegend").innerHTML = leg.map(([n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join("");
}
function drawGrid() {
  const cv = $("#sceneGrid"), img = $("#sceneImg"), s = state.scene;
  cv.width = img.clientWidth; cv.height = img.clientHeight;
  const g = cv.getContext("2d"); g.clearRect(0, 0, cv.width, cv.height);
  if (!$("#gridToggle").checked) return;
  const T = state.sys.settings.tile_px, k = cv.width / s.cols;
  g.strokeStyle = "rgba(63,182,255,.25)";
  for (let x = 0; x <= s.cols; x += T) { g.beginPath(); g.moveTo(x * k, 0); g.lineTo(x * k, cv.height); g.stroke(); }
  for (let y = 0; y <= s.rows; y += T) { g.beginPath(); g.moveTo(0, y * k); g.lineTo(cv.width, y * k); g.stroke(); }
}
function pxToLonLat(s, r, c) { // approximate (linear within scene bounds) for display
  const [w, so, e, n] = s.bounds_lonlat; return [w + (e - w) * c / s.cols, n - (n - so) * r / s.rows];
}
$("#sceneGrid").onmousemove = (e) => {
  const s = state.scene; if (!s) return; const k = s.cols / e.target.clientWidth;
  const [lon, lat] = pxToLonLat(s, e.offsetY * k, e.offsetX * k);
  $("#coord").textContent = `${lat.toFixed(5)}, ${lon.toFixed(5)}  (r${Math.floor(e.offsetY * k)}, c${Math.floor(e.offsetX * k)})`;
};
$("#sceneGrid").onclick = async (e) => {
  const s = state.scene, T = state.sys.settings.tile_px, k = s.cols / e.target.clientWidth;
  const tr = Math.floor(e.offsetY * k / T), tc = Math.floor(e.offsetX * k / T);
  const tid = await findTile(s.id, tr, tc);
  if (!tid) return;
  const t = await api(`/api/tiles/${tid}`);
  const c = Object.entries(t.concepts).sort((a, b) => b[1] - a[1]).slice(0, 8);
  $("#tilePanel").innerHTML = `<h3>Tile ${tr}/${tc}</h3><img src="/api/tiles/${tid}/image.png?size=270" style="width:100%;border-radius:6px">
    <div class="kv">${ll(t.lat, t.lon)}</div>${c.map(([k2, v]) => `<div class="metric"><span>${esc(k2.replace(/_/g, " "))}</span><b>${Math.round(v * 100)}%</b></div>`).join("")}
    <div class="acts"><button class="primary" onclick="similar(${tid})">Find similar sites</button><button onclick="openTile(${tid})">Details</button></div>`;
};
const tileCache = {};
async function findTile(sceneId, tr, tc) {
  if (!tileCache[sceneId]) tileCache[sceneId] = await api(`/api/scene-tiles/${encodeURIComponent(sceneId)}`).catch(() => null);
  const m = tileCache[sceneId]; return m ? m[`${tr},${tc}`] : null;
}

/* -------------------------------------------------------------- change */
let changeReady = false;
async function initChange() {
  if (changeReady) return; changeReady = true;
  $("#cAoi").innerHTML = state.sys.aois.map((a) => `<option value="${esc(a.id)}">${esc(a.id)}</option>`).join("");
  $("#cAoi").onchange = fillPairs; fillPairs();
  $("#cRun").onclick = runChange;
  $$("#cLayer button").forEach((b) => b.onclick = () => { state.layer = b.dataset.l; $$("#cLayer button").forEach((x) => x.classList.toggle("on", x === b)); drawRun(); });
  $("#cSwipe").oninput = (e) => $("#cClip").style.clipPath = `inset(0 0 0 ${e.target.value}%)`;
  const runs = await api(`/api/change/runs?aoi=${$("#cAoi").value}`);
  if (runs.length) loadRun(runs[0].id);
}
function fillPairs() {
  const sc = state.scenes.filter((s) => s.aoi === $("#cAoi").value);
  const opts = sc.map((s) => `<option value="${esc(s.id)}">${esc(s.date)} (cloud ${s.cloud_pct}%)</option>`).join("");
  $("#cA").innerHTML = opts; $("#cB").innerHTML = opts;
  $("#cA").selectedIndex = 0; $("#cB").selectedIndex = Math.min(1, sc.length - 1);
}
async function runChange() {
  $("#cMsg").textContent = "analysing… (registration → masking → normalisation → detection → suppression)";
  try {
    const r = await api("/api/change/run", { method: "POST", body: { scene_a: $("#cA").value, scene_b: $("#cB").value } });
    $("#cMsg").textContent = `done · ${r.stats.runtime_s}s`; showRun(r); refreshReviewCount();
  } catch (e) { $("#cMsg").textContent = e.message; }
}
async function loadRun(id) { showRun(await api(`/api/change/runs/${encodeURIComponent(id)}`)); }
function showRun(r) {
  state.run = r;
  $("#cA").value = r.scene_a; $("#cB").value = r.scene_b;
  $("#cTagA").textContent = "before · " + r.date_a; $("#cTagB").textContent = "after · " + r.date_b;
  drawRun();
  const st = r.stats, f = st.funnel_px, total = Math.max(1, st.naive_changed_px);
  const kept = f.retained_reported + f.retained_review;
  const rows = Object.entries(r.reason_labels).map(([k, lab], i) => [lab, f[k], REASON_COLORS[i]])
    .concat([["Retained: reported", f.retained_reported, "#3ddc97"], ["Retained: needs review", f.retained_review, "#ffb020"]]);
  $("#funnel").innerHTML = `<div class="bigstat"><div><b>${fmt(st.naive_changed_px)}</b><span>px flagged by naive differencing</span></div>
    <div><b class="good">${(100 * (1 - kept / total)).toFixed(1)}%</b><span>explained away as false alarms</span></div>
    <div><b>${st.objects.reported}/${st.objects.review}</b><span>objects reported / review</span></div></div>
    <div class="funnel">${rows.map(([lab, v, col]) => `<div class="row"><span>${esc(lab)}</span><div><i style="width:${100 * v / total}%;background:${col}"></i></div><span class="num">${fmt(v)}</span></div>`).join("")}</div>
    <p class="muted" style="font-size:12px">Registration shift ${esc(JSON.stringify(r.provenance.steps[0].shift_px))} px · threshold ${st.threshold} · clear ${(100 * st.clear_fraction).toFixed(1)}% · ${st.runtime_s}s</p>`;
  const objs = r.objects.filter((o) => o.status !== "suppressed").concat(r.objects.filter((o) => o.status === "suppressed"));
  $("#cObjects").innerHTML = objs.length ? objs.map((o) => `<div class="obj" onclick="openChange('${esc(o.id)}')">
      <span class="sw" style="background:${CAT[o.category][1]}"></span>
      <span><b>${esc(CAT[o.category][0])}</b><br><span class="muted">${fmt(o.area_m2)} m² · ${ll(o.lat, o.lon)}${o.near_water_m < 400 ? " · near water" : ""}</span></span>
      <span><span class="badge st-${o.status}">${o.status}</span><br><span class="muted">${Math.round(o.confidence * 100)}%</span></span></div>`).join("")
    : `<p class="muted">No change objects survived verification.</p>`;
}
function drawRun() {
  const r = state.run; if (!r) return; const id = encodeURIComponent(r.id);
  const l = state.layer;
  if (l === "class_a" || l === "class_b") {
    $("#cImgA").src = `/api/change/runs/${id}/overlay.png?layer=class_a`; $("#cImgB").src = `/api/change/runs/${id}/overlay.png?layer=class_b`;
  } else {
    $("#cImgA").src = `/api/change/runs/${id}/overlay.png?layer=none&base=before`;
    $("#cImgB").src = `/api/change/runs/${id}/overlay.png?layer=${l}&base=after`;
  }
  let leg = [];
  if (l === "changes") leg = Object.values(CAT).map(([n, c]) => [n, c]).concat([["solid = reported, faint = review", "transparent"]]);
  if (l === "suppressed") leg = Object.values(r.reason_labels).map((n, i) => [n, REASON_COLORS[i]]);
  if (l === "naive") leg = [["naive |Δ| above threshold (what a simple tool would report)", "#ff0050"]];
  if (l.startsWith("class")) leg = [["water", "#286ec8"], ["vegetation", "#3c9646"], ["bare", "#bea06e"], ["built-up", "#dc4646"], ["cloud", "#ebebf0"], ["shadow", "#463c6e"]];
  $("#cLegend").innerHTML = leg.map(([n, c]) => `<span><i style="background:${c}"></i>${esc(n)}</span>`).join("");
}

/* -------------------------------------------------- change evidence modal */
async function openChange(id) {
  const [c, tl] = await Promise.all([api(`/api/changes/${encodeURIComponent(id)}`), api(`/api/changes/${encodeURIComponent(id)}/timeline`)]);
  const m = c.metrics, eid = encodeURIComponent(id);
  modal(`<h2><span style="color:${CAT[c.category][1]}">■</span> ${esc(c.category_label)} <span class="badge st-${c.status}">${c.status}</span>
      <small class="muted">${esc(c.id)}</small></h2>
    <div class="chips3"><figure><img src="/api/changes/${eid}/chip.png?which=before&size=300"><figcaption>before · ${esc(c.date_a)}</figcaption></figure>
      <figure><img src="/api/changes/${eid}/chip.png?which=after&size=300"><figcaption>after · ${esc(c.date_b)}</figcaption></figure>
      <figure><img src="/api/changes/${eid}/chip.png?which=mask&size=300"><figcaption>change mask</figcaption></figure></div>
    <h3>Temporal look-back — earliest visible: <span style="color:var(--bad)">${esc(tl.earliest_visible || "n/a")}</span> ${tl.window ? "· occurred " + esc(tl.window) : ""}</h3>
    <div class="timeline">${tl.timeline.map((e) => `<div class="${e.state} ${e.date === tl.earliest_visible ? "first" : ""}">${esc(e.date)}<br>${e.state.replace("_", " ")}</div>`).join("")}</div>
    <div class="mgrid"><div><h3>Location & evidence</h3>
      ${[["Centroid", ll(c.lat, c.lon)], ["Area", fmt(c.area_m2) + " m²"], ["Distance to water", fmt(c.near_water_m) + " m"],
         ["Transition", `${m.from_class} → ${m.to_class}`], ["Confidence", Math.round(c.confidence * 100) + "%"],
         ["Change magnitude / threshold", `${m.magnitude} / ${m.threshold}`], ["ΔNDVI / ΔNDWI / ΔNDBI", `${m.d_ndvi} / ${m.d_ndwi} / ${m.d_ndbi}`],
         ["Evidence: magnitude · area · spectral · quality", `${m.s_magnitude} · ${m.s_area} · ${m.s_spectral} · ${m.s_quality}`],
         ["Registration confidence", m.registration_conf], ["Feedback reliability", m.feedback_reliability]]
        .map(([k, v]) => `<div class="metric"><span>${k}</span><b>${esc(v)}</b></div>`).join("")}
      ${c.reasons.length ? `<div class="reasons">⚠ ${c.reasons.map(esc).join("<br>⚠ ")}</div>` : ""}</div>
      <div><h3>Analyst decision</h3>
        <textarea id="mNote" class="note" rows="3" placeholder="note (optional)"></textarea>
        <div class="acts"><button class="primary" onclick="decide('${esc(id)}','confirmed',true)">Confirm</button>
          <button onclick="decide('${esc(id)}','rejected',true)">Reject (false alarm)</button><button onclick="decide('${esc(id)}','uncertain',true)">Uncertain</button></div>
        <div style="margin-top:8px">${c.reviews.map((r) => `<div class="kv"><b class="rv-${r.decision}">${r.decision}</b> by ${esc(r.analyst)} · ${esc(r.created_at)} ${r.note ? "— " + esc(r.note) : ""}</div>`).join("") || '<span class="muted">No decisions yet.</span>'}</div>
        <h3>Processing history</h3><div class="steps">${c.run.provenance.steps.map((s) => `<div class="step"><b>${esc(s.step)}</b> <code>${esc(JSON.stringify(Object.fromEntries(Object.entries(s).filter(([k]) => k !== "step"))))}</code></div>`).join("")}</div>
      </div></div>`);
}
async function decide(id, decision, fromModal) {
  const note = fromModal ? $("#mNote")?.value : $(`#note-${CSS.escape(id)}`)?.value;
  await api(`/api/changes/${encodeURIComponent(id)}/review`, { method: "POST", body: { decision, note: note || "", analyst: $("#analyst").value || "analyst" } });
  if (fromModal) openChange(id); else loadReview();
  refreshReviewCount();
}

/* -------------------------------------------------------------- review */
$$("#rFilter button").forEach((b) => b.onclick = () => { state.reviewFilter = b.dataset.s; $$("#rFilter button").forEach((x) => x.classList.toggle("on", x === b)); loadReview(); });
async function loadReview() {
  const items = await api(`/api/changes?limit=60${state.reviewFilter ? "&status=" + state.reviewFilter : ""}`);
  $("#rInfo").textContent = `${items.length} items · decisions recalibrate category confidence for future runs`;
  $("#rList").innerHTML = items.map((c) => {
    const eid = encodeURIComponent(c.id);
    return `<div class="rcard"><div class="t" style="display:flex;justify-content:space-between"><b><span style="color:${CAT[c.category][1]}">■</span> ${esc(CAT[c.category][0])}</b>
      <span><span class="badge st-${c.status}">${c.status}</span> ${Math.round(c.confidence * 100)}%</span></div>
      <div class="kv">${esc(c.aoi)} · ${esc(c.date_a)} → ${esc(c.date_b)} · ${fmt(c.area_m2)} m² · ${ll(c.lat, c.lon)}</div>
      <div class="chips3" style="margin-top:8px"><figure><img loading="lazy" src="/api/changes/${eid}/chip.png?which=before&size=170"><figcaption>before</figcaption></figure>
      <figure><img loading="lazy" src="/api/changes/${eid}/chip.png?which=after&size=170"><figcaption>after</figcaption></figure>
      <figure><img loading="lazy" src="/api/changes/${eid}/chip.png?which=mask&size=170"><figcaption>mask</figcaption></figure></div>
      ${c.reasons.length ? `<div class="reasons">⚠ ${c.reasons.map(esc).join(" · ")}</div>` : ""}
      <input class="note" id="note-${esc(c.id)}" placeholder="note (optional)">
      <div class="acts"><button class="primary" onclick="decide('${esc(c.id)}','confirmed')">Confirm</button><button onclick="decide('${esc(c.id)}','rejected')">Reject</button>
        <button onclick="decide('${esc(c.id)}','uncertain')">Uncertain</button><button onclick="openChange('${esc(c.id)}')">Full evidence</button>
        <span class="rv-${c.review_status}" style="margin-left:auto">${c.review_status}</span></div></div>`;
  }).join("") || `<p class="muted">Queue is empty.</p>`;
}

/* ----------------------------------------------------------- discovery */
async function loadClusters() {
  $("#clusters").innerHTML = `<p class="muted">Clustering…</p>`;
  const r = await api("/api/discovery/clusters");
  $("#clusters").innerHTML = `<p class="muted">${esc(r.algorithm || "")} · ${r.clusters.length} clusters · ${r.noise_tiles} unclustered tiles</p>` +
    r.clusters.map((c) => `<div class="cluster panel"><b>Cluster ${c.id}: ${esc(c.label)}</b> <span class="muted">${c.size} tiles · ${esc(c.aois.join(", "))}</span>
      <div class="ex" style="margin-top:8px">${c.examples.map((t) => `<img loading="lazy" title="${esc(t.aoi + " " + t.date)}" src="/api/tiles/${t.id}/image.png?size=120" onclick="similar(${t.id})">`).join("")}</div></div>`).join("");
}

/* ---------------------------------------------------------- evaluation */
async function loadEval() {
  let e;
  try { e = await api("/api/evaluation"); } catch (err) { $("#evalBody").innerHTML = `<p class="muted">${esc(err.message)}</p>`; return; }
  const pct = (v) => v == null ? "–" : (100 * v).toFixed(1) + "%";
  const cd = e.change_detection, fa = e.false_alarm_suppression, rt = e.retrieval;
  $("#evalBody").innerHTML = `<h2>Reproducible benchmark <small class="muted">${esc(e.generated_at)} · ${esc(e.dataset)}</small></h2>
    <div class="kpis">
      <div class="kpi"><b>${pct(cd.object_level.f1)}</b><span>change detection F1 (objects)</span></div>
      <div class="kpi"><b>${pct(cd.pixel_level.iou)}</b><span>change IoU (pixels)</span></div>
      <div class="kpi"><b class="good">${pct(fa.false_alarm_reduction)}</b><span>false-alarm pixels removed vs naive differencing</span></div>
      <div class="kpi"><b>${fa.no_change_pair.false_objects_reported}</b><span>reported objects on the no-change pair</span></div>
      <div class="kpi"><b>${rt.text.mean.map != null ? rt.text.mean.map.toFixed(3) : "–"}</b><span>text retrieval mAP</span></div>
      <div class="kpi"><b>${e.registration.mean_abs_error_px.toFixed(2)} px</b><span>co-registration error</span></div>
      <div class="kpi"><b>${e.performance.text_query_ms.p50} ms</b><span>median text-query latency</span></div>
    </div>
    <h3>Change detection by run</h3><table><tr><th>Run</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">IoU</th><th class="num">Obj TP/FP/FN</th><th class="num">Naive FP px</th><th class="num">ORBIT-EYE FP px</th></tr>
    ${cd.runs.map((r) => `<tr><td>${esc(r.run)}</td><td class="num">${pct(r.precision)}</td><td class="num">${pct(r.recall)}</td><td class="num">${pct(r.f1)}</td><td class="num">${pct(r.iou)}</td>
      <td class="num">${r.obj_tp}/${r.obj_fp}/${r.obj_fn}</td><td class="num badv">${fmt(r.naive_fp_px)}</td><td class="num good">${fmt(r.fp_px)}</td></tr>`).join("")}</table>
    <h3>Per-category object recall</h3><table><tr><th>Category</th><th class="num">GT objects</th><th class="num">Detected</th><th class="num">Recall</th></tr>
    ${Object.entries(cd.per_category).map(([k, v]) => `<tr><td>${esc(CAT[k]?.[0] || k)}</td><td class="num">${v.gt}</td><td class="num">${v.hit}</td><td class="num">${pct(v.recall)}</td></tr>`).join("")}</table>
    <h3>Natural-language retrieval</h3><table><tr><th>Query</th><th class="num">P@5</th><th class="num">P@10</th><th class="num">R@10</th><th class="num">AP</th><th class="num">#relevant</th></tr>
    ${rt.text.queries.map((q) => `<tr><td>${esc(q.query)}</td><td class="num">${pct(q.p_at_5)}</td><td class="num">${pct(q.p_at_10)}</td><td class="num">${pct(q.r_at_10)}</td><td class="num">${q.ap.toFixed(3)}</td><td class="num">${q.relevant}</td></tr>`).join("")}</table>
    <h3>Image similarity</h3><p>Recall@10 ${pct(rt.image.recall_at_10)} · Precision@10 ${pct(rt.image.precision_at_10)} over ${rt.image.queries} query tiles (relevance = same dominant ground-truth land-cover mix).</p>
    <h3>Quality masking</h3><table><tr><th></th><th class="num">Precision</th><th class="num">Recall</th></tr>
      <tr><td>Cloud</td><td class="num">${pct(e.qa_masks.cloud.precision)}</td><td class="num">${pct(e.qa_masks.cloud.recall)}</td></tr>
      <tr><td>Cloud shadow</td><td class="num">${pct(e.qa_masks.shadow.precision)}</td><td class="num">${pct(e.qa_masks.shadow.recall)}</td></tr></table>
    <h3>Deployment footprint</h3><pre class="log">${esc(JSON.stringify(e.performance, null, 2))}</pre>`;
}

/* ---------------------------------------------------------- provenance */
let provReady = false;
async function loadProv() {
  const s = await api("/api/system");
  $("#sysInfo").innerHTML = [["Mode", s.mode], ["Version", s.version], ["Python", s.python], ["Vector backend", s.vector_backend],
    ...Object.entries(s.optional_backends).map(([k, v]) => ["Optional: " + k, v]), ...Object.entries(s.counts).map(([k, v]) => ["Count: " + k, v])]
    .map(([k, v]) => `<div class="metric"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  if (!provReady) {
    provReady = true;
    $("#provScene").innerHTML = state.scenes.map((x) => `<option>${esc(x.id)}</option>`).join("");
    $("#provScene").onchange = showProv; $("#verifyBtn").onclick = verify; $("#ingestBtn").onclick = ingest;
  }
  showProv();
  const a = await api("/api/audit?limit=150");
  $("#auditLog").innerHTML = a.map((x) => `<div><b>${esc(x.action)}</b> ${esc(x.target)}<br><small>${esc(x.ts)} · ${esc(x.actor)}</small></div>`).join("");
}
async function showProv() {
  const s = await api(`/api/scenes/${encodeURIComponent($("#provScene").value)}`);
  $("#provSteps").innerHTML = `<div class="metric"><span>Source file</span><b>${esc(s.path)}</b></div><div class="metric"><span>SHA-256</span><b style="font-size:11px">${esc(s.sha256)}</b></div>
    <div class="metric"><span>Acquired / ingested</span><b>${esc(s.date)} / ${esc(s.ingested_at)}</b></div><div class="metric"><span>Software</span><b>${esc(s.provenance.software)}</b></div>
    <div class="steps">${s.provenance.steps.map((st) => `<div class="step"><b>${esc(st.step)}</b> <code>${esc(JSON.stringify(Object.fromEntries(Object.entries(st).filter(([k]) => k !== "step"))))}</code></div>`).join("")}</div>`;
}
async function verify() {
  const r = await api(`/api/scenes/${encodeURIComponent($("#provScene").value)}/verify`);
  $("#verifyMsg").innerHTML = r.intact ? `<span class="good">✓ original imagery intact</span>` : `<span class="badv">✗ hash mismatch</span>`;
}
async function ingest() {
  $("#ingestLog").classList.remove("hidden"); $("#ingestLog").textContent = "ingesting…";
  const r = await api("/api/ingest", { method: "POST" });
  $("#ingestLog").textContent = r.log.join("\n") || `nothing new (${r.skipped_existing} already indexed)`;
  state.scenes = await api("/api/scenes"); archiveReady = false;
}

state.ready = boot();
