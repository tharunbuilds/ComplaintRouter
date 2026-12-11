(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n.toLocaleString("en-US");
  const pct = (x, d = 1) => (x == null ? "–" : (x * 100).toFixed(d) + "%");
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NS = "http://www.w3.org/2000/svg";
  const day = (d) => new Date(d * 864e5).toISOString().slice(0, 10);
  const S = { R: null, mid: null, t: 0.8, k: 300, timer: null, cache: {}, raf: 0 };

  fetch("data/results.json").then((r) => r.json()).then(init).catch((e) => {
    document.querySelector("main").innerHTML = '<section class="card"><h3>Could not load data/results.json</h3><p class="sub">Open this folder through a web server (for example <code>make serve</code>), not as a file. ' + esc(String(e)) + "</p></section>";
  });

  function model(id) {
    if (S.cache[id]) return S.cache[id];
    const c = S.R.complaints, m = c.models[id];
    const ok = new Uint8Array(c.label.length), conf = new Float64Array(c.label.length);
    for (let i = 0; i < ok.length; i++) { ok[i] = m.pred[i] === c.label[i] ? 1 : 0; conf[i] = m.conf[i]; }
    return (S.cache[id] = { ok, conf, pred: m.pred, P: Stats.prepare(conf, ok), top3: m.top3 || null });
  }

  function init(R) {
    S.R = R; S.mid = R.meta.default_model;
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get("m") && R.models[h.get("m")] && R.models[h.get("m")].status === "measured") S.mid = h.get("m");
    if (h.get("t") && +h.get("t") >= 0.7 && +h.get("t") <= 0.95) S.t = +h.get("t");
    const nav = $("models");
    Object.entries(R.models).forEach(([id, m]) => {
      const b = document.createElement("button"); b.dataset.id = id; b.type = "button";
      const ok = m.status === "measured";
      b.innerHTML = esc(m.name.replace("TF-IDF + ", "TF-IDF · ")) + (ok ? "" : ' <span class="tag">not run</span>');
      if (!ok) { b.disabled = true; b.title = "Not run: no Gemini API key was used. See README, “Optional Gemini runs”."; }
      b.onclick = () => { S.mid = id; renderAll(); };
      nav.appendChild(b);
    });
    $("thr").value = S.t;
    $("thr").addEventListener("input", (e) => { S.t = +e.target.value; schedule(); });
    $("replay").onclick = replay;
    $("insp").addEventListener("click", (e) => { if (e.target.classList.contains("x")) $("insp").hidden = true; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("insp").hidden = true; });
    renderAll();
  }

  function schedule() { if (!S.raf) S.raf = requestAnimationFrame(() => { S.raf = 0; renderAll(); }); }

  function renderAll() {
    const M = model(S.mid), st = Stats.at(M.P, S.t), base = Stats.at(M.P, 0);
    document.querySelectorAll("#models button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === S.mid));
    $("thr-out").textContent = S.t.toFixed(2);
    $("thr").style.setProperty("--p", ((S.t - 0.7) / 0.25 * 100).toFixed(1) + "%");
    $("k-cov").textContent = pct(st.coverage);
    $("k-cov-s").textContent = fmt(st.auto) + " of " + fmt(st.n) + " complaints";
    $("k-acc").textContent = pct(st.accuracy);
    $("k-acc-s").textContent = "vs " + pct(base.accuracy) + " if everything is auto-routed";
    $("k-rev").textContent = fmt(st.review);
    $("k-rev-s").textContent = pct(1 - st.coverage, 0) + " of volume, " + pct(st.review ? st.reviewWrong / st.review : 0, 0) + " of it differs from the form";
    $("k-saved").textContent = fmt(st.reviewWrong);
    $("k-saved-s").textContent = "of " + fmt(base.autoWrong) + " mismatches now go to a person";
    const w = (x) => (x / st.n * 100).toFixed(2) + "%";
    $("lb-ok").style.width = w(st.autoCorrect); $("lb-bad").style.width = w(st.autoWrong); $("lb-rev").style.width = w(st.review);
    drawCurve(M, st); drawCalib(); drawTable(); drawQueue(M); drawErrors(M);
    history.replaceState(null, "", "#t=" + S.t.toFixed(2) + "&m=" + S.mid);
  }

  function el(name, attrs, parent, text) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e); return e;
  }

  function drawCurve(M, st) {
    const svg = $("curve"); svg.innerHTML = "";
    const L = 48, Rr = 16, T = 14, B = 42, W = 520, H = 330, iw = W - L - Rr, ih = H - T - B;
    const pts = []; for (let i = 0; i <= 99; i++) { const s = Stats.at(M.P, i / 100); if (s.accuracy != null) pts.push(s); }
    const lo = Math.max(0.5, Math.floor(Math.min(...pts.map((p) => p.accuracy)) * 20) / 20);
    const X = (v) => L + v * iw, Y = (v) => T + (1 - (v - lo) / (1 - lo)) * ih;
    for (let v = lo; v <= 1.0001; v += 0.05) { el("line", { x1: L, x2: W - Rr, y1: Y(v), y2: Y(v), stroke: "#e6ebf1" }, svg); el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#5a6b7d" }, svg, Math.round(v * 100) + "%"); }
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => el("text", { x: X(v), y: H - 22, "text-anchor": "middle", "font-size": 11, fill: "#5a6b7d" }, svg, Math.round(v * 100) + "%"));
    el("text", { x: L + iw / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: "#0b1b2b" }, svg, "Automation coverage (share auto-routed)");
    const yl = el("text", { transform: "rotate(-90)", x: -(T + ih / 2), y: 13, "text-anchor": "middle", "font-size": 12, fill: "#0b1b2b" }, svg, "Accuracy on auto-routed");
    const path = (a) => a.map((p, i) => (i ? "L" : "M") + X(p.coverage).toFixed(1) + " " + Y(p.accuracy).toFixed(1)).join("");
    const base = pts[0];
    el("line", { x1: L, x2: W - Rr, y1: Y(base.accuracy), y2: Y(base.accuracy), stroke: "#8a97a5", "stroke-dasharray": "4 4" }, svg);
    el("text", { x: W - Rr - 4, y: Y(base.accuracy) - 6, "text-anchor": "end", "font-size": 11, fill: "#5a6b7d" }, svg, "no gating: " + pct(base.accuracy));
    el("path", { d: path(pts), fill: "none", stroke: "#b8c4d0", "stroke-width": 2 }, svg);
    const band = pts.filter((p) => p.t >= 0.695 && p.t <= 0.955);
    el("path", { d: path(band), fill: "none", stroke: "#0f2742", "stroke-width": 4, "stroke-linecap": "round" }, svg);
    [0.7, 0.95].forEach((t) => { const p = Stats.at(M.P, t); el("circle", { cx: X(p.coverage), cy: Y(p.accuracy), r: 4, fill: "#fff", stroke: "#0f2742", "stroke-width": 2 }, svg);
      el("text", { x: X(p.coverage), y: Y(p.accuracy) + 20, "text-anchor": "middle", "font-size": 11, fill: "#0f2742" }, svg, "t=" + t.toFixed(2)); });
    if (st.accuracy != null) {
      const cx = X(st.coverage), cy = Y(st.accuracy);
      el("line", { x1: cx, x2: cx, y1: cy, y2: T + ih, stroke: "#0e9f8e", "stroke-dasharray": "3 3" }, svg);
      el("circle", { cx, cy, r: 9, fill: "#0e9f8e", opacity: 0.2 }, svg); el("circle", { cx, cy, r: 6, fill: "#0e9f8e", stroke: "#fff", "stroke-width": 2 }, svg);
      const lab = pct(st.coverage, 0) + " covered · " + pct(st.accuracy), tw = 150, tx = Math.min(Math.max(cx - tw / 2, L), W - Rr - tw);
      el("rect", { x: tx, y: Math.max(cy - 34, T), width: tw, height: 22, rx: 6, fill: "#0f2742" }, svg);
      el("text", { x: tx + tw / 2, y: Math.max(cy - 34, T) + 15, "text-anchor": "middle", "font-size": 12, fill: "#fff", "font-weight": 600 }, svg, lab);
    }
  }

  function drawCalib() {
    const m = S.R.models[S.mid], svg = $("calib"); svg.innerHTML = "";
    const L = 44, T = 12, W = 360, H = 300, iw = W - L - 14, ih = H - T - 44, X = (v) => L + v * iw, Y = (v) => T + (1 - v) * ih;
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => { el("line", { x1: L, x2: L + iw, y1: Y(v), y2: Y(v), stroke: "#e6ebf1" }, svg); el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#5a6b7d" }, svg, Math.round(v * 100) + "%"); el("text", { x: X(v), y: H - 26, "text-anchor": "middle", "font-size": 11, fill: "#5a6b7d" }, svg, Math.round(v * 100) + "%"); });
    el("text", { x: L + iw / 2, y: H - 8, "text-anchor": "middle", "font-size": 12, fill: "#0b1b2b" }, svg, "Stated confidence");
    el("text", { transform: "rotate(-90)", x: -(T + ih / 2), y: 12, "text-anchor": "middle", "font-size": 12, fill: "#0b1b2b" }, svg, "Actual accuracy");
    el("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "#8a97a5", "stroke-dasharray": "4 4" }, svg);
    const series = [["reliability_raw", "#8a97a5", false, "before"], ["reliability_cal", "#0e9f8e", true, "after"]];
    series.forEach(([k, col, fill]) => { const b = m[k]; el("path", { d: b.map((p, i) => (i ? "L" : "M") + X(p.conf) + " " + Y(p.acc)).join(""), fill: "none", stroke: col, "stroke-width": 1.5, opacity: 0.7 }, svg);
      b.forEach((p) => { const c = el("circle", { cx: X(p.conf), cy: Y(p.acc), r: 3 + Math.sqrt(p.n) / 9, fill: fill ? col : "#fff", "fill-opacity": fill ? 0.85 : 1, stroke: col, "stroke-width": 2 }, svg); el("title", {}, c, "confidence " + p.conf + " → accuracy " + p.acc + " (n=" + p.n + ")"); }); });
    el("circle", { cx: L + 8, cy: T + 10, r: 5, fill: "#fff", stroke: "#8a97a5", "stroke-width": 2 }, svg); el("text", { x: L + 20, y: T + 14, "font-size": 11.5, fill: "#0b1b2b" }, svg, "raw scores");
    el("circle", { cx: L + 100, cy: T + 10, r: 5, fill: "#0e9f8e" }, svg); el("text", { x: L + 112, y: T + 14, "font-size": 11.5, fill: "#0b1b2b" }, svg, "after temperature scaling");
    $("cal-sub").textContent = "Expected calibration error " + m.ece_raw.toFixed(3) + " raw → " + m.ece_cal.toFixed(3) + " after scaling (T = " + m.temperature + "). Points on the dashed diagonal mean “80% confident” is right 80% of the time. Circle size shows how many complaints fall in the bin.";
  }

  function drawTable() {
    const rows = Object.entries(S.R.models).map(([id, m]) => {
      if (m.status !== "measured") return '<tr class="nr"><td>' + esc(m.name) + '</td><td colspan="7" style="text-align:left"><span class="nr-pill">not run</span> needs a Gemini API key; no numbers are estimated</td></tr>';
      const st = Stats.at(model(id).P, S.t);
      return '<tr class="' + (id === S.mid ? "on" : "") + '" data-id="' + id + '" style="cursor:pointer"><td>' + esc(m.name) + "</td><td>" + pct(m.accuracy) + "</td><td>" + m.macro_f1.toFixed(3) + "</td><td>" + m.ece_cal.toFixed(3) + "</td><td>" + pct(st.coverage) + "</td><td>" + pct(st.accuracy) + "</td><td>" + m.latency_ms + " ms</td><td>$" + m.cost_per_1k_usd.toFixed(2) + "</td></tr>";
    }).join("");
    $("cmp").innerHTML = "<thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>ECE</th><th>Coverage @t</th><th>Acc. @t</th><th>Latency</th><th>Cost / 1k</th></tr></thead><tbody>" + rows + "</tbody>";
    $("cmp").querySelectorAll("tr[data-id]").forEach((r) => (r.onclick = () => { S.mid = r.dataset.id; renderAll(); }));
  }

  function item(i, M, auto) {
    const c = S.R.complaints, cls = S.R.meta.classes, wrong = !M.ok[i];
    const li = document.createElement("li"), b = document.createElement("button"); b.type = "button";
    b.innerHTML = '<span class="dt">' + day(c.day[i]).slice(5) + '</span><span class="chip">' + (auto ? "→ " : "guess ") + esc(cls[M.pred[i]]) + (auto && wrong ? ' <s>form: ' + esc(cls[c.label[i]]) + "</s>" : "") + '</span><span class="pct ' + (auto && wrong ? "bad" : "") + '">' + Math.round(M.conf[i] * 100) + "%</span>";
    b.onclick = () => inspect(i); li.appendChild(b); return li;
  }

  function drawQueue(M) {
    const A = $("q-auto"), V = $("q-rev"); A.innerHTML = V.innerHTML = "";
    let na = 0, nv = 0, shownA = 0, shownV = 0; const fa = document.createDocumentFragment(), fv = document.createDocumentFragment();
    for (let i = S.k - 1; i >= 0; i--) {
      const auto = M.conf[i] >= S.t; if (auto) na++; else nv++;
      if (auto && shownA < 60) { fa.appendChild(item(i, M, true)); shownA++; } else if (!auto && shownV < 60) { fv.appendChild(item(i, M, false)); shownV++; }
    }
    A.appendChild(fa); V.appendChild(fv); $("q-auto-n").textContent = fmt(na); $("q-rev-n").textContent = fmt(nv);
    $("q-prog").textContent = fmt(S.k) + " / " + fmt(M.ok.length) + " complaints";
    $("replay").textContent = S.timer ? "❚❚ Pause" : S.k >= M.ok.length ? "↻ Replay" : "▶ Replay";
  }

  function replay() {
    const n = S.R.complaints.label.length;
    if (S.timer) { clearInterval(S.timer); S.timer = null; return drawQueue(model(S.mid)); }
    if (S.k >= n) S.k = 0;
    S.timer = setInterval(() => { S.k = Math.min(n, S.k + 30); if (S.k >= n) { clearInterval(S.timer); S.timer = null; } drawQueue(model(S.mid)); }, 50);
    drawQueue(model(S.mid));
  }

  function drawErrors(M) {
    const c = S.R.complaints, cls = S.R.meta.classes, n = c.label.length, wrong = [];
    for (let i = 0; i < n; i++) if (!M.ok[i]) wrong.push(i);
    const hc = wrong.filter((i) => M.conf[i] >= 0.9).sort((a, b) => M.conf[b] - M.conf[a]).slice(0, 12);
    $("hc").innerHTML = ""; hc.forEach((i) => { const li = document.createElement("li"), b = document.createElement("button"); b.type = "button";
      b.innerHTML = '<span><span class="t">' + esc(c.text[i].slice(0, 110)) + '…</span><span class="m">form: ' + esc(cls[c.label[i]]) + " → model: " + esc(cls[M.pred[i]]) + " · " + day(c.day[i]) + '</span></span><span class="pct bad">' + Math.round(M.conf[i] * 100) + "%</span>";
      b.onclick = () => inspect(i); li.appendChild(b); $("hc").appendChild(li); });
    const total = wrong.filter((i) => M.conf[i] >= 0.9).length;
    if (!hc.length) $("hc").innerHTML = '<li class="m">No mistakes at 90%+ confidence.</li>';
    else $("hc").insertAdjacentHTML("beforeend", '<li class="m" style="padding:8px 4px;color:#5a6b7d;font-size:12px">' + fmt(total) + " mistakes at 90%+ confidence out of " + fmt(wrong.length) + " in total. Showing the 12 most confident.</li>");
    const pairs = {}; wrong.forEach((i) => { const k = c.label[i] + ">" + M.pred[i]; pairs[k] = (pairs[k] || 0) + 1; });
    const top = Object.entries(pairs).sort((a, b) => b[1] - a[1]).slice(0, 7), mx = top[0] ? top[0][1] : 1;
    $("pairs").innerHTML = top.map(([k, v]) => { const [a, b] = k.split(">"); return '<li><div style="padding:9px 4px;display:grid;grid-template-columns:1fr auto;gap:2px 10px"><span class="t">' + esc(cls[a]) + " → " + esc(cls[b]) + '</span><span class="pct">' + v + '</span><span class="bar" style="grid-column:1/3"><i style="width:' + (v / mx * 100) + '%"></i></span></div></li>'; }).join("");
  }

  function inspect(i) {
    const c = S.R.complaints, cls = S.R.meta.classes, M = model(S.mid), auto = M.conf[i] >= S.t, wrong = !M.ok[i];
    const badge = auto ? (wrong ? '<span class="badge bad">Auto-routed · differs from the form</span>' : '<span class="badge ok">Auto-routed · matches the form</span>') : '<span class="badge rev">Sent to human review</span>';
    let bars = "";
    const t3 = M.top3 && M.top3[i]; if (t3) t3.forEach(([k, p]) => (bars += '<div class="pb' + (k === c.label[i] ? " truth" : "") + '"><span>' + esc(cls[k]) + '</span><span class="bar"><i style="width:' + p * 100 + '%"></i></span><span>' + Math.round(p * 100) + "%</span></div>"));
    $("insp").innerHTML = '<button class="x" aria-label="Close">✕</button><h3>Complaint ' + esc(c.id[i]) + "</h3><p class=\"sub\">" + day(c.day[i]) + " · threshold " + S.t.toFixed(2) + "</p>" + badge +
      '<p class="txt">' + esc(c.text[i]) + (c.text[i].length >= 600 ? "…" : "") + '</p><div class="sub" style="margin-bottom:4px">Consumer picked <b style="color:#0b1b2b">' + esc(cls[c.label[i]]) + "</b>. Model chose <b style=\"color:#0b1b2b\">" + esc(cls[M.pred[i]]) + "</b> at " + Math.round(M.conf[i] * 100) + "% confidence.</div>" +
      (bars ? '<div style="margin-top:10px;font-size:12px;color:#5a6b7d">Top three (navy bar = the consumer’s pick)</div>' + bars : "");
    $("insp").hidden = false; $("insp").querySelector(".x").focus();
  }
})();
