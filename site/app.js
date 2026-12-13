(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n.toLocaleString("en-US");
  const pct = (x, d = 1) => (x == null ? "–" : (Math.round(x * 100 * 10 ** d + 1e-6) / 10 ** d).toFixed(d) + "%");
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const day = (d) => new Date(d * 864e5).toISOString().slice(0, 10);
  const SHORT = { "tfidf-lr": "Logistic regression", "tfidf-svm": "Linear SVM", "laya": "Laya", "laya_ft": "Laya fine-tuned", "openai": "OpenAI" };
  const MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  const short = (d) => { const x = new Date(d * 864e5); return MON[x.getUTCMonth()] + " " + x.getUTCDate() + " ’" + String(x.getUTCFullYear()).slice(2); };
  const S = { R: null, mid: null, t: 0.8, k: 0, timer: null, cache: {}, raf: 0 };

  fetch("data/results.json").then((r) => r.json()).then(init).catch((e) => {
    document.querySelector("main").innerHTML = '<section class="card"><h3>Could not load the results</h3><p class="sub">' + (location.protocol === "file:" ? "Open this folder through a web server (for example <code>make serve</code>), not as a file." : "Check your connection and reload the page.") + ' <button class="btn" onclick="location.reload()">Reload</button></p></section>';
  });

  // Stored results from pipeline/drift.py: the same models on much newer complaints. The card stays hidden without them.
  fetch("data/drift.json").then((r) => r.json()).then((d) => {
    const n = (x) => x.toLocaleString("en-US"), mon = new Date(d.received[0] + "T00:00:00Z").toLocaleString("en-US", { month: "long", year: "numeric", timeZone: "UTC" });
    const ids = Object.keys(d.models), cell = (m, k) => '<td><span class="was">' + pct(m.then[k]) + " →</span> <b>" + pct(m.now[k]) + "</b></td>";
    $("drift-sub").textContent = "The 2023 models, not retrained, on " + n(d.n) + " complaints from " + mon + ". Each cell shows the 2023 test, then " + mon + ", at a fixed cut of " + d.threshold.toFixed(2) + " (the slider doesn't change it)." + (d.models.laya_ft ? " The fine-tuned Laya starts from a model pretrained elsewhere, on data we can't date." : "");
    $("drift-t").innerHTML = "<thead><tr><th></th>" + ids.map((id) => "<th>" + esc(SHORT[id] || id) + "</th>").join("") + "</tr></thead><tbody>" +
      [["accuracy", "Right on all"], ["coverage", "Sorted automatically"], ["accuracy_auto", "Right on those"]].map(([k, name]) => "<tr><td>" + name + "</td>" + ids.map((id) => cell(d.models[id], k)).join("") + "</tr>").join("") + "</tbody>";
    const lr = d.models["tfidf-lr"], drop = (m, k) => ((Math.round(m.then[k] * 1000) - Math.round(m.now[k] * 1000)) / 10).toFixed(1);
    const share = d.text_by_queue.map(([seen, all]) => (seen / all) * 100), rest = share.slice(1);
    $("drift-note").innerHTML = "<b>Three years on, logistic regression agrees with the consumer " + drop(lr, "accuracy") + " points less often and sorts " + drop(lr, "coverage") + " points fewer complaints automatically.</b> " +
      "Text was published for only " + share[0].toFixed(2) + "% of credit reporting complaints (" + Math.round(Math.min(...rest)) + "% to " + Math.round(Math.max(...rest)) + "% for other queues). Without that queue, accuracy falls " + drop(lr.no_credit_reporting, "accuracy") + " points. Both years are weighted to the product mix of the 2023 test set.";
    $("drift").hidden = false;
  }).catch(() => {});

  function model(id) {
    if (S.cache[id]) return S.cache[id];
    const c = S.R.complaints, m = c.models[id];
    const ok = new Uint8Array(c.label.length), conf = new Float64Array(c.label.length);
    for (let i = 0; i < ok.length; i++) { ok[i] = m.pred[i] === c.label[i] ? 1 : 0; conf[i] = m.conf[i]; }
    const ord = Array.from(ok.keys()).sort((x, y) => conf[y] - conf[x]); const okS = Uint8Array.from(ord, (i) => ok[i]);
    return (S.cache[id] = { okS, ok, conf, pred: m.pred, P: Stats.prepare(conf, ok), top3: m.top3 || null });
  }

  // Zero-shot Laya stays in the table as the "before" figure but has no tab; models that were not run are not shown.
  const hasTab = (id) => id !== "laya" && !!S.R.models[id] && S.R.models[id].status === "measured";

  function init(R) {
    S.R = R; S.mid = R.meta.default_model;
    const t = R.meta.split, all = t.train[2] + t.calib[2] + t.test[2];
    const facts = { n: fmt(R.meta.n), trainEnd: t.train[1], dataEnd: t.test[1], trainShare: pct(t.train[2] / all, 0), calibShare: pct(t.calib[2] / all, 0), testShare: pct(t.test[2] / all, 0), rawShare: pct(R.meta.raw_credit_reporting_share, 0), cap: fmt(R.meta.cap_per_class) };
    document.querySelectorAll("[data-f]").forEach((e) => (e.textContent = facts[e.dataset.f]));
    const h = new URLSearchParams(location.hash.slice(1));
    if (hasTab(h.get("m"))) S.mid = h.get("m");
    if (h.get("t") && +h.get("t") >= 0.7 && +h.get("t") <= 0.95) S.t = Math.round(h.get("t") * 100) / 100;
    const nav = $("models");
    Object.keys(R.models).filter(hasTab).forEach((id) => {
      const b = document.createElement("button"); b.dataset.id = id; b.type = "button";
      b.textContent = SHORT[id] || R.models[id].name;
      b.onclick = () => { S.mid = id; renderAll(); };
      nav.appendChild(b);
    });
    $("thr").value = S.t; $("thr").disabled = false; $("loading").hidden = true;
    const sync = (v) => ["thr", "thr2", "thr3"].forEach((id) => ($(id).value = v));
    const setT = (v) => { S.t = +v; sync(v); schedule(); };
    $("thr").addEventListener("input", (e) => setT(e.target.value));
    $("thr2").addEventListener("input", (e) => setT(e.target.value));
    $("thr3").addEventListener("input", (e) => setT(e.target.value));
    sync(S.t);
    let dockOff = false; // hiding the bar lasts until the main slider is back on screen
    const dockSync = () => { const past = $("thr").getBoundingClientRect().top < 0; if (!past) dockOff = false; $("dock").hidden = !past || dockOff; };
    addEventListener("scroll", dockSync, { passive: true }); addEventListener("resize", dockSync);
    $("dock").querySelector(".dock-x").onclick = () => { dockOff = true; $("dock").hidden = true; };
    $("replay").onclick = replay;
    $("scrim").onclick = closeInsp;
    $("insp").addEventListener("click", (e) => { if (e.target.classList.contains("x")) closeInsp(); });
    document.addEventListener("keydown", (e) => {
      if ($("insp").hidden) return;
      if (e.key === "Escape") return closeInsp();
      if (e.key === "Tab") { const f = [...$("insp").querySelectorAll("button,[href],input,select,textarea,[tabindex]")].filter((x) => !x.disabled); if (!f.length) return; const first = f[0], last = f[f.length - 1];
        if (!$("insp").contains(document.activeElement)) { e.preventDefault(); first.focus(); } else if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); } else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); } }
    });
    window.addEventListener("hashchange", () => { const q = new URLSearchParams(location.hash.slice(1)), t = Math.round(q.get("t") * 100) / 100, m = q.get("m");
      if (t >= 0.7 && t <= 0.95 && Math.abs(t - S.t) > 1e-9) { S.t = t; ["thr", "thr2", "thr3"].forEach((id) => ($(id).value = t)); }
      if (hasTab(m) && m !== S.mid) S.mid = m;
      renderAll(); });
    let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(renderAll, 120); });
    renderAll();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) new IntersectionObserver((es, o) => { if (es[0].isIntersecting) { o.disconnect(); if (!S.timer && !S.k) replay(); } }, { rootMargin: "0px 0px -50% 0px" }).observe($("cards").closest("section"));
  }

  function schedule() { if (!S.raf) S.raf = requestAnimationFrame(() => { S.raf = 0; renderAll(); }); }

  function renderAll() {
    const M = model(S.mid), st = Stats.at(M.P, S.t), base = Stats.at(M.P, 0);
    document.querySelectorAll("#models button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === S.mid));
    $("thr-out").textContent = S.t.toFixed(2); $("dock-thr").textContent = S.t.toFixed(2); $("dock-s").innerHTML = '<i class="l">' + pct(st.coverage, 0) + " sorted · " + pct(st.accuracy, 0) + ' right</i><i class="s">' + pct(st.coverage, 0) + " / " + pct(st.accuracy, 0) + "</i>";
    const fill = ((S.t - 0.7) / 0.25 * 100).toFixed(1) + "%"; ["thr", "thr2", "thr3"].forEach((id) => $(id).style.setProperty("--p", fill)); $("run-thr").textContent = S.t.toFixed(2);
    ["k-cov","k-acc"].forEach((id) => { const e = $(id); e.classList.remove("pop"); void e.offsetWidth; e.classList.add("pop"); });
    $("k-cov").textContent = pct(st.coverage);
    $("k-cov-s").textContent = fmt(st.auto) + " of " + fmt(st.n) + " complaints";
    $("k-acc").textContent = pct(st.accuracy);
    $("k-acc-s").textContent = "vs " + pct(base.accuracy) + " if everything is sorted automatically";
    const top = S.R.models[S.mid].reliability_cal.at(-1); // the 90-100% confidence bin
    $("trust").textContent = "When this model says it is at least 90% sure, it is right " + pct(top.acc, 0) + " of the time.";
    if (S.curI != null && !$("insp").hidden) inspect(S.curI, true);
    drawTable(); drawQueue(M); drawErrors(M);
    history.replaceState(null, "", "#t=" + S.t.toFixed(2) + "&m=" + S.mid);
  }

  function drawTable() {
    const rows = Object.entries(S.R.models).filter(([, m]) => m.status === "measured").map(([id, m]) => {
      const st = Stats.at(model(id).P, S.t), name = id === "laya" ? "Laya before fine-tuning" : SHORT[id] || m.name;
      return '<tr class="' + (id === S.mid ? "on" : "") + '"' + "><td>" + esc(name) + "</td><td>" + pct(st.coverage) + "</td><td>" + pct(st.accuracy) + "</td><td>" + pct(m.accuracy) + "</td></tr>";
    }).join("");
    $("cmp").innerHTML = "<thead><tr><th>Model</th><th>Sorted automatically</th><th>Right on those</th><th>Right on all</th></tr></thead><tbody>" + rows + "</tbody>";
  }

  function item(i, M, auto) {
    const c = S.R.complaints, cls = S.R.meta.classes, wrong = !M.ok[i];
    const li = document.createElement("li"), b = document.createElement("button"); b.type = "button";
    b.innerHTML = '<span class="dt">' + short(c.day[i]) + '</span><span class="chip">' + (auto ? "→ " : "guess ") + esc(cls[M.pred[i]]) + (auto && wrong ? ' <s>form: ' + esc(cls[c.label[i]]) + "</s>" : "") + '</span><span class="pct ' + (auto && wrong ? "bad" : "") + '">' + (Math.floor(M.conf[i] * 1000) / 10).toFixed(1) + "%</span>";
    b.onclick = () => inspect(i); li.appendChild(b); return li;
  }

  // The run: S.k complaints processed so far. Cards show the page holding the newest one.
  function drawRun(M) {
    const c = S.R.complaints, cls = S.R.meta.classes, n = M.ok.length, list = $("cards"), P = matchMedia("(max-width: 640px)").matches ? 6 : 12;
    const start = Math.max(0, Math.min(Math.floor(Math.max(0, S.k - 1) / P) * P, n - P));
    if (list.children.length !== P) { list.innerHTML = ""; for (let j = 0; j < P; j++) { const li = document.createElement("li"), b = document.createElement("button"); b.type = "button"; b.onclick = () => inspect(+b.dataset.i); li.appendChild(b); list.appendChild(li); } }
    [...list.children].forEach((li, j) => {
      const b = li.firstChild, i = start + j; li.hidden = i >= n; if (li.hidden) return;
      const done = i < S.k, state = done ? (M.conf[i] >= S.t ? "auto" : "rev") : "wait", key = S.mid + i + state + M.pred[i] + (i === S.k - 1);
      if (b.dataset.key === key) return;
      b.dataset.key = key; b.dataset.i = i; b.className = state + (i === S.k - 1 ? " cur" : "");
      b.innerHTML = '<span class="dt">' + short(c.day[i]) + '</span><span class="t">' + esc(c.text[i].length > 56 ? c.text[i].slice(0, 56).replace(/\s+\S*$/, "") + "…" : c.text[i]) + '</span><span class="v">' + (done ? esc(cls[M.pred[i]]) + " <b>" + cf(M.conf[i]) + "</b>" : "waiting") + "</span>";
    });
    const i = S.k - 1;
    if (i < 0) { $("now").innerHTML = '<p class="sub">Press Run to start sorting ' + fmt(n) + " complaints.</p>"; return; }
    const auto = M.conf[i] >= S.t, top = M.top3 ? M.top3[i] : [[M.pred[i], M.conf[i]]];
    $("now").innerHTML = '<p class="eyebrow">Complaint ' + esc(c.id[i]) + "</p>" + top.map(([k, p]) => { const v = k === M.pred[i] ? M.conf[i] : p; return '<div class="nb"><span>' + esc(cls[k]) + "</span><span>" + cf(v) + '</span><span class="bar"><i style="width:' + v * 100 + '%"></i><u style="left:' + S.t * 100 + '%"></u></span></div>'; }).join("") +
      '<p class="verdict ' + (auto ? "ok" : "rev") + '">' + (auto ? "Sorted automatically to " + esc(cls[M.pred[i]]) : "Sent to a person") + '</p><p class="sub">The line on each bar is your cut, ' + S.t.toFixed(2) + ".</p>";
  }

  function drawQueue(M) {
    drawRun(M);
    const A = $("q-auto"), V = $("q-rev"); A.innerHTML = V.innerHTML = "";
    let na = 0, nv = 0;
    for (let i = S.k - 1; i >= 0; i--) {
      if (M.conf[i] >= S.t) { if (na++ < 3) A.appendChild(item(i, M, true)); } else if (nv++ < 3) V.appendChild(item(i, M, false));
    }
    $("q-auto-n").textContent = fmt(na); $("q-rev-n").textContent = fmt(nv); $("q-prog").textContent = fmt(S.k) + " / " + fmt(M.ok.length);
    $("replay").textContent = S.timer ? "❚❚ Pause" : S.k >= M.ok.length ? "↻ Run again" : S.k ? "▶ Resume" : "▶ Run";
  }

  function pause() { clearInterval(S.timer); S.timer = null; }
  function replay() {
    const n = S.R.complaints.label.length;
    if (S.timer) { if (!S.k) return; pause(); return drawQueue(model(S.mid)); }
    if (S.k >= n) S.k = 0;
    // one at a time while you can follow it, then faster, so the whole set takes under a minute
    S.timer = setInterval(() => { S.k = Math.min(n, S.k + (S.k < 36 ? 1 : S.k < 200 ? 5 : 100)); if (S.k >= n) pause(); drawQueue(model(S.mid)); }, 300);
    drawQueue(model(S.mid));
  }

  function drawErrors(M) {
    const c = S.R.complaints, cls = S.R.meta.classes, n = c.label.length, wrong = [];
    for (let i = 0; i < n; i++) if (!M.ok[i]) wrong.push(i);
    const hc = wrong.filter((i) => M.conf[i] >= 0.9).sort((a, b) => M.conf[b] - M.conf[a]).slice(0, 4);
    $("hc").innerHTML = ""; hc.forEach((i) => { const li = document.createElement("li"), b = document.createElement("button"); b.type = "button";
      b.innerHTML = '<span><span class="t">' + esc(c.text[i].slice(0, 110).replace(/\s+\S*$/, "")) + '…</span><span class="m">form: ' + esc(cls[c.label[i]]) + " → model: " + esc(cls[M.pred[i]]) + " · " + day(c.day[i]) + '</span></span><span class="pct bad">' + cf(M.conf[i]) + "</span>";
      b.onclick = () => inspect(i); li.appendChild(b); $("hc").appendChild(li); });
    const total = wrong.filter((i) => M.conf[i] >= 0.9).length;
    if (!hc.length) $("hc").innerHTML = '<li class="m">No mistakes at 90%+ confidence.</li>';
    else $("hc").insertAdjacentHTML("beforeend", '<li class="m" style="padding:8px 4px;color:#53615d;font-size:12px">' + fmt(total) + " mistakes at 90%+ confidence out of " + fmt(wrong.length) + " in total. Showing the 4 most confident.</li>");
  }

  function closeInsp() { $("insp").hidden = $("scrim").hidden = true; S.curI = null; if (S.opener && document.contains(S.opener)) S.opener.focus(); }
  const cf = (x) => (Math.floor(x * 1000) / 10).toFixed(1) + "%";
  function inspect(i, quiet) {
    if (!quiet && S.timer) { pause(); drawQueue(model(S.mid)); }
    S.curI = i;
    const c = S.R.complaints, cls = S.R.meta.classes, M = model(S.mid), auto = M.conf[i] >= S.t, wrong = !M.ok[i];
    const badge = auto ? (wrong ? '<span class="badge bad">Sorted automatically · differs from the form</span>' : '<span class="badge ok">Sorted automatically · matches the form</span>') : '<span class="badge rev">Sent to human review</span>';
    let bars = "";
    const t3 = M.top3 && M.top3[i]; if (t3) t3.forEach(([k, p]) => (bars += '<div class="pb' + (k === c.label[i] ? " truth" : "") + '"><span>' + esc(cls[k]) + '</span><span class="bar"><i style="width:' + p * 100 + '%"></i></span><span>' + cf(k === M.pred[i] ? M.conf[i] : p).replace('%','') + "%</span></div>"));
    $("insp").innerHTML = '<button class="x" aria-label="Close">✕</button><h3>Complaint ' + esc(c.id[i]) + "</h3><p class=\"sub\">" + day(c.day[i]) + " · threshold " + S.t.toFixed(2) + "</p>" + badge +
      '<p class="txt">' + esc(c.text[i]) + (c.text[i].length >= 600 ? "… (first 600 characters)" : "") + '</p><div class="sub" style="margin-bottom:4px">Consumer picked <b style="color:#10181b">' + esc(cls[c.label[i]]) + "</b>. Model chose <b style=\"color:#10181b\">" + esc(cls[M.pred[i]]) + "</b> at " + cf(M.conf[i]).replace("%", "") + "% confidence.</div>" +
      (!bars ? '<div class="sub" style="margin-top:10px">Top three not stored for this model.</div>' : "") +
      (bars ? '<div style="margin-top:10px;font-size:12px;color:#53615d">Model\'s top three. ' + (t3.some(([k]) => k === c.label[i]) ? "The row marked \"form\" is the consumer\'s pick." : "The consumer\'s pick isn\'t one of them.") + "</div>" + bars : "");
    if (quiet) return;
    if (!S.opener || $("insp").hidden) S.opener = document.activeElement;
    $("insp").hidden = $("scrim").hidden = false; $("insp").querySelector(".x").focus();
  }
})();
