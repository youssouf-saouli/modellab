/* Advanced mode: the visitor's own CSV. The page only shows things; engine.py (in the worker) does the work. */
const LAB_MODELS = {
  linear: { n: ["Linear model", "Modèle linéaire"], sk: "Ridge / LogisticRegression", f: ["effects that add up: each extra m² adds about the same", "des effets qui s'additionnent : chaque m² ajoute à peu près autant"], d: ["few rows are enough", "peu de lignes suffisent"], p: ["fast, easy to explain, hard to fool", "rapide, facile à expliquer, difficile à tromper"], l: ["misses curves and combinations", "rate les courbes et les combinaisons"] },
  bayes: { n: ["Naive Bayes", "Bayes naïf"], sk: "GaussianNB", f: ["a quick first answer on categories", "une première réponse rapide sur des catégories"], d: ["very few rows", "très peu de lignes"], p: ["instant, good on small files", "instantané, bon sur les petits fichiers"], l: ["treats columns as if they were unrelated", "traite les colonnes comme si elles n'avaient aucun lien"] },
  neighbours: { n: ["Nearest neighbours", "Plus proches voisins"], sk: "KNeighbors", f: ["“show me similar cases”", "« montre-moi des cas proches »"], d: ["few columns, all meaningful", "peu de colonnes, toutes utiles"], p: ["no assumption, simple idea", "aucune hypothèse, idée simple"], l: ["weak with many columns, slow on big files", "faible avec beaucoup de colonnes, lent sur les gros fichiers"] },
  tree: { n: ["Decision tree", "Arbre de décision"], sk: "DecisionTree", f: ["rules you can read: if… then…", "des règles lisibles : si… alors…"], d: ["a few hundred rows", "quelques centaines de lignes"], p: ["you can follow each decision", "chaque décision se suit"], l: ["unstable: a few new rows can change it", "instable : quelques lignes de plus peuvent le changer"] },
  forest: { n: ["Random forest", "Forêt aléatoire"], sk: "RandomForest", f: ["most tables, with little tuning", "la plupart des tableaux, avec peu de réglages"], d: ["a few hundred rows", "quelques centaines de lignes"], p: ["solid, sees curves and combinations", "solide, voit les courbes et les combinaisons"], l: ["hard to explain, cannot go beyond the values seen", "difficile à expliquer, ne dépasse pas les valeurs vues"] },
  boosting: { n: ["Gradient boosting", "Gradient boosting"], sk: "HistGradientBoosting", f: ["the best score on larger tables", "le meilleur score sur les tableaux plus grands"], d: ["ideally 1,000 rows or more", "si possible 1 000 lignes ou plus"], p: ["often the most precise", "souvent le plus précis"], l: ["learns by heart on small files", "apprend par cœur sur les petits fichiers"] },
  baseline: { n: ["Simple answer", "Réponse simple"], sk: "Dummy" },
};
const LAB_OUT = [[["Image networks (digits, photos)", "Réseaux pour images (chiffres, photos)"], ["they need thousands of labelled images and a graphics card: see notebooks 05, 06 and 22", "il leur faut des milliers d'images étiquetées et une carte graphique : voir les notebooks 05, 06 et 22"]], [["SARIMA (air traffic)", "SARIMA (trafic aérien)"], ["the forecasts here use the models above on past values: see notebook 07 for SARIMA", "ici, les prévisions utilisent les modèles ci-dessus sur les valeurs passées : voir le notebook 07 pour SARIMA"]], [["Transformers and language models", "Transformers et modèles de langage"], ["too heavy for a browser tab: see notebooks 19 and 20", "trop lourds pour un onglet : voir les notebooks 19 et 20"]]];
const LAB_FILES = [["flat_rents.csv", "f1"], ["gym_members.csv", "f2"], ["messy_deliveries.csv", "f3"], ["cafe_visitors.csv", "f4"]];

const Lab = {
  s: null, worker: null, wait: {}, n: 0,
  fresh() { return { step: 1, model: "forest", off: new Set(), embed: true }; },

  /* ---------------- talking to Python ---------------- */
  async call(name, args = {}) {
    if (!this.worker) {
      const w = (this.worker = new Worker("lab/worker.js", { type: "module" }));
      w.onmessage = ({ data }) => { if (data.progress) return this.progress(data.progress); const f = this.wait[data.id]; delete this.wait[data.id]; if (f) f(data.answer); };
      w.onerror = (e) => { e.preventDefault(); Object.values(this.wait).forEach((f) => f({ error: "boot", info: { detail: e.message || "" } })); this.kill(); };
      if (this.raw && name !== "load") { const r = await this.send("load", { raw: this.raw, file: this.file }); if (r.error) return r; }
    }
    return this.send(name, args);
  },
  send(name, args) { return new Promise((ok) => { const id = ++this.n; this.wait[id] = ok; this.worker.postMessage({ id, name, args }); }); },
  kill() { if (this.worker) this.worker.terminate(); this.worker = null; this.wait = {}; },

  /* ---------------- page ---------------- */
  show(page) { this.page = page; if (!this.s) this.s = this.fresh(); this.draw(); if (this.waiting) { const w = this.waiting; this.waiting = null; this.open(w.name, w.blob); } },   // a file handed over by the simple mode
  relang() { this.draw(); if (this.s.result) this.s.stale = true; },
  redraw() { this.draw(); },
  nm(m) { return T2(LAB_MODELS[m].n); },
  err(r) { const i = r.info || {}; return `<div class="note warn" role="alert">${ic("warn")}<div><p>${esc(fill(t("e_" + r.error) || t("e_unexpected"), i))}</p>${i.detail ? `<p class="help">${t("e_detail")}: ${esc(i.detail)}</p>` : ""}${["boot", "memory", "unexpected"].includes(r.error) ? `<button class="btn" id="again">${t("lab_retry")}</button>` : ""}</div></div>`; },
  busy(text, cancel, plain) { return `<div class="box busy" role="status"><p class="wait"><span class="spin"></span><span id="busyT">${text}</span></p>${plain ? "" : `<div class="gauge"><i id="busyG" style="--w:3%"></i></div>`}${cancel ? `<button class="btn" id="cancel">${t("lab_cancel")}</button>` : ""}</div>`; },
  progress({ kind, a, b }) {
    const g = $("#busyG"), x = $("#busyT"); if (!g) return; if (kind === "boot") { g.style.setProperty("--w", [0, 5, 25, 80][a] + "%"); if (x) x.textContent = t("boot_" + a); return; } const N = this.s.look.models.length + 1;
    if (kind === "step") g.style.setProperty("--w", Math.max(3, Math.round((10 * a) / b)) + "%"); else { this.done = (this.done || 0) + 1; g.style.setProperty("--w", 10 + Math.round((85 * this.done) / N) + "%"); if (x && LAB_MODELS[a]) x.textContent = `${t("lab_training")} ${fill(t("lab_done_model"), { m: this.nm(a) })}`; }
  },
  draw() {
    const s = this.s; if (!this.page || App.where !== "lab") return; Charts.clear();
    this.page.innerHTML = `<div class="q-head"><h1 class="display-sm">${t("lab_t")}</h1><p class="lede">${t("lab_d")}</p><p class="note">${ic("lock")}<span>${t("lab_private")}</span></p></div>
      <section class="step" id="s1">${this.file1()}</section><section class="step" id="s2">${s.info && !s.busy1 ? this.ask2() : ""}</section><section class="step" id="s3">${s.look ? this.pick3() : ""}</section><section class="step" id="s4" aria-live="polite">${s.busy4 ? this.busy(t("lab_training"), true) : s.error4 ? this.err(s.error4) : s.result ? this.result4() : ""}</section><section class="step" id="s5">${s.result && !s.busy4 ? this.take5() : ""}</section>`;
    this.bind(); if (s.result && !s.busy4) this.chart();
  },
  jump(id) { const e = $(id); if (e) e.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" }); },

  file1() {
    const s = this.s;
    if (s.busy1) return `<h2>${t("lab_s1")}</h2>${this.busy(s.busy1)}`;
    if (s.info) return `<h2>${t("lab_s1")}</h2><div class="filebar"><b>${esc(s.info.file)}</b><span>${fill(t("lab_rows"), { n: s.info.rows.toLocaleString(lang), c: s.info.columns.length })}</span><button class="btn small" id="change">${t("lab_change")}</button></div>
      <div class="box tbl peek" tabindex="0" role="region" aria-label="${esc(s.info.file)}"><table><thead><tr>${s.info.columns.map((c) => `<th>${esc(c.name)}<small>${t("kind_" + c.kind)}</small></th>`).join("")}</tr></thead><tbody>${s.info.head.map((r) => `<tr>${r.map((v, i) => `<td>${v == null ? "<i>∅</i>" : esc(s.info.columns[i].kind === "date" ? String(v).slice(0, 10) : v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    return `<h2>${t("lab_s1")}</h2>${s.error1 ? this.err(s.error1) : ""}${App.dropZone("labDrop", t("lab_drop"), ".csv,.tsv,.txt,text/csv")}<p class="help">${t("lab_limits")}</p><p class="help">${t("lab_try")}</p>
      <div class="samples">${LAB_FILES.map(([f, k]) => `<button type="button" class="chip" data-file="${f}"><b>${t("lab_" + k)}</b><span>${t(`lab_${k}d`)}</span></button>`).join("")}</div>`;
  },
  ask2() {
    const s = this.s, l = s.look;
    return `<h2>${t("lab_s2")}</h2><div class="form box"><label class="field" for="target">${t("lab_target")}<select id="target">${s.info.columns.filter((c) => !["constant"].includes(c.kind)).map((c) => `<option ${c.name === s.target ? "selected" : ""} value="${esc(c.name)}">${esc(c.name)}</option>`).join("")}</select></label>
      ${l ? `<label class="field" for="task">${t("lab_task")}<select id="task" ${l.possible.length < 2 ? "disabled" : ""}>${l.possible.map((k) => `<option value="${k}" ${k === l.task ? "selected" : ""}>${t("task_" + k)}</option>`).join("")}</select></label>` : ""}
      ${l && l.dates.length > 1 && (l.task === "forecast" || s.inTime) ? `<label class="field" for="date">${t("lab_date")}<select id="date">${l.dates.map((d) => `<option ${d === l.date ? "selected" : ""}>${esc(d)}</option>`).join("")}</select></label>` : ""}
      ${l && l.date && l.task !== "forecast" ? `<label class="tick"><input type="checkbox" id="inTime" ${s.inTime ? "checked" : ""}/><span>${t("lab_intime")}</span></label>` : ""}</div>
      ${s.busy2 ? this.busy(t("lab_checking"), false, true) : s.error2 ? this.err(s.error2) : l ? this.found() : ""}`;
  },
  found() {
    const s = this.s, l = s.look, pc = (v) => Math.round(v * 100), list = [...(s.info.lost_lines ? [{ code: "lost", n: s.info.lost_lines }] : []), ...l.issues];
    const li = (i) => { const o = { ...i, column: i.column, names: (i.names || []).join(", "), share: i.share != null ? pc(i.share) : "" }; return `<li class="${["leak", "leak_sum", "imbalance", "small", "lost"].includes(i.code) ? "hot" : ""}">${ic(["leak", "leak_sum", "imbalance", "small", "lost"].includes(i.code) ? "warn" : "check")}<span>${esc(fill(t("i_" + i.code), o))}</span></li>`; };
    const max = l.balance ? Math.max(...l.balance.map((b) => b[1])) : 1;
    return `<div class="two"><div class="box"><h3>${t("lab_found")}</h3>${list.length ? `<ul class="found">${list.map(li).join("")}</ul>` : `<p>${t("lab_nothing")}</p>`}</div>
      ${l.task === "forecast" ? "" : `<div class="box">`}${l.balance ? `<h3>${t("lab_balance")}</h3><div class="bars">${l.balance.slice(0, 8).map(([k, n]) => `<div class="bar"><span class="lbl" title="${esc(k)}">${esc(k)}</span><span class="track"><span class="fill" style="--w:${(100 * n) / max}%"></span></span><span class="pc">${n.toLocaleString(lang)}</span></div>`).join("")}</div>` : ""}
      ${l.task === "forecast" ? "" : `<h3>${t("lab_cols")}</h3><p class="help">${t("lab_cols_d")}</p><div class="cols">${s.info.columns.filter((c) => c.name !== s.target).map((c, i) => `<label class="tick"><input type="checkbox" data-col="${esc(c.name)}" ${s.off.has(c.name) ? "" : "checked"}/><span>${esc(c.name)} <small>${t("kind_" + c.kind)}${c.missing > 0.005 ? ", " + fill(t("lab_missing"), { p: Math.max(1, pc(c.missing)) }) : ""}</small></span></label>`).join("")}</div></div>`}</div>`;
  },
  pick3() {
    const s = this.s, row = (k, v) => `<p><b>${t(k)}</b> ${esc(T2(v))}.</p>`;
    return `<h2>${t("lab_s3")}</h2><p class="muted">${t("lab_s3d")}</p><div class="models" role="radiogroup" aria-label="${t("lab_s3")}">${s.look.models.map(({ id, note }) => { const m = LAB_MODELS[id]; return `<label class="mcard"><input type="radio" name="model" value="${id}" ${id === s.model ? "checked" : ""}/><span class="mname">${esc(T2(m.n))}<small>${m.sk}</small></span>${row("md_for", m.f)}${row("md_need", m.d)}${row("md_plus", m.p)}${row("md_minus", m.l)}${note !== "ok" ? `<p class="mnote">${ic("warn")} ${t("note_" + note)}</p>` : ""}</label>`; }).join("")}</div>
      <details class="tech"><summary>${t("lab_not")}</summary><ul>${LAB_OUT.map(([a, b]) => `<li><b>${T2(a)}</b>: ${T2(b)}.</li>`).join("")}</ul></details><button class="btn primary big-btn" id="go" ${s.busy4 ? "disabled" : ""}>${t("lab_go")} ${ic("arrow")}</button>${s.stopped ? `<p class="help" role="status">${t("lab_cancelled")}</p>` : ""}`;
  },
  base() { return t({ regression: "base_reg", classification: "base_cls", forecast: "base_fc" }[this.s.result.task]); },
  result4() {
    const s = this.s, r = s.result, m = this.nm(r.model), b = this.nm(r.best), cls = r.task === "classification", mine = r.scores.find((x) => x.id === r.model), best = r.scores.find((x) => x.id === r.best), f = (v) => Charts.num(v), T = r.test;
    const sw = r.advice === "switch", v = sw ? `<h3>${fill(t("v_switch"), { b })}</h3><p>${fill(t("v_switch_d"), { p: Math.round(100 * (1 - best.error / mine.error)), m })}</p><button class="btn primary" id="switch">${ic("swap")}${fill(t("lab_switch"), { m: b })}</button>` : `<h3>${fill(t(r.best === r.model ? "v_keep_best" : "v_keep_tie"), { m, b })}</h3>`;
    const test = cls ? fill(t("t_cls"), { n: r.n_test, m, a: Math.round(100 * T.accuracy), b: Math.round(100 * T.baseline_accuracy), base: this.base() }) : fill(t("t_reg"), { n: r.n_test, m, a: f(T.error), b: f(T.baseline_error), base: this.base() });
    return `<h2 id="s4t" tabindex="-1">${t("lab_s4")}</h2><div class="verdict ${sw ? "switch" : "keep"}">${ic(sw ? "swap" : "check")}<div>${v}${r.useful ? "" : `<p class="note warn">${ic("warn")}<span>${esc(fill(t("v_useless"), { m, base: this.base(), t: r.target }))}</span></p>`}</div></div>
      <div class="box"><h3>${t("proof")}</h3><p class="proof-s">${test}</p>${cls && T.baseline_accuracy > 0.7 ? `<p class="help">${t("t_cls_im")}</p>` : ""}${r.task === "forecast" ? `<p class="help">${t("t_fc")}</p>` : ""}<div class="chart tall"><canvas id="labC" role="img" aria-label="${t("proof")}"></canvas></div></div>
      <div class="box"><h3>${fill(t("lab_all"), { k: r.folds })}</h3><div class="tbl"><table class="scores"><thead><tr><th>${t("lab_model")}</th><th>${t(cls ? "lab_f1c" : "lab_err")}</th><th>${t("lab_spread")}</th>${cls ? `<th>${t("lab_acc")}</th>` : ""}</tr></thead><tbody>${r.scores.map((x) => `<tr class="${x.id === r.model ? "mine" : ""}"><td>${esc(this.nm(x.id))}${x.id === r.model ? ` <em>${t("lab_yours")}</em>` : ""}${x.id === r.best ? ` <em class="b">${t("lab_best")}</em>` : ""}</td><td>${cls ? (1 - x.error).toFixed(3) : f(x.error)}</td><td>${cls ? x.spread.toFixed(3) : f(x.spread)}</td>${cls ? `<td>${Math.round(100 * x.accuracy)} %</td>` : ""}</tr>`).join("")}</tbody></table></div>
      <details class="tech"><summary>${t("lab_expert")}</summary><p>${cls ? `macro F1 (test) ${T.f1.toFixed(3)} · baseline ${T.baseline_f1.toFixed(3)} · accuracy ${T.accuracy.toFixed(3)}` : `MAE ${f(T.error)} · RMSE ${f(T.rmse)} · R² ${T.r2.toFixed(3)}`} · train ${r.n_train} · test ${r.n_test} · gap ${r.gap.toPrecision(3)} · needed ${r.needed.toPrecision(3)}</p></details></div>`;
  },
  chart() {
    const c = this.s.result.chart, tg = this.s.result.target;
    if (c.kind === "values") Charts.values("labC", c.points, { x: `${t("ch_real")}: ${tg}`, y: t("ch_pred") }); else if (c.kind === "classes") Charts.classes("labC", c.labels, c.table);
    else Charts.series("labC", c.dates, [{ kind: "real", label: t("ch_what"), data: c.real }, { kind: "pred", label: t("ch_said"), data: Array(c.real.length - c.pred.length).fill(null).concat(c.pred) }]);
  },
  take5() {
    const s = this.s;
    return `<h2>${t("lab_s5")}</h2><div class="box"><div class="cta"><button class="btn" id="nbView" aria-expanded="${!!s.nb}">${ic("book")}${t(s.nb ? "nb_hide" : "nb_view")}</button><button class="btn" id="nbGet">${ic("down")}${t("nb_get")} (.ipynb)</button><button class="btn" id="csvGet">${ic("down")}${t("nb_csv")} (.csv)</button></div>
      <label class="tick"><input type="checkbox" id="embed" ${s.embed ? "checked" : ""}/><span>${t("nb_embed")}<small>${t("nb_embed_d")}</small></span></label><p class="help">${t("nb_run")}</p><div id="nbMsg" role="status">${s.error5 ? this.err(s.error5) : ""}</div></div><div id="nb">${s.nb ? this.view(s.nb) : ""}</div>`;
  },
  /* the notebook, shown as text: titles, code, printed results and charts */
  view(nb) {
    const md = (x) => esc(x).replace(/\\([\\`*_[\]<>])/g, "$1").split("\n\n").map((p) => p.replace(/^(#+) (.*?)(\n|$)/, (m, h, a) => (h.length === 1 ? `<h3 class="nbt">${a}</h3>` : `<h4>${a}</h4>`)).replace(/^&gt; /, "")).map((p) => `<div>${p}</div>`).join("").replace(/\[([^\]]+)\]\((https:[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>').replace(/\*\*?([^*]+)\*\*?/g, "<i>$1</i>");
    return `<div class="nb box">${nb.cells.map((c) => c.cell_type === "markdown" ? `<div class="nb-md">${md(c.source)}</div>` : `<div class="nb-code"><span class="nb-n">[${c.execution_count}]</span><pre tabindex="0"><code>${esc(c.source.replace(/^EMBEDDED = '(.{24}).*$/m, "EMBEDDED = '$1…'"))}</code></pre>${c.outputs.map((o) => o.text ? `<pre class="nb-out" tabindex="0">${esc(o.text)}</pre>` : `<img class="nb-img" alt="${t("nb_out")}" src="data:image/png;base64,${o.data["image/png"]}">`).join("")}</div>`).join("")}</div>`;
  },

  /* ---------------- actions ---------------- */
  bind() {
    const s = this.s, on = (q, ev, f) => { const e = $(q); if (e) e.addEventListener(ev, f); };
    if ($("#labDrop")) App.bindDrop("labDrop", (f) => this.open(f.name, f));
    $$("[data-file]").forEach((b) => b.addEventListener("click", async () => { const f = b.dataset.file; try { const r = await fetch(`lab/samples/${f}`); if (!r.ok) throw 0; this.open(f, await r.blob()); } catch (e) { s.error1 = { error: "boot" }; this.draw(); } }));
    on("#change", "click", () => { this.kill(); this.raw = null; this.s = this.fresh(); this.draw(); });
    on("#again", "click", () => { this.kill(); const e = s.error1 ? "1" : s.error2 ? "2" : "4"; if (e === "1" && this.blob) this.open(this.file, this.blob); else if (e === "2") this.look(); else if (s.error4) this.train(); else this.draw(); });
    on("#target", "change", (e) => { s.target = e.target.value; s.task = null; s.inTime = false; this.look(); });
    on("#task", "change", (e) => { s.task = e.target.value; this.look(); }); on("#date", "change", (e) => { s.date = e.target.value; this.look(); });
    on("#inTime", "change", (e) => { s.inTime = e.target.checked; this.old(); });
    $$("[data-col]").forEach((c) => c.addEventListener("change", () => { c.checked ? s.off.delete(c.dataset.col) : s.off.add(c.dataset.col); this.old(); }));
    $$("[name=model]").forEach((r) => r.addEventListener("change", () => { s.model = r.value; }));
    on("#go", "click", () => this.train()); on("#cancel", "click", () => { this.kill(); s.busy4 = false; s.stopped = true; this.draw(); $("#go").focus(); }); on("#switch", "click", () => this.swap());
    if ($("#embed")) this.bind5();
  },
  old() { const s = this.s; if (s.result || s.error4) { s.result = s.nb = s.error4 = null; $("#s4").innerHTML = $("#s5").innerHTML = ""; Charts.clear(); } },   // results no longer match the choices
  async open(name, blob) {
    this.kill(); const s = (this.s = this.fresh()); this.blob = blob; this.file = name;
    if (blob.size > 20e6) { s.error1 = { error: "too_big", info: { mb: 20 } }; return this.draw(); }
    s.busy1 = t("lab_boot"); this.draw(); this.raw = new Uint8Array(await blob.arrayBuffer());
    const r = await this.call("load", { raw: this.raw, file: name }); if (this.s !== s) return; s.busy1 = null;
    if (r.error) { s.error1 = r; this.raw = null; return this.draw(); }
    s.info = r.ok; s.target = r.ok.suggested; await this.look(); this.jump("#s1");
  },
  async look() {
    const s = this.s; this.old(); s.error2 = s.look = null; s.busy2 = true; s.stopped = false; this.draw();
    const r = await this.call("inspect", { target: s.target, task: s.task || null, date: s.date || null }); if (this.s !== s) return; s.busy2 = false;
    if (r.error) s.error2 = r; else { s.look = r.ok; s.task = r.ok.task; s.off = new Set(r.ok.drop); s.inTime = !!r.ok.in_time; if (!r.ok.models.some((m) => m.id === s.model)) s.model = "forest"; } this.draw();
  },
  async train() {
    const s = this.s; s.result = s.error4 = s.nb = null; s.busy4 = true; s.stopped = false; this.done = 0; this.draw(); this.jump("#s4");
    const l = s.look, r = await this.call("train", { target: s.target, task: l.task, model: s.model, drop: [...s.off], date: l.date, lang, in_time: !!s.inTime }); if (this.s !== s || !s.busy4) return; s.busy4 = false;
    if (r.error) s.error4 = r; else s.result = r.ok; this.draw(); this.jump("#s4"); if ($("#s4t")) $("#s4t").focus({ preventScroll: true });
  },
  async swap() { const s = this.s, b = $("#switch"); b.disabled = true; const r = await this.call("choose", { model: s.result.best }); if (this.s !== s) return; if (r.error) s.error4 = r; else { s.result = r.ok; s.model = r.ok.model; s.nb = null; } this.draw(); this.jump("#s4"); if ($("#s4t")) $("#s4t").focus({ preventScroll: true }); },
  part5() { $("#s5").innerHTML = this.take5(); this.bind5(); },
  bind5() { const s = this.s; $("#embed").onchange = (e) => { s.embed = e.target.checked; if (s.nb) this.notebook(true); }; $("#nbView").onclick = () => { if (s.nb) { s.nb = null; this.part5(); } else this.notebook(true); }; $("#nbGet").onclick = () => this.notebook(false); $("#csvGet").onclick = () => this.csv(); },
  async notebook(show) {
    const s = this.s; s.error5 = null; $("#nbMsg").innerHTML = `<p class="wait"><span class="spin"></span>${t("nb_making")}</p>`;
    const r = await this.call("notebook", { embed: s.embed, lang }); if (this.s !== s || !$("#s5")) return; if (r.error) { s.error5 = r; return this.part5(); }
    if (show) { s.nb = r.ok; this.part5(); } else { this.save(this.file.replace(/\.\w+$/, "") + "_modellab.ipynb", JSON.stringify(r.ok, null, 1), "application/x-ipynb+json"); $("#nbMsg").innerHTML = ""; }
  },
  async csv() { const r = await this.call("predictions"); if (r.error) { this.s.error5 = r; return this.part5(); } this.save(this.file.replace(/\.\w+$/, "") + "_predictions.csv", "\ufeff" + r.ok, "text/csv"); },
  save(name, text, type) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); },
};
