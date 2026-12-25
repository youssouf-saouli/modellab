/* ModelLab front-end — vanilla JS, no build step. */
const REPO = "youssouf-saouli/modellab";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const debounce = (fn, ms) => { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; };

const I18N = { en: {}, fr: {} };
let lang = new URLSearchParams(location.search).get("lang") || localStorage.getItem("lang") || (navigator.language || "en").slice(0, 2);
if (!["en", "fr"].includes(lang)) lang = "en";
const t = (k) => I18N[lang][k] || I18N.en[k] || k;
const L = (o) => (o && (o[lang] || o.en)) || "";

/* Lucide-style stroke icons */
const P = {
  regression: '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 6-7"/>',
  classification: '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><circle cx="17.5" cy="17.5" r="3.5"/>',
  image: '<rect x="3" y="3" width="18" height="18"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
  forecast: '<path d="M3 17 9 11l4 4 8-8"/><path d="M14 7h7v7"/>',
  draw: '<path d="M12 20h9"/><path d="M16.4 3.6a2.1 2.1 0 1 1 3 3L7 19l-4 1 1-4Z"/>',
  arrow: '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
  house: '<path d="m3 11 9-8 9 8"/><path d="M5 10v11h14V10"/><path d="M10 21v-6h4v6"/>',
  message: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 8h8M8 12h5"/>',
  ship: '<path d="M2 20c2 0 2-1 4-1s2 1 4 1 2-1 4-1 2 1 4 1 2-1 4-1"/><path d="m4 16-1-5h18l-2 5"/><path d="M7 11V6h10v5M12 6V2"/>',
  bean: '<path d="M16 4c5 2 6 9 2 13s-11 4-14 0c-2-3 0-6 3-6 4 0 3-4 5-6 1-1 2-2 4-1z"/>',
  chart: '<path d="M3 3v18h18"/><path d="M8 17v-5M13 17V8M18 17v-8"/>',
  work: '<rect x="3" y="7" width="18" height="13"/><path d="M9 7V4h6v3M3 13h18"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 9-12h-7l1-8z"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  warn: '<path d="M12 3 2 20h20L12 3z"/><path d="M12 10v4M12 17v.5"/>',
  down: '<path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M4 21h16"/>',
  lock: '<rect x="4" y="11" width="16" height="10"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  swap: '<path d="M4 8h14l-4-4M20 16H6l4 4"/>',
  back: '<path d="M19 12H5"/><path d="m12 19-7-7 7-7"/>',
  text: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 8h8M8 12h5"/>',
  book: '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/>',
};
const ic = (n) => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">${P[n] || P.classification}</svg>`;
const T2 = (a) => (Array.isArray(a) ? a[lang === "fr" ? 1 : 0] : a || "");
const fill = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (k in o ? o[k] : m));

const App = {
  models: [], library: [], demos: {},

  async init() {
    const [en, fr] = await Promise.all(["en", "fr"].map((l) => fetch(`i18n/${l}.json`).then((r) => r.json()).catch(() => ({}))));
    I18N.en = en; I18N.fr = fr;
    $$(".lang").forEach((b) => b.addEventListener("click", () => this.setLang(b.dataset.lang)));
    $("#themeBtn").addEventListener("click", () => this.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    window.addEventListener("hashchange", () => this.route(true));
    this.paintLang(); this.route(true);          
    await this.loadModels();
  },
  async loadModels() {
    try { const d = await fetch("models/site.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }); this.models = d.models; this.library = d.library; this.off = false; } catch (e) { this.off = true; }
    if (this.where !== "lab" && this.where !== "home") this.route();
  },

  setTheme(th) {
    document.documentElement.dataset.theme = th; localStorage.setItem("theme", th);
    $('meta[name="theme-color"]').content = th === "dark" ? "#111316" : "#F5F3EC";
    this.paintThemeBtn(); this.where === "lab" ? Lab.redraw() : this.route();
  },
  paintThemeBtn() { $("#themeBtn").setAttribute("aria-label", t(document.documentElement.dataset.theme === "dark" ? "theme_light" : "theme_dark")); },
  setLang(l) { lang = l; localStorage.setItem("lang", l); this.paintLang(); this.where === "lab" ? Lab.relang() : this.route(); },
  paintLang() {
    document.documentElement.lang = lang; document.title = t("title");
    $$("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
    $$("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", t(el.dataset.i18nAria)));
    $$(".lang").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    this.paintThemeBtn();
  },

  /* ---------------- pages: #/ (questions), #/<model>, #/advanced, #/notebooks ---------------- */
  route(top) {
    const id = location.hash.replace(/^#\/?/, ""), page = $("#page");
    Charts.clear(); if ($("#peek")) $("#peek").hidden = true; this.where = id === "advanced" ? "lab" : id === "notebooks" ? id : SIMPLE[id] ? id : "home";
    const mode = this.where === "lab" ? "advanced" : this.where === "notebooks" ? "notebooks" : "simple";
    $$(".mode a").forEach((a) => (a.dataset.mode === mode ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    if (this.where === "home") this.home(); else if (this.where === "lab") Lab.show(page); else if (this.where === "notebooks") this.notebooks(); else this.model(id);
    if (top) { window.scrollTo({ top: 0, behavior: "instant" }); if (this.moved) page.focus({ preventScroll: true }); this.moved = true; }
  },
  colab(nb) { return `https://colab.research.google.com/github/${REPO}/blob/main/notebooks/${nb}`; },

  home() {
    $("#page").innerHTML = `
      <section class="hero2"><div><p class="kicker"><span class="dot" aria-hidden="true"></span>${t("kicker")}</p>
        <h1 class="display">${t("home_a")} <mark class="hl swipe">${t("home_hi")}</mark></h1><p class="lede">${t("home_sub")}</p></div>
        <ol class="how"><li>${t("how1")}</li><li>${t("how2")}</li><li>${t("how3")}</li></ol></section>
      <section aria-labelledby="qT"><div class="sec-head"><h2 id="qT" class="display-sm">${t("home_pick")}</h2></div>
        <div class="grid">${Object.entries(SIMPLE).map(([id, s], i) => `<a class="card qcard ${s.experiment ? "wide" : ""}" href="#/${id}" style="--i:${i}"><span class="card-ic">${ic(s.icon)}</span><h3><span>${esc(T2(s.q))}</span></h3><p>${esc(T2(s.d))}</p><span class="try">${t(s.experiment ? "see" : "open")} ${ic("arrow")}</span></a>`).join("")}</div></section>
      <section class="devbox"><div><h2 class="display-sm">${t("dev_t")}</h2><p>${t("dev_d")}</p></div><a class="btn primary" href="#/advanced">${t("dev_b")} ${ic("arrow")}</a></section>`;
  },

  notebooks() {
    const rows = [...this.models.map((m) => ({ notebook: m.notebook, title: m.title })), ...this.library].sort((a, b) => a.notebook.localeCompare(b.notebook));
    $("#page").innerHTML = `<div class="sec-head flat"><h1 class="display-sm">${t("library_title")}</h1><p class="muted">${t("library_sub")}</p></div>
      ${rows.length ? `<ul class="lib">${rows.map((n) => `<li><a href="${this.colab(n.notebook)}" target="_blank" rel="noopener"><span class="no">${esc(n.notebook.slice(0, 2))}</span><span class="lib-t">${esc(L(n.title))}</span>
        ${n.score ? `<span class="lib-s"><b>${this.fmtMetric(n.score.name, n.score.value)}</b> ${esc(this.metricName(n.score.name))} · ${t("baseline")} ${this.fmtMetric(n.score.name, n.score.baseline)}</span>` : "<span></span>"}${ic("arrow")}</a></li>`).join("")}</ul>` : this.asleep()}`;
  },
  asleep() { return `<p class="wait" role="status">${this.off ? t("offline") : `<span class="spin"></span>${t("loading")}`}</p>`; },

  /* ---------------- one question ---------------- */
  async model(id) {
    const s = SIMPLE[id], m = this.models.find((x) => x.id === id); this.mine = null;
    $("#page").innerHTML = `<a class="back" href="#/">${ic("back")}${t("back")}</a>
      <div class="q-head"><h1 class="display-sm">${esc(T2(s.q))}</h1><p class="lede">${esc(T2(s.d))}</p>${s.note ? `<p class="note">${ic("warn")}<span>${esc(T2(s.note))}</span></p>` : ""}</div>
      ${s.experiment ? "" : `<div class="bench"><section class="box" id="ask" aria-label="${t("your_turn")}"></section><section class="box readout" id="out" aria-live="polite" aria-atomic="true"><p class="wait">${t("waiting")}</p></section></div>`}
      ${s.experiment ? "" : `<section id="many"></section>`}<section class="proof" aria-labelledby="pT"><h2 id="pT">${t("proof")}</h2><p class="proof-s" id="proofS"></p><div id="proof"></div></section>
      ${s.experiment ? "" : `<details class="tech"><summary>${t("tech")}</summary><div id="techIn"></div></details>`}`;
    if (!(id in this.demos)) this.demos[id] = await fetch(`demo/${id}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (this.where !== id || !$("#proof")) return;
    const d = this.demos[id]; this.proof(id, d);
    if (s.experiment) return;
    if (!m) { $("#ask").innerHTML = this.asleep(); return; }
    this.tech(m);
    if (m.task === "image") this.askImage(id, m); else if (m.task === "text") this.askText(id, m); else if (m.task === "forecast") this.askMonths(id, m); else if (d && d.examples) this.askBean(id, m, d); else this.askForm(id, m);
  },

  /* the chart on data the model never saw, and one sentence about its mistakes */
  proof(id, d) {
    const s = SIMPLE[id], box = $("#proof"), say = $("#proofS"); if (!box) return; if (!d) { say.textContent = t("chart_off"); return; }
    const many = T2(s.many), N = (v) => v.toLocaleString(lang), sum = (r) => r.reduce((a, b) => a + b, 0), R = (a, b) => Math.round((100 * a) / b);
    const canvas = (n, cls = "") => `<div class="chart ${cls}"><canvas id="${n}" role="img" aria-label="${esc(T2(s.q))}"></canvas></div>`;
    if (d.kind === "values") {
      const pc = (v) => Math.max(1, Math.round(v));
      say.textContent = fill(t("say_values"), { n: N(d.n), many, a: pc(d.off[0]), b: pc(d.off[1]) }) + (d.base_off && s.base ? " " + fill(T2(s.base), { a: pc(d.base_off[0]) }) : "");
      if (!$("#c1")) box.innerHTML = canvas("c1", "tall") + `<p class="help">${t("read_values")}</p>`;
      Charts.values("c1", d.points, { unit: d.unit, mine: this.mine, x: `${t("ch_real")} (${T2(s.value)})`, y: `${t("ch_pred")} (${T2(s.value)})` });
    } else if (d.kind === "yes_no") {
      const [[a, b], [c, e]] = d.table, L2 = [T2(s.no), T2(s.yes)], k = this.mine == null ? null : Math.min(9, Math.floor(this.mine * 10));
      say.textContent = fill(t("say_yes_no"), { n: N(d.n), many, a: R(a + e, d.n), b: R(Math.max(a + b, c + e), d.n), c: L2[a + b > c + e ? 0 : 1] });
      if (!$("#c1")) { box.innerHTML = `<div class="two"><div><h3>${t("c_similar")}</h3>${canvas("c2")}<p class="help" id="simS"></p></div><div><h3>${t("c_table")}</h3>${canvas("c1")}</div></div>`; Charts.classes("c1", L2, d.table); }
      $("#simS").textContent = k == null ? t("read_scores") : d.bins[k][0] < 5 ? t("few_similar") : fill(T2(s.similar), { n: N(d.bins[k][0]), k: N(d.bins[k][1]) });
      Charts.scores("c2", d.bins, k);
    } else if (d.kind === "classes") {
      const nm = (l) => T2((s.names || {})[l] || l), h = this.mine == null ? -1 : d.labels.indexOf(String(this.mine));
      say.textContent = fill(t("say_classes"), { n: N(d.n), many, a: R(sum(d.table.map((r, i) => r[i])), d.n), b: R(Math.max(...d.table.map(sum)), d.n) });
      if (!$("#c1")) {
        box.innerHTML = `${canvas("c1", "tall")}<p class="help" id="whenS"></p>${d.images ? `<h3>${t("c_images")}</h3><div class="digits">${d.images.map((g, i) => `<figure class="${g.real === g.guess ? "" : "bad"}"><canvas width="28" height="28" data-i="${i}"></canvas><figcaption>${t("real")} ${g.real}<br>${t("guess")} ${g.guess}</figcaption></figure>`).join("")}</div>` : ""}`;
        $$(".digits canvas").forEach((c) => { const x = c.getContext("2d"), im = x.createImageData(28, 28), p = d.images[c.dataset.i].px; for (let i = 0; i < 784; i++) { const v = parseInt(p[i], 16) * 17; im.data.set([v, v, v, 255], i * 4); } x.putImageData(im, 0, 0); });
      }
      $("#whenS").textContent = h < 0 ? t("read_classes") : fill(t("when_says"), { x: nm(d.labels[h]), a: R(d.table[h][h], sum(d.table.map((r) => r[h]))) });
      Charts.classes("c1", d.labels.map(nm), d.table, h);
    } else if (d.kind === "series") {
      const real = d.real.slice(d.start), pad = Array(d.start).fill(null), err = (g) => ((100 * sum(real.map((r, i) => Math.abs(g(i) - r) / r))) / real.length).toLocaleString(lang, { maximumFractionDigits: 1 });
      say.textContent = fill(t("say_series"), { n: d.pred.length, a: err((i) => d.pred[i]), b: err((i) => d.real[d.start - 12 + (i % 12)]) }) + (d.last12 ? " " + fill(t("say_last12"), { a: d.last12[0].toLocaleString(lang, { maximumFractionDigits: 1 }), b: d.last12[1].toLocaleString(lang, { maximumFractionDigits: 1 }) }) : ""); box.innerHTML = canvas("c1", "tall") + `<p class="help">${t("read_series")}</p>`;
      Charts.series("c1", d.dates, [{ kind: "real", label: t("ch_what"), data: d.real }, { kind: "pred", label: t("ch_said"), data: pad.concat(d.pred) }, { kind: "high", label: t("ch_range"), data: pad.concat(d.high) }, { kind: "low", data: pad.concat(d.low) }]);
    } else if (d.kind === "experiment") {
      const main = d.rows.find((r) => r[0] === d.horizon), pct = (v) => `${v > 0 ? "+" : ""}${v.toLocaleString(lang)} %`;
      say.textContent = t("un_say"); box.innerHTML = `${canvas("c1", "tall")}<p class="help">${fill(t("un_read"), { h: d.horizon })}</p>
        <div class="story"><h3>${t("un_t1")}</h3><p>${fill(t("un_p1"), { h: d.horizon, a: Math.abs(Math.round(main[1])) })}</p><h3>${t("un_t2")}</h3><p>${t("un_p2")}</p>
        <div class="tbl"><table><thead><tr><th>${t("un_h")}</th><th>2005-2018</th><th>${t("un_after")}</th><th>${t("un_luck")}</th></tr></thead><tbody>${d.rows.map((r) => `<tr><td>${r[0]}</td><td>${pct(r[1])}</td><td>${pct(r[2])}</td><td>${t(r[3] > 0.05 ? "yes" : "no")}</td></tr>`).join("")}</tbody></table></div><p class="help">${t("un_table")}</p>
        <h3>${t("un_t3")}</h3><p>${t("un_p3")}</p><a class="btn" href="${this.colab(s.notebook)}" target="_blank" rel="noopener">${ic("book")}${t("notebook_long")}</a></div>`;
      Charts.series("c1", d.dates, [{ kind: "real", label: t("ch_what"), data: d.real }, { kind: "pred", label: fill(t("un_pred"), { h: d.horizon }), data: d.pred }, { kind: "naive", label: t("un_naive"), data: d.naive }]);
    }
  },

  /* ---------------- asking: the answer follows every change, there is no button ---------------- */
  answer(html) { $("#out").innerHTML = html; this.peek(); },
  /* on a small screen the answer can be out of sight while you change the form: keep it at the bottom */
  peek() {
    let p = $("#peek"); const out = $("#out"); if (!p) { p = document.createElement("button"); p.id = "peek"; p.type = "button"; p.onclick = () => $("#out").scrollIntoView({ block: "center" }); document.body.append(p); }
    const m = $("mark", out) || $(".box-h", out); p.textContent = m ? m.textContent : ""; p.hidden = true; if (this.eye) this.eye.disconnect(); if (!m) return;
    this.eye = new IntersectionObserver(([e]) => { p.hidden = e.isIntersecting || !out.isConnected || innerWidth > 960 || !$("#ask"); }); this.eye.observe(out);
  },
  next() { return (this.turn = (this.turn || 0) + 1); },     // only the latest question may show its answer
  /* a new answer: say so, and keep the previous one in sight */
  changed(now) {
    const before = this.shown; this.shown = now; if (before == null || before === now) return `<p class="fresh quiet">${t("live")}</p>`;
    return `<p class="fresh"><b>${t("updated")}</b> ${fill(t("before"), { x: esc(before) })}</p>`;
  },
  label(id, x) { return T2((SIMPLE[id].f || {})[x]) || x; },
  opt(id, x, v) { return T2(((SIMPLE[id].o || {})[x] || {})[v]) || String(v); },
  /* why there is no answer, in plain words */
  why(id, m, p, row) {
    const L = (x) => this.label(id, x), n = (v) => Number(v).toLocaleString(lang), by = p.by && this.opt(id, p.by, row[p.by]);
    return fill(t("p_" + p.code), { x: L(p.x || p.a), a: L(p.a), b: L(p.b), by, min: n(p.min), max: n(p.max), v: p.x ? this.opt(id, p.x, row[p.x]) : "", va: n(row[p.a]), vb: n(row[p.b]) });
  },
  fields(id, m) {
    return m.features.map((f, i) => {
      const at = `id="f${i}"`, box = f.type === "town" ? `<input ${at} list="towns" autocomplete="off" spellcheck="false" placeholder="${t("town_ph")}" /><datalist id="towns"></datalist>`
        : f.type === "select" ? `<select ${at}>${f.options.map((o) => `<option value="${esc(o)}" ${o == f.default ? "selected" : ""}>${esc(this.opt(id, f.name, o))}</option>`).join("")}</select>`
        : `<input ${at} type="number" inputmode="decimal" value="${f.default}" step="any" ${f.min != null ? `min="${f.min}"` : ""} ${f.max != null ? `max="${f.max}"` : ""} />`;
      return `<label class="field ${f.type === "town" ? "full" : ""}" for="f${i}">${esc(this.label(id, f.name))}${box}</label>`;
    }).join("");
  },
  async askForm(id, m) {
    $("#ask").innerHTML = `<form id="form" novalidate><h2 class="box-h">${t("your_turn")}</h2><div class="form">${this.fields(id, m)}</div><p class="help" id="moved" role="status"></p></form>`; this.shown = null;
    const el = (n) => $("#f" + m.features.findIndex((f) => f.name === n)), get = () => Object.fromEntries(m.features.map((f) => [f.name, el(f.name).value.trim()]));
    let model; try { model = await Predict.load(m.id); } catch (err) { return this.fail("#out", err); } if (this.where !== id || !$("#form")) return;
    const T = m.features.find((f) => f.type === "town");
    if (T) { $("#towns").innerHTML = Object.values(model.towns).map((v) => `<option value="${esc(`${v[0]} (${v[1]})`)}">`).join(""); const v = model.towns[T.default]; el(T.name).value = `${v[0]} (${v[1]})`; el(T.name).addEventListener("focus", (e) => e.target.select()); }
    /* hide what makes no sense: land for a flat, a sector where this job does not exist */
    const tidy = () => {
      const row = get(), said = []; for (const f of m.features) if (f.only_if) el(f.name).parentElement.hidden = Object.entries(f.only_if).some(([k, v]) => row[k] !== v);
      const pairs = (m.rules || []).filter((q) => q.code === "pairs");
      for (const x of new Set(pairs.map((q) => q.x))) {
        const e = el(x), ok = [...e.options].filter((o) => { const fine = pairs.every((q) => q.x !== x || q.allowed[el(q.by).value].includes(o.value)); o.hidden = o.disabled = !fine; return fine; });
        if (e.selectedOptions[0].disabled) { const usual = pairs.find((q) => q.x === x).allowed[row.job].find((v) => ok.some((o) => o.value === v)) || ok[0].value; said.push(fill(t("moved"), { x: this.label(id, x), a: this.opt(id, x, e.value), b: this.opt(id, x, usual) })); e.value = usual; }
      }
      if (said.length) $("#moved").textContent = said.join(" "); else if (tidy.once) $("#moved").textContent = ""; tidy.once = true;
    };
    const run = async () => {
      const row = get(), me = this.next(), d = this.demos[id];
      try {
        const r = await Predict.one(m, row); if (me !== this.turn || this.where !== id) return; m.features.forEach((f) => el(f.name).removeAttribute("aria-invalid"));
        if (m.task === "regression") {
          this.mine = r.prediction; const said = Charts.num(m.unit === "€" ? Math.round(r.prediction / 1000) * 1000 : r.prediction, m.unit);
          this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big"><mark>${said}</mark></p>${this.changed(said)}${d ? `<p>${fill(t("between"), { a: Charts.num(this.round(m, r.prediction * d.ratio[0]), m.unit), b: Charts.num(this.round(m, r.prediction * d.ratio[1]), m.unit), v: T2(SIMPLE[id].value) })}</p>` : ""}`);
        } else this.yesNo(id, m, r);
        this.proof(id, d);
      } catch (err) {
        if (!err.problems) return this.fail("#out", err); if (me !== this.turn || this.where !== id) return;
        m.features.forEach((f) => el(f.name).setAttribute("aria-invalid", err.problems.some((p) => [p.x, p.a, p.b, p.by].includes(f.name))));
        this.mine = null; this.shown = null; this.answer(`<h2 class="box-h">${t("no_answer")}</h2><div class="note warn">${ic("warn")}<div>${err.problems.map((p) => `<p>${esc(this.why(id, m, p, row))}</p>`).join("")}</div></div>`); this.proof(id, d);
      }
    };
    $("#form").addEventListener("submit", (e) => e.preventDefault()); $("#form").addEventListener("change", tidy); $("#form").addEventListener("input", debounce(run, 200)); $("#form").addEventListener("change", () => run()); tidy(); run();
  },
  round(m, v) { return m.unit === "€" ? Math.round(v / 1000) * 1000 : v; },
  yesNo(id, m, r) {
    const s = SIMPLE[id], yes = m.labels["1"], p = r.probabilities[yes], n = Math.round(p * 100); this.mine = p;
    this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big sm"><mark>${esc(T2(s.ans[r.prediction === yes ? 1 : 0]))}</mark></p>${this.changed(`${n} / 100`)}<p>${t("score")} <b>${n} / 100</b></p><div class="gauge" aria-hidden="true"><i style="--w:${n}%"></i></div><p class="help">${t("score_help")}${r.threshold != null && Math.abs(r.threshold - 0.5) > 0.03 ? " " + fill(t("score_from"), { n: Math.round(100 * r.threshold) }) : ""}</p>`);
  },
  askText(id, m) {
    $("#ask").innerHTML = `<h2 class="box-h">${t("your_turn")}</h2><label class="field" for="msg">${t("text_label")}<textarea id="msg" rows="6" maxlength="2000" placeholder="${t("text_ph")}">${esc(m.examples[1])}</textarea></label><p class="help">${t("examples")}</p><div class="ex">${m.examples.map((e, i) => `<button type="button" class="chip" data-i="${i}">${esc(e.slice(0, 34))}…</button>`).join("")}</div>`;
    this.shown = null;
    const run = async () => {
      const text = $("#msg").value.trim(), me = this.next();
      if (!text) { this.mine = null; return this.answer(`<p class="wait">${t("waiting")}</p>`); }
      try { const r = await Predict.message(m.id, text); if (me !== this.turn || this.where !== id) return; this.yesNo(id, m, r); this.proof(id, this.demos[id]); } catch (err) { this.fail("#out", err); }
    };
    $("#msg").addEventListener("input", debounce(run, 300)); $$(".ex button").forEach((b) => b.addEventListener("click", () => { $("#msg").value = m.examples[b.dataset.i]; run(); })); run();
  },
  seen(id, r, extra = "") {
    const s = SIMPLE[id], nm = (l) => T2((s.names || {})[l] || l), top = Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]); this.mine = r.prediction;
    this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big sm"><mark>${esc(fill(T2(s.one), { x: nm(r.prediction) }))}</mark></p>${extra}<p class="help">${t(top[0][1] > 0.8 ? "sure" : "unsure")}</p>${this.bars(Object.fromEntries(top.slice(0, 4).map(([k, v]) => [" " + nm(k), v])))}`);
    this.proof(id, this.demos[id]);
  },
  askBean(id, m, d) {
    let i = 3; const s = SIMPLE[id], nm = (l) => T2(s.names[l] || l), big = Math.max(...d.examples.map((e) => e.x.MajorAxisLength));
    const run = async () => {
      const e = d.examples[i % d.examples.length], k = 130 / big, me = this.next();
      $("#ask").innerHTML = `<h2 class="box-h">${t("bean_t")}</h2><svg class="beanpic" viewBox="0 0 280 200" role="img" aria-label="${t("bean_alt")}"><ellipse cx="140" cy="100" rx="${(k * e.x.MajorAxisLength).toFixed(1)}" ry="${(k * e.x.MinorAxisLength).toFixed(1)}"/></svg><p class="help">${fill(t("bean_size"), { a: Math.round(e.x.MajorAxisLength), b: Math.round(e.x.MinorAxisLength) })}</p><button class="btn primary" id="next">${t("bean_next")} ${ic("arrow")}</button>`;
      $("#next").onclick = () => { i++; run().then(() => $("#next") && $("#next").focus({ preventScroll: true })); };
      try { const r = await Predict.one(m, e.x); if (this.where !== id || me !== this.turn) return; const ok = r.prediction === e.real; this.seen(id, r, `<p class="truth ${ok ? "ok" : "no"}">${ic(ok ? "check" : "warn")} ${fill(t(ok ? "truth_ok" : "truth_no"), { x: nm(e.real) })}</p>`); } catch (err) { this.fail("#out", err); }
    };
    run();
  },
  askImage(id, m) {
    $("#ask").innerHTML = m.draw ? `<h2 class="box-h">${t("draw")}</h2><div class="pad-wrap"><canvas id="pad" width="280" height="280" aria-label="${t("draw")}"></canvas><div class="pad-btns"><button id="padClear" class="btn">${t("clear")}</button></div></div><p class="help">${t("draw_hint")}</p>`
      : `<h2 class="box-h">${t("your_turn")}</h2>${this.dropZone("imgDrop", t("drop_img"), "image/*")}<img id="imgPreview" hidden alt="" /><p class="help">${t("knows")} ${m.classes.map((c) => T2(SIMPLE[id].names[c])).join(", ")}.</p>`;
    const send = async (blob) => {
      const me = this.next();
      try { const r = await Predict.image(m, blob); if (me === this.turn && this.where === id) this.seen(id, r); } catch (err) { if (me === this.turn && $("#out")) this.fail("#out", err); }
    };
    if (!m.draw) return this.bindDrop("imgDrop", (file) => { const p = $("#imgPreview"); p.src = URL.createObjectURL(file); p.alt = file.name; p.hidden = false; this.loading("#out"); send(file); });
    const c = $("#pad"), x = c.getContext("2d"); let down = false, inked = false; const reset = () => { x.fillStyle = "#000"; x.fillRect(0, 0, 280, 280); inked = false; };
    reset(); x.lineCap = x.lineJoin = "round"; x.strokeStyle = "#fff"; x.lineWidth = 18;
    const pos = (e) => { const r = c.getBoundingClientRect(); return [((e.clientX - r.left) * 280) / r.width, ((e.clientY - r.top) * 280) / r.height]; };
    c.onpointerdown = (e) => { down = true; c.setPointerCapture(e.pointerId); x.beginPath(); x.moveTo(...pos(e)); e.preventDefault(); };
    c.onpointermove = (e) => { if (!down) return; x.lineTo(...pos(e)); x.stroke(); inked = true; };
    c.onpointerup = c.onpointercancel = () => { if (down && inked) c.toBlob(send, "image/png"); down = false; };
    $("#padClear").onclick = () => { reset(); this.next(); this.mine = null; this.answer(`<p class="wait">${t("waiting")}</p>`); this.proof(id, this.demos[id]); };
  },
  askMonths(id, m) {
    $("#ask").innerHTML = `<h2 class="box-h">${t("your_turn")}</h2><label class="range" for="months">${t("months")}<input id="months" type="range" min="1" max="24" step="1" value="4" /><output id="mval">4</output></label><p class="help">${t("months_help")}</p>`;
    this.shown = null;
    const run = async () => {
      const n = +$("#months").value, me = this.next(); $("#mval").textContent = n;
      try {
        const r = await Predict.load(m.id); if (me !== this.turn || this.where !== id) return;
        const f = Object.fromEntries(Object.entries(r.forecast).map(([a, v]) => [a, v.slice(0, n)])), k = n - 1, h = r.history.values.slice(-36), pad = Array(h.length).fill(null), th = (v) => v.toLocaleString(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 }), when = (d) => new Date(d + "-15").toLocaleDateString(lang, { month: "long", year: "numeric" }), said = fill(t("fly"), { a: th(f.values[k]), d: when(f.dates[k]) });
        this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big sm"><mark>${said}</mark></p>${this.changed(said)}<p>${fill(t("fly_range"), { a: th(f.lower[k]), b: th(f.upper[k]) })}</p><div class="chart short"><canvas id="c0" role="img" aria-label="${t("forecast")}"></canvas></div>`);
        Charts.series("c0", [...r.history.dates.slice(-36), ...f.dates], [{ kind: "real", label: t("history"), data: h }, { kind: "pred", label: t("forecast"), data: pad.concat(f.values) }, { kind: "high", label: t("ch_range"), data: pad.concat(f.upper) }, { kind: "low", data: pad.concat(f.lower) }]);
      } catch (err) { this.fail("#out", err); }
    };
    $("#months").addEventListener("input", debounce(run, 150)); run();
  },

  /* ---------------- technical details (closed by default) ---------------- */
  tech(m) {
    const table = ["regression", "classification"].includes(m.task), id = m.id, rows = m.features;
    $("#techIn").innerHTML = `<p>${t("algo")}: <b>${esc(m.algo)}</b></p><dl class="metrics">${this.metricList(m.metrics)}</dl><a class="btn" href="${this.colab(m.notebook)}" target="_blank" rel="noopener">${ic("book")}${t("notebook_long")}</a>`;
    if (!table) { $("#many").innerHTML = ""; return; }
    const what = (f) => f.type === "select" ? f.options.map((o) => `<code>${esc(o)}</code>${this.opt(id, f.name, o) !== String(o) ? " " + esc(this.opt(id, f.name, o)) : ""}`).join(", ") : f.type === "town" ? t("b_town") : f.min != null && f.max != null ? fill(t("b_between"), { a: f.min.toLocaleString(lang), b: f.max.toLocaleString(lang) }) : t("b_number");
    $("#many").innerHTML = `<details class="tech"><summary>${t("batch")}</summary><p>${fill(t("b_same"), { n: rows.length })}</p>
      <div class="tbl"><table class="need"><thead><tr><th>${t("b_col")}</th><th>${t("b_mean")}</th><th>${t("b_vals")}</th></tr></thead><tbody>${rows.map((f) => `<tr><td><code>${esc(f.name)}</code></td><td>${esc(this.label(id, f.name))}</td><td><div class="vals">${what(f)}</div></td></tr>`).join("")}<tr><td><code>${esc(m.target)}</code></td><td>${t("b_target")}</td><td>${t("b_optional")}</td></tr></tbody></table></div>
      <div class="cta"><button class="btn primary" id="tryFile">${t("b_try")}</button><a class="btn" href="${m.sample}" download>${ic("down")}${t("sample")}</a></div>${this.dropZone("csvDrop", t("drop_csv"), ".csv,.tsv,.txt,text/csv")}<p class="help">${t("b_other")} <a href="#/advanced">${t("dev_b")}</a>.</p><div id="csvOut" role="status"></div></details>`;
    const open = (name, blob) => this.batch(m, name, blob).catch((err) => this.fail("#csvOut", err));
    this.bindDrop("csvDrop", (file) => open(file.name, file));
    $("#tryFile").onclick = async () => { this.loading("#csvOut"); try { const r = await fetch(m.sample); if (!r.ok) throw new Error(r.status); open(m.sample.split("/").pop(), await r.blob()); } catch (err) { this.fail("#csvOut", err); } };
  },

  metricName(k) { return k.replace(/_pct/, " %").replace(/_/g, " "); },
  fmtMetric(k, v) {
    if (typeof v !== "number") return esc(v);
    if (/accuracy|F1|AUC|R2|AP\d|precision|recall/i.test(k)) return /R2$/.test(k) ? v.toFixed(3) : (v * 100).toFixed(1) + "%";
    if (/pct/i.test(k)) return v.toFixed(2) + "%";
    return Math.abs(v) >= 1000 ? v.toLocaleString(lang, { maximumFractionDigits: 0 }) : v.toFixed(3);
  },
  metricList(mt = {}) {
    const e = Object.entries(mt).filter(([k, v]) => typeof v === "number" && !/threshold|train_images/.test(k));
    return e.length ? e.map(([k, v]) => `<div><dt>${esc(this.metricName(k))}</dt><dd>${this.fmtMetric(k, v)}</dd></div>`).join("") : "<div><dd>—</dd></div>";
  },

  bars(probs) {
    const e = Object.entries(probs || {}).sort((a, b) => b[1] - a[1]);
    return `<div class="bars">${e.map(([k, v], i) => `<div class="bar ${i === 0 ? "top" : ""}"><span class="lbl" title="${esc(k)}">${esc(k)}</span>
      <span class="track"><span class="fill" style="--w:${(v * 100).toFixed(1)}%"></span></span><span class="pc">${Math.round(v * 100)} %</span></div>`).join("")}</div>`;
  },

  renderCsv(m, r) {
    const cols = r.preview.length ? Object.keys(r.preview[0]) : [];
    const mt = { ...r.metrics }; const conf = mt.confusion; delete mt.confusion;
    let html = `<div class="row3"><div class="box"><div class="box-title"><span>${t("computed")}</span></div>
        <div class="big">${r.n_rows} <span class="unit">${t("rows")}</span></div>${r.bad ? `<p class="note warn">${ic("warn")}<span>${fill(t("b_bad"), { n: r.bad })} ${esc(r.first)}</span></p>` : ""}${r.cut ? `<p class="help">${t("b_cut")}</p>` : ""}
        <dl class="metrics" style="margin:12px 0 0">${this.metricList(mt)}</dl></div>`;
    if (conf) {
      const max = Math.max(...conf.matrix.flat(), 1);
      html += `<div class="box tbl"><div class="box-title"><span>${t("confusion")}</span></div><table class="cm"><tr><td></td>${conf.labels.map((l) => `<th>${esc(l)}</th>`).join("")}</tr>
        ${conf.matrix.map((row, i) => `<tr><th>${esc(conf.labels[i])}</th>${row.map((v) => { const a = v / max; return `<td style="background:color-mix(in srgb, var(--hi) ${Math.round(8 + 85 * a)}%, transparent);color:${a > .4 ? "var(--on-hi)" : "inherit"}">${v}</td>`; }).join("")}</tr>`).join("")}</table></div>`;
    } else html += "<div></div>";
    html += `</div><div class="box tbl"><div class="box-title"><span>${t("preview")}</span></div>
      <table><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
      <tbody>${r.preview.slice(0, 100).map((row) => `<tr>${cols.map((c) => `<td class="${c === "prediction" ? "pred" : ""}">${esc(row[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    $("#csvOut").innerHTML = html;
  },

  /* ---------------- helpers ---------------- */
  dropZone(id, label, accept) {
    return `<label id="${id}" class="drop">${ic("upload")}<span>${label}</span><input type="file" accept="${accept}" /></label>`;
  },
  bindDrop(id, cb) {
    const z = $("#" + id), inp = $("input", z);
    inp.addEventListener("change", () => inp.files[0] && cb(inp.files[0]));
    ["dragenter", "dragover"].forEach((ev) => z.addEventListener(ev, (e) => { e.preventDefault(); z.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => z.addEventListener(ev, (e) => { e.preventDefault(); z.classList.remove("drag"); }));
    z.addEventListener("drop", (e) => e.dataTransfer.files[0] && cb(e.dataTransfer.files[0]));
  },
  /* a CSV as text -> column names and rows */
  parse(text) {
    text = text.replace(/^\ufeff/, ""); const head = text.split(/\r?\n/, 1)[0], sep = [",", ";", "\t"].sort((a, b) => head.split(b).length - head.split(a).length)[0], rows = []; let row = [], v = "", q = false;
    for (const c of text.replace(/\r/g, "") + "\n") { if (q) { if (c === '"') q = false; else v += c; } else if (c === '"') q = true; else if (c === sep || c === "\n") { row.push(v.trim()); v = ""; if (c === "\n") { if (row.some(Boolean)) rows.push(row); row = []; } } else v += c; }
    const cols = rows.shift() || []; return { cols, rows, comma: sep !== "," };
  },
  /* many rows with a ready-made model: it only knows its own columns, so first find them in the file */
  async batch(m, name, blob) {
    if (blob.size > 5e6) throw new Error(fill(t("e_too_big"), { mb: 5 })); const { cols, rows, comma } = this.parse(await blob.text()), id = m.id, near = (x) => Predict.plain(x), out = $("#csvOut"); if (!rows.length) throw new Error(t("e_empty"));
    const known = (f) => [f, ...((SIMPLE[id].f || {})[f] || []), ...(f === m.target ? SIMPLE[id].value || [] : [])].map(near), find = (f) => cols.find((c) => c === f) || cols.find((c) => known(f).includes(near(c))) || "";
    const need = m.features.map((f) => f.name), pick = Object.fromEntries([...need, m.target].map((f) => [f, find(f)])), hits = need.filter((f) => pick[f]).length, must = (f) => !m.features.find((x) => x.name === f).only_if;
    const lab = `<button class="btn" id="toLab">${t("b_lab")} ${ic("arrow")}</button>`, bindLab = () => { $("#toLab").onclick = () => { Lab.waiting = { name, blob }; location.hash = "#/advanced"; }; };
    if (!hits) { out.innerHTML = `<div class="note warn">${ic("warn")}<div><p><b>${t("b_none")}</b></p><p>${fill(t("b_none_d"), { a: esc(cols.slice(0, 8).join(", ")), b: need.join(", ") })}</p>${lab}</div></div>`; return bindLab(); }
    if (need.some((f) => !pick[f] && must(f))) {        // some names differ: ask, never guess in silence
      const free = () => cols;
      out.innerHTML = `<form class="box match"><h3>${t("b_match")}</h3><p>${fill(t("b_match_d"), { n: hits, k: need.length })}</p><div class="form">${need.map((f) => `<label class="field">${esc(this.label(id, f))} <code>${esc(f)}</code><select data-f="${esc(f)}"><option value="">${t("b_missing")}</option>${free().map((c) => `<option ${c === pick[f] ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`).join("")}</div><p class="err" id="lack" role="alert"></p><div class="cta"><button class="btn primary">${t("b_go")}</button>${lab}</div></form>`; bindLab();
      const f0 = $("form.match"); f0.onsubmit = (e) => { e.preventDefault(); $$("[data-f]", f0).forEach((x) => (pick[x.dataset.f] = x.value)); const lack = need.filter((f) => !pick[f] && must(f)), twice = need.filter((f) => pick[f] && need.some((g) => g !== f && pick[g] === pick[f]));
        if (lack.length || twice.length) { $("#lack").textContent = lack.length ? fill(t("b_lack"), { x: lack.join(", ") }) : fill(t("b_twice"), { x: pick[twice[0]] }); return; } this.score(m, cols, rows, comma, pick).catch((err) => this.fail("#csvOut", err)); }; return;
    }
    await this.score(m, cols, rows, comma, pick);
  },
  async score(m, cols, rows, comma, pick) {
    const model = await Predict.load(m.id), id = m.id, at = (r, f) => { const i = cols.indexOf(pick[f]); return i < 0 ? "" : r[i] ?? ""; }, isNum = new Set(m.features.filter((f) => f.type === "number").map((f) => f.name)), some = rows.slice(0, 5000);
    /* the file may use the words of the page ("Appartement") instead of the codes ("flat") */
    const codes = {}; m.features.forEach((f) => { if (f.type === "select") { codes[f.name] = {}; f.options.forEach((o) => (((SIMPLE[id].o || {})[f.name] || {})[o] || []).forEach((w) => (codes[f.name][Predict.plain(w)] = o))); } });
    const clean = (f, v) => isNum.has(f) && comma ? v.replace(",", ".") : codes[f] && Predict.plain(v) in codes[f] ? codes[f][Predict.plain(v)] : v;
    const done = some.map((r) => { const row = Object.fromEntries(m.features.map((f) => [f.name, clean(f.name, at(r, f.name))])); try { return { row, prediction: Predict.row(model, m, row).prediction }; } catch (e) { if (!e.problems) throw e; return { row, bad: this.why(id, m, e.problems[0], row) }; } });
    const ok = done.map((d, i) => ({ ...d, y: at(some[i], m.target) })).filter((d) => !d.bad), withY = ok.filter((d) => d.y !== ""), metrics = {}, n = withY.length;
    if (pick[m.target] && n) {
      if (m.task === "regression") { const y = withY.map((d) => Number(comma ? d.y.replace(",", ".") : d.y)); if (y.every(Number.isFinite)) { const e = withY.map((d, i) => d.prediction - y[i]), mean = y.reduce((a, b) => a + b, 0) / n, sq = e.reduce((a, b) => a + b * b, 0); Object.assign(metrics, { MAE: e.reduce((a, b) => a + Math.abs(b), 0) / n, RMSE: Math.sqrt(sq / n), R2: 1 - sq / y.reduce((a, b) => a + (b - mean) ** 2, 0) }); } }
      else { const real = withY.map((d) => (m.labels || {})[d.y] || d.y), labels = [...new Set([...real, ...withY.map((d) => d.prediction)])].sort(), mat = labels.map((a) => labels.map((b) => real.filter((x, i) => x === a && withY[i].prediction === b).length)); metrics.accuracy = real.filter((x, i) => x === withY[i].prediction).length / n; if (labels.length <= 12) metrics.confusion = { labels, matrix: mat }; }
    }
    this.renderCsv(m, { n_rows: ok.length, bad: done.length - ok.length, cut: rows.length > some.length, metrics, first: (done.find((d) => d.bad) || {}).bad, preview: done.slice(0, 100).map((d) => ({ prediction: d.bad ? "–" : typeof d.prediction === "number" ? Charts.num(d.prediction, m.unit) : d.prediction, ...(d.bad ? { "?": d.bad } : done.some((x) => x.bad) ? { "?": "" } : {}), ...d.row })) });
  },
  loading(sel) { $(sel).innerHTML = `<p class="wait"><span class="spin"></span>…</p>`; },
  fail(sel, err) { $(sel).innerHTML = `<p class="err"><b>${t("error")}:</b> ${esc(err.message || err)}</p>`; },
};

App.init();
