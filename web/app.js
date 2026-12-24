/* ModelLab front-end — vanilla JS, no build step. */
const REPO = "yous-ai/modellab";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const debounce = (fn, ms) => { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; };

const I18N = { en: {}, fr: {} };
let lang = localStorage.getItem("lang") || (navigator.language || "en").slice(0, 2);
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
    Charts.clear(); this.where = id === "advanced" ? "lab" : id === "notebooks" ? id : SIMPLE[id] ? id : "home";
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
      <div class="q-head"><h1 class="display-sm">${esc(T2(s.q))}</h1><p class="lede">${esc(T2(s.d))}</p>${s.warn ? `<p class="note warn">${ic("warn")}<span>${esc(T2(s.warn))}</span></p>` : ""}</div>
      ${s.experiment ? "" : `<div class="bench"><section class="box" id="ask" aria-label="${t("your_turn")}"></section><section class="box readout" id="out" aria-live="polite"><p class="wait">${t("waiting")}</p></section></div>`}
      <section class="proof" aria-labelledby="pT"><h2 id="pT">${t("proof")}</h2><p class="proof-s" id="proofS"></p><div id="proof"></div></section>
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
      const e = d.points.map(([r, p]) => Math.abs(p - r) / Math.abs(r)).sort((a, b) => a - b), q = (x) => Math.max(1, Math.round(100 * e[Math.min(e.length - 1, Math.floor(x * e.length))]));
      say.textContent = fill(t("say_values"), { n: N(d.n), many, a: q(0.5), b: q(0.8) }) + (d.n < 30 ? " " + t("say_few") : "");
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
      const real = d.real.slice(d.start), pad = Array(d.start).fill(null), err = (g) => Math.round((100 * sum(real.map((r, i) => Math.abs(g(i) - r) / r))) / real.length);
      say.textContent = fill(t("say_series"), { n: d.pred.length, a: err((i) => d.pred[i]), b: err((i) => d.real[d.start - 12 + (i % 12)]) }); box.innerHTML = canvas("c1", "tall") + `<p class="help">${t("read_series")}</p>`;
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

  /* ---------------- asking ---------------- */
  answer(html) { $("#out").innerHTML = html; },
  next() { return (this.turn = (this.turn || 0) + 1); },     // only the latest question may show its answer
  fields(id, m) {
    const s = SIMPLE[id];
    return m.features.map((f, i) => {
      const [en, fr, conv] = (s.f || {})[f.name] || [f.name, f.name], k = conv && lang === "fr" ? conv.k : 1, v = (x) => (k === 1 ? x : Math.round(x / k)), at = `id="f${i}" data-k="${k}"`;
      const box = f.type === "select" ? `<select ${at}>${f.options.map((o) => `<option value="${esc(o)}" ${o == f.default ? "selected" : ""}>${esc(T2(((s.o || {})[f.name] || {})[o]) || o)}</option>`).join("")}</select>`
        : `<input ${at} type="number" inputmode="decimal" value="${v(f.default)}" step="any" ${f.min != null ? `min="${v(f.min)}"` : ""} ${f.max != null ? `max="${v(f.max)}"` : ""} />`;
      return `<label class="field" for="f${i}">${esc(lang === "fr" ? fr : en)}${box}</label>`;
    }).join("");
  },
  askForm(id, m) {
    const s = SIMPLE[id];
    $("#ask").innerHTML = `<form id="form" novalidate><h2 class="box-h">${t("your_turn")}</h2><div class="form">${this.fields(id, m)}<button class="btn primary">${t("ask")} ${ic("arrow")}</button></div></form>`;
    const run = async (jump) => {
      const row = {}, me = this.next(); let bad = null;
      m.features.forEach((f, i) => { const e = $("#f" + i); if (f.type !== "number") return (row[f.name] = e.value); const no = e.value.trim() === "" || !e.checkValidity(); e.setAttribute("aria-invalid", no); if (no) bad = bad || e; row[f.name] = Number(e.value) * Number(e.dataset.k); });
      if (bad) { const [a, b] = [bad.min, bad.max]; return this.answer(`<p class="err">${a !== "" && b !== "" ? fill(t("bad_range"), { x: bad.parentElement.firstChild.textContent, a, b }) : t("bad_field")}</p>`); }
      try {
        const r = await Predict.one(m.id, row); if (me !== this.turn || this.where !== id) return;
        const d = this.demos[id];
        if (m.task === "regression") {
          this.mine = r.prediction; let range = "";
          if (d) { const q = d.points.map(([a, p]) => a / p).sort((a, b) => a - b), at = (x) => r.prediction * q[Math.min(q.length - 1, Math.floor(q.length * x))]; if (d.n >= 30) range = `<p>${fill(t("between"), { a: Charts.num(at(0.1), m.unit), b: Charts.num(at(0.9), m.unit), v: T2(s.value) })}</p>`; }
          this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big"><mark>${Charts.num(r.prediction, m.unit)}</mark></p>${range}`);
        } else this.yesNo(id, m, r);
        this.proof(id, d); if (jump && innerWidth < 960) $("#out").scrollIntoView({ block: "center" });
      } catch (err) { this.fail("#out", err); }
    };
    $("#form").addEventListener("submit", (e) => { e.preventDefault(); run(true); }); $("#form").addEventListener("input", debounce(() => run(), 300)); run();
  },
  yesNo(id, m, r) {
    const s = SIMPLE[id], yes = m.labels["1"], p = r.probabilities[yes], n = Math.round(p * 100); this.mine = p;
    this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big sm"><mark>${esc(T2(s.ans[r.prediction === yes ? 1 : 0]))}</mark></p><p>${t("score")} <b>${n} / 100</b></p><div class="gauge" aria-hidden="true"><i style="--w:${n}%"></i></div><p class="help">${t("score_help")}${r.threshold != null && Math.abs(r.threshold - 0.5) > 0.03 ? " " + fill(t("score_from"), { n: Math.round(100 * r.threshold) }) : ""}</p>`);
  },
  askText(id, m) {
    $("#ask").innerHTML = `<h2 class="box-h">${t("your_turn")}</h2><label class="field" for="msg">${t("text_label")}<textarea id="msg" rows="6" maxlength="2000" placeholder="${t("text_ph")}">${esc(m.examples[1])}</textarea></label><p class="help">${t("examples")}</p><div class="ex">${m.examples.map((e, i) => `<button type="button" class="chip" data-i="${i}">${esc(e.slice(0, 34))}…</button>`).join("")}</div>`;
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
      try { const r = await Predict.one(m.id, e.x); if (this.where !== id || me !== this.turn) return; const ok = r.prediction === e.real; this.seen(id, r, `<p class="truth ${ok ? "ok" : "no"}">${ic(ok ? "check" : "warn")} ${fill(t(ok ? "truth_ok" : "truth_no"), { x: nm(e.real) })}</p>`); } catch (err) { this.fail("#out", err); }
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
    $("#ask").innerHTML = `<h2 class="box-h">${t("your_turn")}</h2><label class="range" for="months">${t("months")}<input id="months" type="range" min="6" max="60" step="6" value="24" /><output id="mval">24</output></label><p class="help">${t("months_help")}</p>`;
    const run = async () => {
      const n = $("#months").value, me = this.next(); $("#mval").textContent = n;
      try {
        const r = await Predict.load(m.id); if (me !== this.turn || this.where !== id) return;
        const f = Object.fromEntries(Object.entries(r.forecast).map(([a, v]) => [a, v.slice(0, n)])), k = n - 1, h = r.history.values.slice(-36), pad = Array(h.length).fill(null), th = (v) => Math.round(v).toLocaleString(lang);
        this.answer(`<h2 class="box-h">${t("answer")}</h2><p class="big sm"><mark>${fill(t("fly"), { a: th(f.values[k]), d: f.dates[k] })}</mark></p><p>${fill(t("fly_range"), { a: th(f.lower[k]), b: th(f.upper[k]) })}</p><div class="chart short"><canvas id="c0" role="img" aria-label="${t("forecast")}"></canvas></div>`);
        Charts.series("c0", [...r.history.dates.slice(-36), ...f.dates], [{ kind: "real", label: t("history"), data: h }, { kind: "pred", label: t("forecast"), data: pad.concat(f.values) }, { kind: "high", label: t("ch_range"), data: pad.concat(f.upper) }, { kind: "low", data: pad.concat(f.lower) }]);
      } catch (err) { this.fail("#out", err); }
    };
    $("#months").addEventListener("input", debounce(run, 150)); run();
  },

  /* ---------------- technical details (closed by default) ---------------- */
  tech(m) {
    const table = ["regression", "classification"].includes(m.task);
    $("#techIn").innerHTML = `<p>${t("algo")}: <b>${esc(m.algo)}</b></p><dl class="metrics">${this.metricList(m.metrics)}</dl><a class="btn" href="${this.colab(m.notebook)}" target="_blank" rel="noopener">${ic("book")}${t("notebook_long")}</a>
      ${table ? `<h3>${t("batch")}</h3>${this.dropZone("csvDrop", t("drop_csv"), ".csv,text/csv")}<p class="help">${esc(t("csv_help").replace("{t}", m.target || "-"))} ${m.sample ? `<a href="https://raw.githubusercontent.com/${REPO}/main/${m.sample}" target="_blank" rel="noopener">${t("sample")}</a>` : ""}</p><div id="csvOut"></div>` : ""}`;
    if (table) this.bindDrop("csvDrop", async (file) => { this.loading("#csvOut"); try { this.renderCsv(m, await this.batch(m, await file.text())); } catch (err) { this.fail("#csvOut", err); } });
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
        <div class="big">${r.n_rows} <span class="unit">${t("rows")}</span></div>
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
  /* score a whole CSV with a ready-made model, on this computer */
  async batch(m, text) {
    const head = text.slice(0, text.indexOf("\n")), sep = [";", "\t", ","].sort((a, b) => head.split(b).length - head.split(a).length)[0], rows = []; let row = [], v = "", q = false;
    for (const c of text.replace(/^\ufeff/, "") + "\n") { if (q) { if (c === '"') q = false; else v += c; } else if (c === '"') q = true; else if (c === sep || c === "\n") { row.push(v.trim()); v = ""; if (c === "\n") { if (row.some(Boolean)) rows.push(row); row = []; } } else v += c; }
    const cols = rows.shift() || []; if (!rows.length) throw new Error(t("e_empty"));
    const data = rows.slice(0, 5000).map((r) => Object.fromEntries(cols.map((c, i) => [c, r[i]]))), model = await Predict.load(m.id), pred = data.map((r) => Predict.row(model, r).prediction), y = data.map((r) => r[m.target]), metrics = {}, n = data.length;
    if (cols.includes(m.target)) {
      if (m.task === "regression") { const e = y.map((a, i) => pred[i] - Number(a)), mean = y.reduce((a, b) => a + Number(b), 0) / n, sq = e.reduce((a, b) => a + b * b, 0); Object.assign(metrics, { MAE: e.reduce((a, b) => a + Math.abs(b), 0) / n, RMSE: Math.sqrt(sq / n), R2: 1 - sq / y.reduce((a, b) => a + (Number(b) - mean) ** 2, 0) }); }
      else { const real = y.map((a) => (m.labels || {})[a] || a), labels = [...new Set([...real, ...pred])].sort(), M = labels.map((a) => labels.map((b) => real.filter((x, i) => x === a && pred[i] === b).length)), f1 = labels.map((_, i) => (2 * M[i][i]) / (M[i].reduce((a, b) => a + b, 0) + M.reduce((a, x) => a + x[i], 0) || 1)); Object.assign(metrics, { accuracy: M.reduce((a, x, i) => a + x[i], 0) / n, F1_macro: f1.reduce((a, b) => a + b, 0) / labels.length, confusion: { labels, matrix: M } }); }
    }
    return { n_rows: n, metrics, preview: data.slice(0, 200).map((r, i) => ({ prediction: m.task === "regression" ? Math.round(pred[i] * 100) / 100 : pred[i], ...r })) };
  },
  loading(sel) { $(sel).innerHTML = `<p class="wait"><span class="spin"></span>…</p>`; },
  fail(sel, err) { $(sel).innerHTML = `<p class="err"><b>${t("error")}:</b> ${esc(err.message || err)}</p>`; },
};

App.init();
