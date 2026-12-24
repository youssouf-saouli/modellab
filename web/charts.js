/* Charts shared by the simple and the advanced mode (Chart.js). */
const Charts = {
  live: [],
  clear() { this.live.forEach((c) => c.destroy()); this.live = []; },
  css(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); },
  soft(n, pct) { return this.css(n) + Math.round(pct * 2.55).toString(16).padStart(2, "0"); },
  async ready() { for (let i = 0; i < 80 && !window.Chart; i++) await new Promise((r) => setTimeout(r, 100)); return !!window.Chart; },
  async draw(id, cfg) {
    if (!(await this.ready())) { const e = document.getElementById(id); if (e) e.parentElement.innerHTML = `<p class="muted">${t("chart_off")}</p>`; return null; }
    const el = document.getElementById(id); if (!el) return null;
    const old = Chart.getChart(el); if (old) { old.destroy(); this.live = this.live.filter((c) => c !== old); }
    Chart.defaults.locale = lang; Chart.defaults.font.family = "'JetBrains Mono', monospace"; Chart.defaults.color = this.css("--muted"); Chart.defaults.borderColor = this.css("--line");
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    cfg.options = { maintainAspectRatio: false, animation: calm ? false : { duration: 400 }, animations: { x: { duration: 0 } }, ...cfg.options };
    const c = new Chart(el, cfg); this.live.push(c); return c;
  },
  num(v, unit = "") { const a = Math.abs(v), s = Number(v).toLocaleString(lang, { maximumFractionDigits: a >= 100 ? 0 : a >= 1 ? 1 : 3 }); return unit ? (lang === "fr" || !"$€".includes(unit) ? `${s} ${unit}` : `${unit}${s}`) : s; },

  /* real value across, predicted value up; the visitor's own prediction is a line */
  values(id, points, { unit = "", x, y, mine } = {}) {
    const all = points.flat().concat(mine != null ? [mine] : []), lo = Math.min(...all), hi = Math.max(...all), m = (hi - lo) * 0.04, a = lo - m, b = hi + m;
    const line = (label, data, color, dash = []) => ({ type: "line", label, data, borderColor: color, borderWidth: 2, borderDash: dash, pointRadius: 0, pointStyle: "line" });
    const sets = [{ type: "scatter", label: t("ch_seen"), data: points.map(([r, p]) => ({ x: r, y: p })), backgroundColor: this.soft("--ink", 45), pointRadius: points.length > 200 ? 3 : 5 }, line(t("ch_perfect"), [{ x: a, y: a }, { x: b, y: b }], this.css("--muted"), [5, 5])];
    if (mine != null) sets.push(line(t("ch_mine"), [{ x: a, y: mine }, { x: b, y: mine }], this.css("--acc")), { type: "scatter", label: "", data: [{ x: mine, y: mine }], pointStyle: "rectRot", pointRadius: 10, backgroundColor: this.css("--hi"), borderColor: this.css("--acc"), borderWidth: 3 });
    const f = (v) => this.num(v, unit), ax = (text) => ({ type: "linear", min: a, max: b, title: { display: true, text }, ticks: { callback: f, maxTicksLimit: 6, includeBounds: false } });
    return this.draw(id, { data: { datasets: sets }, options: { scales: { x: ax(x || t("ch_real")), y: ax(y || t("ch_pred")) },
      plugins: { legend: { position: "bottom", labels: { filter: (i) => i.text, usePointStyle: true, pointStyleWidth: 18 } }, tooltip: { filter: (i) => i.datasetIndex === 0, callbacks: { label: (c) => `${t("real")}: ${f(c.raw.x)} · ${t("predicted")}: ${f(c.raw.y)}` } } } } });
  },
  /* for each real answer: how many right, how many wrong */
  classes(id, labels, table, highlight = -1) {
    const right = table.map((r, i) => r[i]), wrong = table.map((r, i) => r.reduce((a, b) => a + b, 0) - r[i]);
    const taken = (i) => table[i].map((n, j) => [n, j]).filter(([n, j]) => n && j !== i).sort((p, q) => q[0] - p[0]).slice(0, 3).map(([n, j]) => `${t("ch_taken")} ${labels[j]}: ${n}`);
    return this.draw(id, { type: "bar", data: { labels, datasets: [{ label: t("ch_right"), data: right, backgroundColor: labels.map((l, i) => (i === highlight ? this.css("--hi") : this.soft("--ink", 65))), borderColor: this.css("--ink"), borderWidth: 1 }, { label: t("ch_wrong"), data: wrong, backgroundColor: this.css("--acc") }] },
      options: { indexAxis: "y", scales: { x: { stacked: true, title: { display: true, text: t("ch_count") }, ticks: { precision: 0, maxTicksLimit: 6 } }, y: { stacked: true, title: { display: true, text: t("ch_truth") }, grid: { display: false } } }, plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { afterBody: (c) => taken(c[0].dataIndex) } } } } });
  },
  /* real line, predicted line, and the range */
  series(id, dates, sets) {
    const st = { real: { borderColor: this.css("--ink"), borderWidth: 2 }, pred: { borderColor: this.css("--acc"), borderWidth: 2.5 }, naive: { borderColor: this.css("--muted"), borderWidth: 1.5, borderDash: [4, 4] }, high: { borderColor: "transparent", backgroundColor: this.soft("--hi", 45), fill: "+1" }, low: { borderColor: "transparent" } };
    return this.draw(id, { type: "line", data: { labels: dates, datasets: sets.map((s) => ({ ...st[s.kind], label: s.label || "", data: s.data, pointRadius: 0 })) }, options: { interaction: { mode: "index", intersect: false }, scales: { x: { ticks: { maxTicksLimit: 7, maxRotation: 0 } } }, plugins: { legend: { position: "bottom", labels: { filter: (i) => i.text, boxWidth: 14 } }, tooltip: { filter: (i) => i.dataset.label && i.raw != null } } } });
  },
  /* people with a similar score: how many really were a "yes" */
  scores(id, bins, mine) {
    return this.draw(id, { type: "bar", data: { labels: bins.map((_, i) => `${i * 10}-${i * 10 + 10}`), datasets: [{ data: bins.map(([n, k]) => (n ? (100 * k) / n : null)), backgroundColor: bins.map((_, i) => (i === mine ? this.css("--hi") : this.soft("--ink", 35))), borderColor: bins.map((_, i) => this.css(i === mine ? "--acc" : "--ink")), borderWidth: bins.map((_, i) => (i === mine ? 3 : 1)) }] },
      options: { scales: { x: { title: { display: true, text: t("ch_score") }, grid: { display: false } }, y: { min: 0, max: 100, title: { display: true, text: t("ch_really") }, ticks: { callback: (v) => v + " %" } } }, plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${bins[c.dataIndex][1]} / ${bins[c.dataIndex][0]}` } } } } });
  },
};
