/* Runs the trained models in the visitor's browser. No server.
   Tables and text: the numbers learned by scikit-learn, saved as JSON by tools/export_models.py, replayed here.
   Images: the Keras networks saved as ONNX, run by ONNX Runtime Web (downloaded only on the two image pages). */
const Predict = (() => {
  const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/", cache = {};
  const sigmoid = (x) => 1 / (1 + Math.exp(-x)), sum = (a) => a.reduce((x, y) => x + y, 0), softmax = (a) => { const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = sum(e); return e.map((v) => v / s); };
  const base = () => (typeof window === "undefined" ? "" : "models/");
  const load = (id) => (cache[id] = cache[id] || fetch(`${base()}${id}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).catch((e) => { delete cache[id]; throw e; }));

  /* one row {column: value} -> the list of numbers the model expects: fill holes, scale, one column per category */
  function features(m, row) {
    const out = [];
    for (const c of m.columns) {
      let v = row[c.name];
      if (c.kind === "number") { v = v === "" || v == null ? NaN : Number(v); if (Number.isNaN(v)) v = c.fill; out.push((v - c.mean) / c.scale); }
      else {
        if (v === "" || v == null) v = c.fill; v = String(v); const i = c.values.indexOf(v);
        c.values.forEach((_, j) => { if (!c.dropped.includes(j)) out.push(i === j ? 1 : 0); }); if (c.rare) out.push(c.rare.includes(v) ? 1 : 0);
      }
    }
    return out;
  }
  const dot = (w, x) => { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * x[i]; return s; };
  /* a tree: at node i go left if x[feature] <= threshold, until a leaf */
  const trees = (m, x) => { let s = m.start; for (const [f, t, l, r, v] of m.trees) { let i = 0; while (l[i]) i = x[f[i]] <= t[i] ? l[i] : r[i]; s += v[i]; } return s; };

  /* support vector machine with probabilities: one duel per pair of classes, then the shares that fit all duels best (Wu, Lin and Weng, as in LIBSVM) */
  function svm(m, x) {
    const k = m.classes.length, K = m.vectors.map((v) => { let d = 0; for (let i = 0; i < v.length; i++) d += (v[i] - x[i]) ** 2; return Math.exp(-m.gamma * d); });
    const from = [0]; m.count.forEach((n) => from.push(from[from.length - 1] + n)); const P = m.classes.map(() => Array(k).fill(0)); let p = 0;
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++, p++) {
      let s = m.intercept[p]; for (let a = from[i]; a < from[i + 1]; a++) s += m.coef[j - 1][a] * K[a]; for (let a = from[j]; a < from[j + 1]; a++) s += m.coef[i][a] * K[a];
      const q = Math.min(Math.max(sigmoid(-(s * m.probA[p] + m.probB[p])), 1e-7), 1 - 1e-7); P[i][j] = q; P[j][i] = 1 - q;
    }
    const Q = P.map((_, i) => P.map((_, j) => (i === j ? sum(P.map((r, a) => (a === i ? 0 : r[i] ** 2))) : -P[j][i] * P[i][j]))); let y = Array(k).fill(1 / k);
    for (let it = 0; it < 100; it++) {
      let Qy = Q.map((r) => dot(r, y)), yQy = dot(y, Qy); if (Math.max(...Qy.map((v) => Math.abs(v - yQy))) < 0.005 / k) break;
      for (let t = 0; t < k; t++) { const d = (-Qy[t] + yQy) / Q[t][t]; y[t] += d; yQy = (yQy + d * (d * Q[t][t] + 2 * Qy[t])) / (1 + d) ** 2; Qy = Qy.map((v, j) => (v + d * Q[t][j]) / (1 + d)); y = y.map((v) => v / (1 + d)); }
    }
    return y;
  }

  /* text: groups of 2 to 5 letters inside words, weighted by how rare they are */
  function grams(m, text) {
    const n = new Map(); text = text.toLowerCase().replace(/\s\s+/g, " ");
    for (const w0 of text.split(/\s+/).filter(Boolean)) { const w = Array.from(` ${w0} `); for (let k = m.ngram[0]; k <= m.ngram[1]; k++) { let o = 0; do { const g = w.slice(o, o + k).join(""); if (g in m.vocab) n.set(m.vocab[g], (n.get(m.vocab[g]) || 0) + 1); o++; } while (o + k <= w.length); if (w.length <= k) break; } }
    let norm = 0, s = 0; for (const [i, c] of n) { const v = (1 + Math.log(c)) * m.idf[i]; norm += v * v; s += v * m.coef[i]; } return m.intercept + (norm ? s / Math.sqrt(norm) : 0);
  }

  function run(m, x) {   // -> a number, or one probability per class
    if (m.type === "linear") { const v = m.coef.map((w, i) => dot(w, x) + m.intercept[i]); return m.classes ? (v.length === 1 ? [1 - sigmoid(v[0]), sigmoid(v[0])] : softmax(v)) : v[0]; }
    if (m.type === "trees") { const v = trees(m, x); return m.classes ? [1 - sigmoid(v), sigmoid(v)] : m.log ? Math.expm1(v) : v; }
    return svm(m, x);
  }
  function label(m, p) {
    const i = m.threshold != null ? (p[1] >= m.threshold ? 1 : 0) : p.indexOf(Math.max(...p)), n = m.classes.map((c) => (m.labels || {})[c] || c);
    return { prediction: n[i], probabilities: Object.fromEntries(n.map((c, j) => [c, p[j]])), threshold: m.threshold };
  }
  /* ---- impossible answers are refused, then the calculated columns are added (same as api/prepare.py) ---- */
  const plain = (t) => String(t).normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  const num = (v) => (v === "" || v == null || !Number.isFinite(Number(v)) ? null : Number(v)), empty = (v) => v == null || String(v).trim() === "" || Number.isNaN(v);
  const names = new WeakMap();
  function findTown(m, v) {
    if (!names.has(m.towns)) { const n = {}; for (const [code, t] of Object.entries(m.towns)) { n[plain(`${t[0]} ${t[1]}`)] = code; const k = plain(t[0]); n[k] = k in n && n[k] !== code ? null : code; } names.set(m.towns, n); }
    v = String(v).trim(); return v.toUpperCase() in m.towns ? v.toUpperCase() : names.get(m.towns)[plain(v)] || null;
  }
  const option = (f, v) => { const x = num(v), s = plain(v); let o = f.options.find((o) => String(o) === String(v) || (x != null && num(o) === x)); return o !== undefined ? o : f.options.find((o) => s && plain(o) === s); };
  const off = (f, r) => Object.entries(f.only_if || {}).some(([k, v]) => String(r[k]) !== v);
  function problems(spec, m, r) {
    const out = [], F = Object.fromEntries(spec.features.map((f) => [f.name, f])), key = (n) => String(option(F[n], r[n]));
    for (const f of spec.features) {
      const x = f.name, v = r[x]; if (off(f, r)) continue;
      if (empty(v)) { if (!(spec.optional || []).includes(x)) out.push({ code: "empty", x }); }
      else if (f.type === "number") { const n = num(v); if (n == null) out.push({ code: "not_number", x }); else if ((f.min != null && n < f.min) || (f.max != null && n > f.max)) out.push({ code: "range", x, min: f.min, max: f.max }); }
      else if (f.type === "town") { if (!findTown(m, v)) out.push({ code: "town", x }); } else if (option(f, v) === undefined) out.push({ code: "option", x });
    }
    if (out.length) return out;
    for (const q of spec.rules || []) {
      if (q.code === "per") { const k = num(r[q.a]) / num(r[q.b]); if (k < q.min || k > q.max) out.push({ code: "per", a: q.a, b: q.b, min: q.min, max: q.max }); }
      else if (q.code === "not_less") { if (num(r[q.a]) < num(r[q.b])) out.push({ code: "not_less", a: q.a, b: q.b }); }
      else if (q.code === "range_by") { const [lo, hi] = q.ranges[key(q.by)], v = num(r[q.x]) ?? 0; if (v < lo || v > hi) out.push({ code: "range_by", x: q.x, by: q.by, min: lo, max: hi }); }
      else if (q.code === "pairs" && !q.allowed[key(q.by)].includes(key(q.x))) out.push({ code: "pairs", x: q.x, by: q.by });
    }
    return out;
  }
  function ready(spec, m, row) {
    const r = {}; for (const f of spec.features) { const v = row[f.name]; r[f.name] = off(f, row) ? 0 : empty(v) ? null : f.type === "number" ? num(v) : f.type === "town" ? findTown(m, v) : option(f, v); }
    for (const d of spec.derive || []) r[d.name] = d.town ? m.towns[r[d.town]][r[d.by] === "house" ? 2 : 3] : d.equals ? +(r[d.from] === d.equals) : d.below != null ? Math.max(0, d.below - r[d.from]) : Math.max(0, r[d.from] - d.above);
    return r;
  }
  /* refuses (throws) when a rule is broken: no caller can get a prediction from an impossible row */
  function row(m, spec, r) {
    const bad = problems(spec, m, r); if (bad.length) { const e = new Error("impossible"); e.problems = bad; throw e; }
    const p = run(m, features(m, ready(spec, m, r))); return m.classes ? label(m, p) : { prediction: p };
  }

  let session = {};
  async function net(id) {
    if (!window.ort) await new Promise((ok, no) => { const s = document.createElement("script"); s.src = ORT + "ort.wasm.min.js"; s.onload = ok; s.onerror = () => no(new Error("ONNX Runtime")); document.head.append(s); });
    ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; return (session[id] = session[id] || ort.InferenceSession.create(`models/${id}.onnx`));
  }
  /* a drawing or photo of a digit, prepared like the training images: white on black, cropped, centred on its weight */
  function digit(img) {
    const w = img.width, h = img.height, g = new Float32Array(w * h); let mean = 0; for (let i = 0; i < w * h; i++) { g[i] = 0.299 * img.data[4 * i] + 0.587 * img.data[4 * i + 1] + 0.114 * img.data[4 * i + 2]; mean += g[i] / (w * h); }
    if (mean > 127) for (let i = 0; i < g.length; i++) g[i] = 255 - g[i]; let lo = 255, hi = 0; for (const v of g) { lo = Math.min(lo, v); hi = Math.max(hi, v); } let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const v = (g[y * w + x] = hi > lo ? ((g[y * w + x] - lo) * 255) / (hi - lo) : 0); if (v > 60) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } }
    const out = new Float32Array(784); if (x1 < 0) return out; const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = Math.max(bw, bh) / 20, tw = Math.max(1, Math.round(bw / s)), th = Math.max(1, Math.round(bh / s)), a = new Float32Array(784), ox = (28 - tw) >> 1, oy = (28 - th) >> 1; let m = 0, mx = 0, my = 0;
    for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { let v = 0, n = 0; for (let yy = Math.floor(y * s); yy < Math.max((y + 1) * s, Math.floor(y * s) + 1); yy++) for (let xx = Math.floor(x * s); xx < Math.max((x + 1) * s, Math.floor(x * s) + 1); xx++) if (yy < bh && xx < bw) { v += g[(y0 + yy) * w + x0 + xx]; n++; } v = n ? v / n : 0; a[(oy + y) * 28 + ox + x] = v; m += v; mx += v * (ox + x); my += v * (oy + y); }
    const dx = Math.round(14 - mx / m), dy = Math.round(14 - my / m); for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const X = x - dx, Y = y - dy; if (X >= 0 && Y >= 0 && X < 28 && Y < 28) out[y * 28 + x] = a[Y * 28 + X] / 255; } return out;
  }
  async function image(spec, blob) {
    const bmp = await createImageBitmap(blob), c = document.createElement("canvas"), x = c.getContext("2d", { willReadFrequently: true }); let input;
    if (spec.channels === 1) { const k = Math.min(1, 280 / Math.max(bmp.width, bmp.height)); c.width = Math.max(1, bmp.width * k); c.height = Math.max(1, bmp.height * k); x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.drawImage(bmp, 0, 0, c.width, c.height); input = [digit(x.getImageData(0, 0, c.width, c.height)), [1, 28, 28]]; }
    else {   // centre square, made smaller by halves so that thin details are averaged and not skipped
      const s = Math.min(bmp.width, bmp.height); let cur = bmp, sx = (bmp.width - s) / 2, sy = (bmp.height - s) / 2, n = s; const step = (to) => { const d = document.createElement("canvas"); d.width = d.height = to; const g = d.getContext("2d", { willReadFrequently: true }); g.imageSmoothingQuality = "high"; g.drawImage(cur, sx, sy, n, n, 0, 0, to, to); cur = d; sx = sy = 0; n = to; return g; };
      while (n > 64) step(Math.max(32, Math.floor(n / 2))); const px = step(32).getImageData(0, 0, 32, 32).data, f = new Float32Array(3072); for (let i = 0; i < 1024; i++) for (let j = 0; j < 3; j++) f[3 * i + j] = px[4 * i + j]; input = [f, [1, 32, 32, 3]];
    }
    const s = await net(spec.id), o = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", ...input) }), p = Array.from(o[s.outputNames[0]].data), i = p.indexOf(Math.max(...p));
    return { prediction: spec.classes[i], probabilities: Object.fromEntries(spec.classes.map((k, j) => [k, p[j]])) };
  }
  const text = (m, s) => { const p = sigmoid(grams(m, s)); return label(m, [1 - p, p]); };
  return { load, row, problems, plain, findTown, text, image, one: async (spec, r) => row(await load(spec.id), spec, r), message: async (id, s) => text(await load(id), s) };
})();
if (typeof module !== "undefined") module.exports = Predict;
