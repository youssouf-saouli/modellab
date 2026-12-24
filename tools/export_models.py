"""Turn the models trained by the notebooks into files a browser can run, and check that nothing changed.

    python tools/export_models.py        needs TensorFlow (notebooks/requirements.txt) for the two image networks

Writes web/models/: one JSON per table or text model, two ONNX networks, the 24-month forecast, site.json (texts and scores), and the example files of web/samples/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from api.main import forecast_months  # noqa: E402
from api.prepare import problems, ready, towns  # noqa: E402
from api.schema import LIBRARY, MODELS  # noqa: E402

SRC, OUT = ROOT / "api/models", ROOT / "web/models"; OUT.mkdir(exist_ok=True)


def columns(pre):
    """The preparation step (fill, scale, one column per category) as plain data."""
    out = []
    for _, t, names in pre.transformers_:
        if isinstance(t, str): continue
        steps = [s for _, s in t.steps] if hasattr(t, "steps") else [t]; kinds = {type(s).__name__: s for s in steps}; hot, sc, im = kinds.get("OneHotEncoder"), kinds.get("StandardScaler"), kinds.get("SimpleImputer")
        for i, c in enumerate(names):
            if hot is None: out.append({"name": c, "kind": "number", "fill": float(im.statistics_[i]) if im else 0, "mean": float(sc.mean_[i]), "scale": float(sc.scale_[i])}); continue
            rare = hot.infrequent_categories_[i] if hot.min_frequency else None; cats = [x for x in hot.categories_[i]]; rare = [str(x) for x in rare] if rare is not None else None; keep = [str(x) for x in cats if rare is None or str(x) not in rare]
            drop = [] if hot.drop_idx_ is None or hot.drop_idx_[i] is None else [int(hot.drop_idx_[i])]
            out.append({"name": c, "kind": "category", "fill": str(im.statistics_[i]) if im else "", "values": keep, "dropped": drop, **({"rare": rare} if rare else {})})
    return out


def model(est):
    n = type(est).__name__; cls = {"classes": [str(c) for c in est.classes_]} if hasattr(est, "classes_") else {}
    if n in ("LinearRegression", "LogisticRegression"): return {"type": "linear", "coef": np.atleast_2d(est.coef_).tolist(), "intercept": np.atleast_1d(est.intercept_).tolist(), **cls}
    if n.startswith("HistGradientBoosting"):
        t = [[[int(x) for x in p.nodes["feature_idx"]], [float(x) for x in p.nodes["num_threshold"]], [0 if l else int(x) for x, l in zip(p.nodes["left"], p.nodes["is_leaf"])], [int(x) for x in p.nodes["right"]], [float(x) if l else 0 for x, l in zip(p.nodes["value"], p.nodes["is_leaf"])]] for (p,) in est._predictors]
        return {"type": "trees", "start": float(np.ravel(est._baseline_prediction)[0]), "trees": t, **cls}
    if n == "SVC": return {"type": "svm", "gamma": float(est._gamma), "vectors": est.support_vectors_.tolist(), "coef": est._dual_coef_.tolist(), "intercept": est._intercept_.tolist(), "count": est.n_support_.tolist(), "probA": est._probA.tolist(), "probB": est._probB.tolist(), **cls}
    raise TypeError(f"no exporter for {n}")


def short(d):   # 9 significant digits are plenty, except where a tree compares: there, a rounded limit could change the side
    return {k: v if k in ("trees", "mean", "scale") else short(v) for k, v in d.items()} if isinstance(d, dict) else [short(v) for v in d] if isinstance(d, list) else float(f"{d:.9g}") if isinstance(d, float) else d
def save(name, d): d = short(d); f = OUT / f"{name}.json"; f.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False)); return f.stat().st_size


def tables():
    for name, spec in MODELS.items():
        if not spec["file"].endswith(".joblib") or spec["task"] == "forecast": continue
        obj = joblib.load(SRC / spec["file"]); thr = obj["threshold"] if isinstance(obj, dict) else None; pipe = obj["model"] if isinstance(obj, dict) else obj; log = hasattr(pipe, "regressor_"); pipe = pipe.regressor_ if log else pipe
        if spec["task"] == "text":
            v, c = pipe[0], pipe[1]; assert v.analyzer == "char_wb" and v.sublinear_tf; o = {"type": "text", "ngram": list(v.ngram_range), "vocab": {k: int(i) for k, i in sorted(v.vocabulary_.items(), key=lambda t: t[1])}, "idf": v.idf_.tolist(), "coef": c.coef_[0].tolist(), "intercept": float(c.intercept_[0]), "classes": [str(x) for x in c.classes_]}
        else:
            pre, est = pipe[0], pipe[-1]
            cols = columns(pre) if hasattr(pre, "transformers_") else [{"name": f["name"], "kind": "number", "fill": 0, "mean": float(m), "scale": float(s)} for f, m, s in zip(spec["features"], pre.mean_, pre.scale_)]
            o = {"columns": cols, **model(est), **({"log": True} if log else {}), **({"towns": {k: [r["town"], r["department"], int(float(r["house"])), int(float(r["flat"]))] for k, r in towns()[0].items()}} if spec.get("derive", [{}])[0].get("town") else {})}
        o.update({k: spec[k] for k in ("labels",) if k in spec}); o.update({"threshold": thr} if thr is not None else {}); print(f"{name:22s} {save(name, o) / 1000:8.0f} kB")


def forecast():
    d = forecast_months(joblib.load(SRC / "flights_sarima.joblib"), 24); h = d["history"]; h["dates"], h["values"] = h["dates"][-124:], h["values"][-124:]; save("flights_sarima", d)


def samples():
    """Filled example files: rows the models never learned from, with the real answer in the last column."""
    out = ROOT / "web/samples"; rows = {}; name = towns()[0]
    e = pd.read_csv(ROOT / "data/electricity_france_daily.csv"); rows["electricity"] = e[e.date >= "2025-11"].sample(60, random_state=1).sort_values("date")[["date", "temperature", "month", "day", "gwh"]]
    h = pd.read_csv(ROOT / "data/home_sales_france_2025.csv.gz", dtype={"code_commune": str}); h = h[h.month >= "2025-10"].sample(60, random_state=1); h["town"] = [f"{name[c]['town']} ({name[c]['department']})" for c in h.code_commune]; rows["home_prices"] = h[["town", "kind", "living_area", "rooms", "land_area", "price"]]
    from sklearn.model_selection import train_test_split
    j = pd.read_csv(ROOT / "data/jobs_france_2023.csv.gz", dtype=str); y = (j.net_pay_bracket >= "20").astype(int); t = train_test_split(j, y, test_size=.2, stratify=y, random_state=42)[1]; t = t.assign(above_2500=y[t.index]).sample(200, random_state=1); rows["job_pay"] = t[["job", "sector", "region", "size", "contract", "above_2500"]]
    for k, d in rows.items(): d.to_csv(out / f"{k}.csv", index=False); left = sum(bool(problems(MODELS[k], r)) for r in d.to_dict("records")); print("sample", k, len(d), "rows,", left, "refused by the rules"); assert left <= 2


def networks():
    import onnxruntime as ort
    from tensorflow import keras
    rep = {}
    for name, data in (("mnist_mlp", keras.datasets.mnist), ("cifar10_cnn", keras.datasets.cifar10)):
        net = keras.models.load_model(SRC / f"{name}.keras"); (_, _), (X, y) = data.load_data(); X = X.astype("float32") / (255 if name == "mnist_mlp" else 1); y = y.ravel(); a = net.predict(X, verbose=0, batch_size=256)
        net = keras.Sequential([keras.Input(net.input_shape[1:]), *[l for l in net.layers if not type(l).__name__.startswith(("Random", "Dropout"))]]); net(X[:1])   # those layers only act during training
        net.export(str(OUT / f"{name}.onnx"), format="onnx", verbose=False); s = ort.InferenceSession(OUT / f"{name}.onnx", providers=["CPUExecutionProvider"]); b = np.concatenate([s.run(None, {s.get_inputs()[0].name: X[i:i + 250]})[0] for i in range(0, len(X), 250)])
        rep[name] = {"test images": len(X), "largest difference": float(np.abs(a - b).max()), "same answer": int((a.argmax(1) == b.argmax(1)).sum()), "accuracy Keras": float((a.argmax(1) == y).mean()), "accuracy ONNX": float((b.argmax(1) == y).mean()), "kB": round((OUT / f"{name}.onnx").stat().st_size / 1000)}
        assert rep[name]["largest difference"] < 1e-3 and rep[name]["accuracy Keras"] == rep[name]["accuracy ONNX"], rep; print(name, rep[name])


def site():
    m = json.loads((SRC / "metrics.json").read_text()); lib = [{"notebook": n["notebook"], "title": n["title"], "score": {"name": n["score"], "value": m[n["id"]][n["score"]], "baseline": m[n["id"]][n["base"]]} if n["id"] in m else None} for n in LIBRARY]
    save("site", {"models": [{"id": k, **{x: y for x, y in v.items() if x not in ("file", "icon")}, "metrics": m.get(k, {})} for k, v in MODELS.items()], "library": lib})


def check():
    """The JavaScript predictor must give scikit-learn's answers on random and on incomplete rows."""
    rng, cases, want = np.random.default_rng(0), {}, {}
    for name, spec in MODELS.items():
        if spec["task"] not in ("regression", "classification", "text"): continue
        obj = joblib.load(SRC / spec["file"]); mdl = obj["model"] if isinstance(obj, dict) else obj
        if spec["task"] == "text": rows = pd.read_csv(ROOT / "data/sms_spam.csv.gz").text.sample(400, random_state=0).tolist() + ["", "é £5 !!", "  a  b ", "x", "\u00a0nbsp\there"]; X = rows
        else:
            codes = list(towns()[0]); pick = lambda f: codes[rng.integers(len(codes))] if f["type"] == "town" else rng.choice(np.array(f["options"], object)) if f["type"] == "select" else round(float(rng.uniform(f["min"] or 0, f["max"] if f["max"] else (f["default"] or 1) * 2.5)), 4 if 0 < (f["default"] or 0) < 5 else 1)
            rows = []
            while len(rows) < 300:                                              # random rows, without the impossible ones
                r = {f["name"]: pick(f) for f in spec["features"]}
                if not problems(spec, r): rows.append(r)
            if spec.get("optional"): [r.update({rng.choice(spec["optional"]): None}) for r in rows[:40]]
            X = pd.DataFrame([ready(spec, r) for r in rows])
            for f in spec["features"]:
                if f["type"] == "select" and isinstance(f["options"][0], str): X[f["name"]] = X[f["name"]].astype(object).where(X[f["name"]].notna(), np.nan)
        cases[name] = json.loads(pd.Series(rows).to_json(orient="values")) if spec["task"] == "text" else json.loads(json.dumps(rows, default=lambda v: v.item())); want[name] = (mdl.predict(X) if spec["task"] == "regression" else mdl.predict_proba(X)).tolist()
    js = "const P=require('./web/predict.js'),fs=require('fs');const c=JSON.parse(fs.readFileSync(0)),S=Object.fromEntries(JSON.parse(fs.readFileSync('web/models/site.json')).models.map(m=>[m.id,m]));const o={};for(const n in c){const m=JSON.parse(fs.readFileSync(`web/models/${n}.json`));o[n]=c[n].map(r=>{const x=typeof r==='string'?P.text(m,r):P.row(m,S[n],r);return x.probabilities?Object.values(x.probabilities):x.prediction})}console.log(JSON.stringify(o))"
    r = subprocess.run(["node", "-e", js], cwd=ROOT, input=json.dumps(cases), capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]; got = json.loads(r.stdout)
    for n in cases: a, b = np.array(got[n], float), np.array(want[n], float); d = np.abs(a - b) / (np.abs(b) if b.ndim == 1 else 1); print(f"{n:22s} {len(a)} rows, largest difference {d.max():.1e}{' (relative)' if b.ndim == 1 else ''}"); assert d.max() < 1e-6, n


if __name__ == "__main__":
    tables(); forecast(); site(); samples(); check()
    networks() if "--no-images" not in sys.argv else None
