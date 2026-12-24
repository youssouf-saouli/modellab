"""ModelLab API (optional) - the same models, for scripts and other apps.

The website does not use it: there, the models run in the visitor's browser.
Run locally:  uvicorn api.main:app --port 8000   (from the repo root)
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel, Field
from sklearn import metrics as skm

from .prepare import problems, ready
from .schema import LIBRARY, MODELS as SCHEMA

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
WEB_DIR = ROOT.parent / "web"
ONNX_DIR = WEB_DIR / "models"      # the image networks are shared with the website

app = FastAPI(title="ModelLab API", version="1.0.0",
              description="Machine-learning models by Youssouf SAOULI: regression, classification, neural networks, computer vision, time series.")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ loading
def model_path(spec: dict) -> Path:
    f = Path(spec["file"])
    return ONNX_DIR / f"{f.stem}.onnx" if f.suffix == ".keras" else MODEL_DIR / f


@lru_cache(maxsize=None)
def load(name: str):
    spec = SCHEMA[name]
    path = model_path(spec)
    if not path.exists():
        raise HTTPException(503, f"Model file {spec['file']} missing — run the notebook {spec['notebook']} first.")
    if path.suffix == ".onnx":     # 40 times lighter in memory than loading TensorFlow for two small networks
        import onnxruntime as ort
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return joblib.load(path)


def all_metrics() -> dict:
    f = MODEL_DIR / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def get_spec(name: str) -> dict:
    if name not in SCHEMA:
        raise HTTPException(404, f"Unknown model '{name}'. Available: {list(SCHEMA)}")
    return SCHEMA[name]


# ------------------------------------------------------------------ core prediction
def predict_df(name: str, df: pd.DataFrame) -> list[dict]:
    """One answer per row. A row with an impossible answer gets {"impossible": [...]} and no prediction."""
    spec = get_spec(name)
    missing = [f["name"] for f in spec["features"] if f["name"] not in df.columns and not f.get("only_if")]
    if missing:
        raise HTTPException(422, f"Missing columns: {missing}")
    rows = df.to_dict("records"); bad = [problems(spec, r) for r in rows]
    good = [ready(spec, r) for r, b in zip(rows, bad) if not b]
    said = iter(answers(spec, load(name), pd.DataFrame(good)) if good else [])
    return [{"impossible": b} if b else next(said) for b in bad]


def answers(spec: dict, obj, X: pd.DataFrame) -> list[dict]:
    for f in spec["features"]:
        if f["type"] == "select" and isinstance(f["options"][0], str) and f["name"] in X:
            X[f["name"]] = X[f["name"]].astype(object).where(X[f["name"]].notna(), np.nan)
    if spec["task"] == "regression":
        return [{"prediction": round(float(p), 2)} for p in obj.predict(X)]
    model, thr = (obj["model"], obj["threshold"]) if isinstance(obj, dict) else (obj, None)
    proba = model.predict_proba(X); classes = [str(c) for c in model.classes_]; labels = spec.get("labels", {}); out = []
    for row in proba:
        idx = int(row[1] >= thr) if thr is not None else int(row.argmax())
        out.append({"prediction": labels.get(classes[idx], classes[idx]),
                    "probabilities": {labels.get(c, c): round(float(p), 4) for c, p in zip(classes, row)}})
    return out


class Rows(BaseModel):
    rows: list[dict]


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models")
def list_models():
    m = all_metrics()
    return [{"id": k, **{x: v[x] for x in v if x != "file"}, "metrics": m.get(k, {}),
             "available": model_path(v).exists()} for k, v in SCHEMA.items()]


@app.post("/api/predict/{name}")
def predict(name: str, body: Rows):
    if get_spec(name)["task"] in ("image", "forecast", "text"):
        raise HTTPException(400, "Use /api/image, /api/text or /api/forecast for this model.")
    return {"model": name, "results": predict_df(name, pd.DataFrame(body.rows))}


@app.post("/api/evaluate/{name}")
async def evaluate(name: str, file: UploadFile = File(...)):
    """Upload a CSV: get a prediction per row, plus metrics if the target column is present."""
    spec = get_spec(name)
    if spec["task"] not in ("regression", "classification"):
        raise HTTPException(400, "This model does not take a CSV file.")
    raw = await file.read()
    if len(raw) > 5_000_000:
        raise HTTPException(413, "CSV too large (max 5 MB).")
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"Could not read CSV: {e}")
    df = df.head(5000)
    res = predict_df(name, df)
    ok = np.array(["prediction" in r for r in res]); preds = [r.get("prediction") for r in res]
    target, scores = spec.get("target"), {}
    if target and target in df.columns and ok.any():
        y = df[target][ok]; preds_ok = [p for p in preds if p is not None]
        if spec["task"] == "regression":
            yp = np.array(preds_ok, dtype=float)
            scores = {"MAE": skm.mean_absolute_error(y, yp), "RMSE": skm.mean_squared_error(y, yp) ** 0.5, "R2": skm.r2_score(y, yp)}
        else:
            ymap = spec.get("target_map")
            y_true = y.astype(str).map(lambda v: (ymap or {}).get(v, spec.get("labels", {}).get(v, v)))
            scores = {"accuracy": skm.accuracy_score(y_true, preds_ok),
                      "F1_macro": skm.f1_score(y_true, preds_ok, average="macro")}
            labs = sorted(set(y_true) | set(preds_ok))
            scores["confusion"] = {"labels": labs, "matrix": skm.confusion_matrix(y_true, preds_ok, labels=labs).tolist()}
        scores = {k: (round(float(v), 4) if not isinstance(v, dict) else v) for k, v in scores.items() if isinstance(v, dict) or np.isfinite(v)}   # one single row has no R2
    preview = df.head(200).copy()
    preview.insert(0, "prediction", preds[:200])
    return {"model": name, "n_rows": len(df), "impossible_rows": int((~ok).sum()), "metrics": scores,
            "preview": json.loads(preview.to_json(orient="records"))}


@app.post("/api/image/{name}")
async def image(name: str, file: UploadFile = File(...)):
    spec = get_spec(name)
    if spec["task"] != "image":
        raise HTTPException(400, "This model does not take images.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
    except Exception:  # noqa: BLE001
        raise HTTPException(422, "Not a valid image.")
    size = spec["input_size"]
    if spec["channels"] == 1:
        g = ImageOps.grayscale(img)
        arr = np.asarray(g, dtype="float32")
        if arr.mean() > 127:  # dark digit on white paper -> MNIST style (white on black)
            g = ImageOps.invert(g)
        g = ImageOps.autocontrast(g)
        bbox = g.point(lambda p: 255 if p > 60 else 0).getbbox()
        if bbox:  # crop to the digit and centre it in a 20x20 box like MNIST
            g = g.crop(bbox)
            w, h = g.size; s = 20 / max(w, h)
            g = g.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
            canvas = Image.new("L", (28, 28)); canvas.paste(g, ((28 - g.size[0]) // 2, (28 - g.size[1]) // 2))
            a = np.asarray(canvas, dtype="float32")  # shift so the centre of mass is in the middle (MNIST convention)
            ys, xs = np.nonzero(a)
            if len(xs):
                w8 = a[ys, xs]; cy, cx = (ys * w8).sum() / w8.sum(), (xs * w8).sum() / w8.sum()
                a = np.roll(np.roll(a, int(round(14 - cy)), axis=0), int(round(14 - cx)), axis=1)
            g = Image.fromarray(a.astype("uint8")).filter(ImageFilter.GaussianBlur(0.5))
        else:
            g = g.resize((size, size))
        x = (np.asarray(g, dtype="float32") / 255.0)[None, ...]
    else:
        x = np.asarray(ImageOps.fit(img.convert("RGB"), (size, size), Image.LANCZOS), dtype="float32")[None, ...]
    net = load(name)
    probs = net.run(None, {net.get_inputs()[0].name: x})[0][0]
    classes = spec["classes"]
    top = np.argsort(probs)[::-1]
    return {"model": name, "prediction": classes[top[0]],
            "probabilities": {classes[i]: round(float(probs[i]), 4) for i in top}}


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/api/library")
def library():
    """Notebooks without a live model, with their saved scores."""
    m = all_metrics()
    return [{"notebook": n["notebook"], "title": n["title"],
             "score": {"name": n["score"], "value": m[n["id"]][n["score"]], "baseline": m[n["id"]][n["base"]]} if n["id"] in m else None}
            for n in LIBRARY]


@app.post("/api/text/{name}")
def text(name: str, body: Text):
    spec = get_spec(name)
    if spec["task"] != "text":
        raise HTTPException(400, "This model does not take text.")
    obj = load(name)
    p = float(obj["model"].predict_proba([body.text])[0, 1])
    lab = spec["labels"]
    return {"model": name, "prediction": lab[str(int(p >= obj["threshold"]))], "threshold": round(obj["threshold"], 3),
            "probabilities": {lab["1"]: round(p, 4), lab["0"]: round(1 - p, 4)}}


@app.get("/api/forecast/{name}")
def forecast(name: str, months: int = 12):
    spec = get_spec(name)
    if spec["task"] != "forecast":
        raise HTTPException(400, "Not a forecasting model.")
    return {"model": name, **forecast_months(load(name), max(1, min(months, 24)))}


def forecast_months(obj: dict, months: int) -> dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    hist = obj["history"]; y = np.log(hist); y[slice(*obj["gap"])] = np.nan      # the COVID months are marked as missing
    level = (y.index >= obj["gap"][0]).astype(float) if obj["new_level"] else None
    res = SARIMAX(y, exog=level, order=obj["order"], seasonal_order=obj["seasonal_order"]).filter(obj["params"])
    fc = res.get_forecast(months, exog=np.ones(months) if obj["new_level"] else None)
    mean, ci = np.exp(fc.predicted_mean), np.exp(fc.conf_int(alpha=0.05))
    return {"unit": "million passengers", "history": {"dates": [d.strftime("%Y-%m") for d in hist.index], "values": hist.round(3).tolist()},
            "forecast": {"dates": [d.strftime("%Y-%m") for d in mean.index], "values": mean.round(3).tolist(),
                         "lower": ci.iloc[:, 0].round(3).tolist(), "upper": ci.iloc[:, 1].round(3).tolist()}}


# ------------------------------------------------------------------ the website, served by the same process
if WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/{fname:path}", include_in_schema=False)
    def static_root(fname: str):
        f = (WEB_DIR / fname).resolve()
        if f.is_file() and WEB_DIR.resolve() in f.parents:
            return FileResponse(f)
        raise HTTPException(404)
