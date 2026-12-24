"""The optional API must give the same answers as the website, without TensorFlow."""
import io
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from api.main import app  # noqa: E402
from api.schema import MODELS  # noqa: E402

api = TestClient(app)


@pytest.mark.parametrize("name", [k for k, v in MODELS.items() if v["task"] in ("regression", "classification")])
def test_table_models(name):
    row = {f["name"]: f["default"] for f in MODELS[name]["features"]}
    r = api.post(f"/api/predict/{name}", json={"rows": [row]})
    assert r.status_code == 200 and "prediction" in r.json()["results"][0]


def test_images_without_tensorflow():
    img = Image.new("L", (280, 280)); ImageDraw.Draw(img).line([(140, 40), (140, 240)], fill=255, width=20)
    b = io.BytesIO(); img.save(b, "PNG")
    r = api.post("/api/image/mnist_mlp", files={"file": ("one.png", b.getvalue(), "image/png")}).json()
    assert r["prediction"] == "1"
    b = io.BytesIO(); Image.fromarray(np.full((50, 80, 3), 120, "uint8")).save(b, "PNG")
    r = api.post("/api/image/cifar10_cnn", files={"file": ("grey.png", b.getvalue(), "image/png")}).json()
    assert abs(sum(r["probabilities"].values()) - 1) < 0.01
    assert "tensorflow" not in sys.modules


def test_text_and_forecast():
    r = api.post("/api/text/sms_spam", json={"text": "WINNER! Claim your free prize now, call 09061701461"}).json()
    assert r["prediction"] == MODELS["sms_spam"]["labels"]["1"]
    assert len(api.get("/api/forecast/flights_sarima?months=12").json()["forecast"]["values"]) == 12


def test_a_file_with_an_impossible_row():
    csv = "town,kind,living_area,rooms,land_area,price\nNantes (44),flat,65,3,0,230000\nNantes (44),flat,20,9,0,90000\n"
    r = api.post("/api/evaluate/home_prices", files={"file": ("f.csv", csv, "text/csv")}).json()
    assert r["n_rows"] == 2 and r["impossible_rows"] == 1 and r["preview"][1]["prediction"] is None and r["metrics"]["MAE"] > 0
    assert api.post("/api/evaluate/home_prices", files={"file": ("f.csv", "a,b\n1,2\n", "text/csv")}).status_code == 422
