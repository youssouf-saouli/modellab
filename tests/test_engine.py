"""Tests of the advanced mode's engine. Run: python -m pytest tests -q"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web/lab"))
import engine  # noqa: E402

S = ROOT / "web/lab/samples"
CASES = [("flat_rents.csv", "monthly_rent", "regression", "tree"), ("gym_members.csv", "left_the_gym", "classification", "tree"),
         ("messy_deliveries.csv", "Late", "classification", "linear"), ("cafe_visitors.csv", "visitors", "forecast", "neighbours")]


def go(file, target, task, model, lang="en"):
    lab = engine.Lab(); lab.load((S / file).read_bytes(), file); i = lab.inspect(target)
    assert i["task"] == task
    return lab, i, lab.train(target, task, model, i["drop"], i["date"], lang)


@pytest.mark.parametrize("file,target,task,model", CASES)
def test_full_path_and_exported_notebook_gives_the_same_numbers(file, target, task, model, tmp_path):
    lab, _, r = go(file, target, task, model, "fr")
    assert r["scores"][-1]["id"] == "baseline" or r["scores"][0]["error"] < next(s["error"] for s in r["scores"] if s["id"] == "baseline")
    assert {s["id"] for s in r["scores"]} >= {"baseline", "linear", "tree", "forest", "boosting", "neighbours"}
    nb = lab.notebook(); code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code"); ast.parse(code)
    assert sum(len(c.get("outputs", [])) > 0 for c in nb["cells"]) >= 7
    script = tmp_path / "nb.py"; script.write_text("import matplotlib; matplotlib.use('agg')\n" + code + "\nimport json; print('RESULT', json.dumps({k: float(v) for k, v in result.items()}))")
    out = subprocess.run([sys.executable, script.name], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-1500:]
    again = json.loads(out.stdout.split("RESULT ")[1])
    assert again == pytest.approx(r["test"], rel=1e-6)
    assert (tmp_path / "predictions.csv").exists() and len(lab.predictions().splitlines()) == r["n_test"] + 1


def test_messy_file_is_understood():
    lab = engine.Lab(); info = lab.load((S / "messy_deliveries.csv").read_bytes()); kinds = {c["name"]: c["kind"] for c in info["columns"]}
    assert info["rows"] == 535 and info["duplicates"] >= 10
    assert kinds["Distance km"] == kinds["Price"] == "number" and kinds["Order date"] == "date" and kinds["Order no"] == "id" and kinds["Country"] == "constant"
    assert set(lab.df["City"].dropna().str.lower()) == {"paris", "lyon", "lille"} and lab.df["City"].nunique() == 3
    i = lab.inspect("Late"); codes = {(x["code"], x.get("column")) for x in i["issues"]}
    assert ("leak", "Days late") in codes and ("constant", "Country") in codes and "Days late" in i["drop"]


def test_switching_model_does_not_redo_the_comparison():
    lab, _, r = go(*CASES[0]); calls = []; lab.progress = lambda *a: calls.append(a); r2 = lab.choose(r["best"])
    assert r["advice"] == "switch" and r2["advice"] == "keep" and r2["scores"] == r["scores"] and not calls and r2["test"]["error"] < r["test"]["error"]


def test_tiny_gap_means_keep_your_choice():
    rng = np.random.default_rng(0); x = rng.normal(size=400); df = pd.DataFrame({"x": x, "z": rng.normal(size=400), "y_value": 3 * x + rng.normal(size=400)})
    lab = engine.Lab(); lab.load(df.to_csv(index=False).encode()); r = lab.train("y_value", "regression", "linear"); assert r["advice"] == "keep" and r["useful"]


def test_noise_is_called_useless():
    rng = np.random.default_rng(1); df = pd.DataFrame(rng.normal(size=(300, 4)), columns=["a", "b", "c", "score"]); lab = engine.Lab(); lab.load(df.to_csv(index=False).encode()); assert not lab.train("score", "regression", "forest")["useful"]


@pytest.mark.parametrize("raw,code", [(b"", "empty"), (b"PK\x03\x04abc", "excel"), (b"%PDF-1.7 ...", "not_text"), (b'{"a": 1}', "not_csv"), (b"name\nx\ny\n", "one_column"), (b"a,b\n1,2\n3,4\n", "few_rows"),
                                      (("a,b\n" + "1,2\n" * 5).encode("utf-16"), "not_text"), (b"x" * 20_000_001, "too_big"), (("c" + ",c".join(map(str, range(120))) + "\n" + (",".join(["1"] * 120) + "\n") * 40).encode(), "many_columns")])
def test_bad_files_get_a_clear_code(raw, code):
    engine.LAB = engine.Lab(); assert json.loads(engine.call("load", {"raw": raw}))["error"] == code


def test_bad_targets_get_a_clear_code():
    n = 60; df = pd.DataFrame({"name": [f"person {i}" for i in range(n)], "same": 1, "v": range(0, 2 * n, 2)}); lab = engine.Lab(); lab.load(df.to_csv(index=False).encode())
    for t, code in (("name", "target_text"), ("same", "target_constant"), ("nope", "no_target")):
        with pytest.raises(engine.LabError) as e: lab.inspect(t)
        assert e.value.code == code


def test_numbers_in_all_forms():
    ns = {}; exec(engine.READ, ns); f = lambda sep, *v: ns["convert"](pd.Series(v, dtype=object), sep).tolist()
    assert f(";", "1.234,5", "2,5") == [1234.5, 2.5] and f(",", "1,234", "12,000") == [1234, 12000] and f(";", "1 200 €", "15 %") == [1200, 15] and f(",", "01234", "75001") == ["01234", "75001"]
    assert ns["convert"](pd.Series(["03/04/2025", "25/12/2025"]), ",")[0] == pd.Timestamp("2025-04-03") and ns["convert"](pd.Series(["03/04/2025", "12/25/2025"]), ",")[0] == pd.Timestamp("2025-03-04")


def test_strange_names_are_safe():
    df = pd.DataFrame({'a"b\'; import os #': range(80), "=cmd()": ["=1+1", "ok"] * 40, "the {target}": np.arange(80) * 2.0 + np.random.default_rng(0).normal(size=80) * 9}); lab = engine.Lab(); lab.load(df.to_csv(index=False).encode(), "../../x'.csv")
    i = lab.inspect("the {target}"); lab.train("the {target}", "regression", "linear", i["drop"]); nb = lab.notebook(); [ast.parse(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; assert "'=1+1" in lab.predictions()
