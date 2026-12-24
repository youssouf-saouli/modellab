"""An impossible answer is refused, in Python and in the browser code, and never gets a prediction."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.prepare import find_town, problems, ready  # noqa: E402
from api.schema import MODELS  # noqa: E402

HOME = {"town": "Nantes (44)", "kind": "flat", "living_area": 65, "rooms": 3, "land_area": 0}
DAY = {"temperature": 5, "month": "Jan", "day": "working day"}
JOB = {"job": "38", "sector": "JZ", "region": "11", "size": "50-99", "contract": "permanent"}
SHIP = {"Pclass": 3, "Sex": "male", "Age": 29, "SibSp": 0, "Parch": 0, "Fare": 14.45, "Embarked": "S"}
BEAN = {f["name"]: f["default"] for f in MODELS["drybean_classifier"]["features"]}

CASES = [  # model, row, codes expected
    ("home_prices", HOME, []),
    ("home_prices", {**HOME, "town": "nantes 44"}, []),
    ("home_prices", {**HOME, "town": "44109"}, []),
    ("home_prices", {**HOME, "land_area": ""}, []),                                   # no land asked for a flat
    ("home_prices", {**HOME, "kind": "house", "land_area": ""}, ["empty"]),
    ("home_prices", {**HOME, "town": "Atlantis"}, ["town"]),
    ("home_prices", {**HOME, "town": ""}, ["empty"]),
    ("home_prices", {**HOME, "living_area": 20, "rooms": 9}, ["per"]),
    ("home_prices", {**HOME, "living_area": 390, "rooms": 1}, ["per"]),
    ("home_prices", {**HOME, "living_area": -5}, ["range"]),
    ("home_prices", {**HOME, "living_area": "big"}, ["not_number"]),
    ("home_prices", {**HOME, "kind": "castle"}, ["option"]),
    ("electricity", DAY, []),
    ("electricity", {**DAY, "month": "Aug", "temperature": -5}, ["range_by"]),
    ("electricity", {**DAY, "month": "Jan", "temperature": 30}, ["range_by"]),
    ("job_pay", JOB, []),
    ("job_pay", {**JOB, "job": "69", "sector": "KZ"}, ["pairs"]),                     # a farm worker in a bank
    ("job_pay", {**JOB, "sector": "LZ", "contract": "civil servant"}, ["pairs"]),     # a civil servant in an estate agency
    ("titanic_logreg", SHIP, []),
    ("titanic_logreg", {**SHIP, "Age": None}, []),                                    # the real list has unknown ages
    ("titanic_logreg", {**SHIP, "Fare": 400}, ["range_by"]),                          # 3rd class never cost 400 pounds
    ("titanic_logreg", {**SHIP, "Pclass": "3.0", "Sex": "Male"}, []),
    ("drybean_classifier", BEAN, []),
    ("drybean_classifier", {**BEAN, "MinorAxisLength": 900}, ["not_less"]),
]


@pytest.mark.parametrize("name,row,codes", CASES)
def test_rules(name, row, codes):
    assert [p["code"] for p in problems(MODELS[name], row)] == codes


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_browser_agrees_and_never_answers_an_impossible_row():
    js = """const P=require('./web/predict.js'),fs=require('fs'),S=Object.fromEntries(JSON.parse(fs.readFileSync('web/models/site.json')).models.map(m=>[m.id,m]));
    console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(([n,r])=>{const m=JSON.parse(fs.readFileSync(`web/models/${n}.json`));
    let p=null;try{p=P.row(m,S[n],r).prediction}catch(e){if(!e.problems)throw e} return [P.problems(S[n],m,r),p]})))"""
    r = subprocess.run(["node", "-e", js], cwd=ROOT, input=json.dumps([c[:2] for c in CASES]), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    for (name, row, codes), (found, answer) in zip(CASES, json.loads(r.stdout)):
        assert found == json.loads(json.dumps(problems(MODELS[name], row))), (name, row)
        assert (answer is None) == bool(codes), (name, row, answer)


def test_towns():
    assert find_town("Nantes") == find_town("NANTES (44)") == find_town("44109") == "44109"
    assert find_town("Saint-Denis") is None                                           # several towns: the department is needed
    assert find_town("saint denis 93") == "93066" and find_town("") is None


def test_calculated_columns():
    r = ready(MODELS["electricity"], {**DAY, "temperature": "5"}); assert (r["cold"], r["hot"]) == (10, 0)
    assert ready(MODELS["home_prices"], {**HOME, "land_area": 900})["land_area"] == 0  # land is ignored for a flat


def test_a_home_with_one_more_square_metre_is_never_cheaper():
    joblib = pytest.importorskip("joblib"); import pandas as pd
    model = joblib.load(ROOT / "api/models/home_prices.joblib")
    X = pd.DataFrame([ready(MODELS["home_prices"], {**HOME, "living_area": a}) for a in range(25, 300)])
    assert (pd.Series(model.predict(X)).diff().dropna() >= -1e-6).all()


def test_every_example_file_can_be_used():
    import csv
    for name, spec in MODELS.items():
        if "sample" not in spec: continue
        with open(ROOT / "web" / spec["sample"], encoding="utf-8") as f: rows = list(csv.DictReader(f))
        assert len(rows) >= 30 and spec["target"] in rows[0], name
        assert sum(bool(problems(spec, r)) for r in rows) <= 2, name
