"""What happens to a row before the model sees it: refuse impossible answers, then add the calculated columns.

web/predict.js does the same in the browser. tests/test_rules.py checks that both agree.
"""
import csv
import math
import unicodedata
from functools import lru_cache

from .schema import DATA


def plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


@lru_cache(maxsize=1)
def towns():
    """INSEE code -> row, and every accepted way to write a town -> its code (None when two towns share the name)."""
    with open(DATA / "home_towns_france.csv", encoding="utf-8") as f:
        rows = {r["code_commune"]: r for r in csv.DictReader(f)}
    names = {}
    for code, r in rows.items():
        for n in (code, plain(f"{r['town']} {r['department']}")):
            names[n] = code
        n = plain(r["town"]); names[n] = None if n in names and names[n] != code else code
    return rows, names


def find_town(value):
    rows, names = towns(); v = str(value).strip()
    return v.upper() if v.upper() in rows else names.get(plain(v))


def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def problems(spec, row):
    """Why this row cannot be answered: a list of {code, fields…}. Empty list: fine."""
    out, optional = [], spec.get("optional", []); skip = {f["name"] for f in spec["features"] if any(str(row.get(k)) != v for k, v in f.get("only_if", {}).items())}
    for f in spec["features"]:
        n = f["name"]; v = row.get(n)
        if n in skip: continue
        if v is None or str(v).strip() == "" or v != v:
            if n not in optional: out.append({"code": "empty", "x": n})
        elif f["type"] == "number":
            x = number(v)
            if x is None: out.append({"code": "not_number", "x": n})
            elif (f["min"] is not None and x < f["min"]) or (f["max"] is not None and x > f["max"]): out.append({"code": "range", "x": n, "min": f["min"], "max": f["max"]})
        elif f["type"] == "town":
            if find_town(v) is None: out.append({"code": "town", "x": n})
        elif _option(f, v) is None: out.append({"code": "option", "x": n})
    if out: return out
    for r in spec.get("rules", []):
        if r["code"] == "per":
            q = number(row[r["a"]]) / number(row[r["b"]])
            if not r["min"] <= q <= r["max"]: out.append({"code": "per", "a": r["a"], "b": r["b"], "min": r["min"], "max": r["max"]})
        elif r["code"] == "not_less" and number(row[r["a"]]) < number(row[r["b"]]): out.append({"code": "not_less", "a": r["a"], "b": r["b"]})
        elif r["code"] == "range_by":
            lo, hi = r["ranges"][_key(spec, r["by"], row)]
            if not lo <= number(row[r["x"]]) <= hi: out.append({"code": "range_by", "x": r["x"], "by": r["by"], "min": lo, "max": hi})
        elif r["code"] == "pairs" and _key(spec, r["x"], row) not in r["allowed"][_key(spec, r["by"], row)]: out.append({"code": "pairs", "x": r["x"], "by": r["by"]})
    return out


def _option(f, v):
    """The option meant by v: '2.0' and 2 are the same class, 'Working day' and 'working day' too."""
    x = number(v); s = plain(v)
    for o in f["options"]:
        if str(o) == str(v) or (x is not None and number(o) == x): return o
    return next((o for o in f["options"] if s and plain(o) == s), None)


def _key(spec, name, row): return str(_option(next(f for f in spec["features"] if f["name"] == name), row[name]))


def ready(spec, row):
    """The row as the model wants it: clean options, numbers, and calculated columns."""
    r = {}
    for f in spec["features"]:
        v = row.get(f["name"]); empty = v is None or v != v or str(v).strip() == ""
        if any(str(row.get(k)) != w for k, w in f.get("only_if", {}).items()): r[f["name"]] = 0.0
        elif empty: r[f["name"]] = None if f["type"] != "number" else float("nan")
        else: r[f["name"]] = number(v) if f["type"] == "number" else find_town(v) if f["type"] == "town" else _option(f, v)
    for d in spec.get("derive", []):
        if "town" in d: r[d["name"]] = float(towns()[0][r[d["town"]]][r[d["by"]]])
        elif "equals" in d: r[d["name"]] = int(r[d["from"]] == d["equals"])
        elif "below" in d: r[d["name"]] = max(0.0, d["below"] - r[d["from"]])
        else: r[d["name"]] = max(0.0, r[d["from"]] - d["above"])
    return r
