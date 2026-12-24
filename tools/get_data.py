"""Download the official French and European data used by notebooks 01, 04, 07 and 23, and write the small files of data/.

    python tools/get_data.py [folder for the big downloads]      about 230 MB, 5 minutes

Sources and licences: data/SOURCES.md. Nothing is invented: rows are only filtered, averaged or drawn at random.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, BIG = ROOT / "data", Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/modellab_data")
ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
URLS = {
    "avia.json": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/avia_paoc?" + urllib.parse.urlencode(
        {"format": "JSON", "geo": "FR", "freq": "M", "unit": "PAS", "tra_meas": "PAS_CRD", "schedule": "TOTAL", "tra_cov": "TOTAL", "lang": "en"}),
    "temp.csv": ODRE + "temperature-quotidienne-regionale/exports/csv?" + urllib.parse.urlencode({"select": "date,region,tmoy"}),
    "elec.csv": ODRE + "consommation-quotidienne-brute/exports/csv?" + urllib.parse.urlencode(
        {"select": "date_heure,date,consommation_brute_electricite_rte,statut_rte", "where": "date_heure>=date'2015-12-31'"}),
    "sal.parquet": "https://www.insee.fr/fr/statistiques/fichier/8730395/FD_SALAAN_2023.parquet",
    "dvf2024.gz": "https://files.data.gouv.fr/geo-dvf/latest/csv/2024/full.csv.gz",
    "dvf2025.gz": "https://files.data.gouv.fr/geo-dvf/latest/csv/2025/full.csv.gz",
}


def get(name):
    f = BIG / name
    if not f.exists():
        BIG.mkdir(parents=True, exist_ok=True); print("downloading", name); urllib.request.urlretrieve(URLS[name], f)
    return f


def flights():
    d = json.loads(get("avia.json").read_text()); month = {v: k for k, v in d["dimension"]["time"]["category"]["index"].items()}
    s = pd.Series({month[int(i)]: v for i, v in d["value"].items()}).sort_index()
    s.rename_axis("month").rename("passengers").astype(int).to_csv(OUT / "flights_france_monthly.csv"); print("flights", len(s), s.index[0], s.index[-1])


def holidays(years):
    days = set()
    for y in years:                                    # Easter (Gregorian calendar), then the days that depend on it
        a, b, c = y % 19, y // 100, y % 100; h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
        e = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7; m = (a + 11 * h + 22 * e) // 451; q = h + e - 7 * m + 114
        easter = pd.Timestamp(y, q // 31, q % 31 + 1); days |= {easter + pd.Timedelta(days=k) for k in (1, 39, 50)}
        days |= {pd.Timestamp(y, m, k) for m, k in ((1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25))}
    return days


def electricity():
    t = pd.read_csv(get("temp.csv"), sep=";", encoding="utf-8-sig", parse_dates=["date"]).groupby("date").tmoy.mean()   # plain average of the 13 regions
    e = pd.read_csv(get("elec.csv"), sep=";", encoding="utf-8-sig").dropna(subset=["consommation_brute_electricite_rte"])
    e["date"] = pd.to_datetime(e.date, format="%d/%m/%Y"); g = e.groupby("date").consommation_brute_electricite_rte.agg(["size", "mean"])
    g = g[g["size"] >= 46]                             # 48 half-hours a day (46 or 50 when the clocks change)
    d = pd.DataFrame({"temperature": t.round(1), "gwh": (g["mean"] * 24 / 1000).round(1)}).dropna(); off = holidays(range(2015, 2028))
    d.insert(0, "month", d.index.month); d.insert(1, "day", np.where(d.index.isin(off) | (d.index.dayofweek == 6), "sunday or holiday", np.where(d.index.dayofweek == 5, "saturday", "working day")))
    d["month"] = d.month.map(dict(enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)))
    d.to_csv(OUT / "electricity_france_daily.csv"); print("electricity", len(d), d.index.min().date(), d.index.max().date())


def jobs():
    d = pd.read_parquet(get("sal.parquet"), columns=["CS", "A17", "REGT", "TREFF", "CONT_TRAV", "DOMEMPL_EM", "CPFD", "TYP_EMPLOI", "DUREE", "TRNNETO", "SEXE", "AGE_TR"])
    n = len(d); d = d[(d.CPFD == "C") & (d.TYP_EMPLOI == "O") & (d.DUREE >= 360) & (d.TRNNETO >= "05") & (d.DOMEMPL_EM != "7")]; print("jobs:", n, "records,", len(d), "full time all year")
    public = d.DOMEMPL_EM.isin(["1", "2", "3"]); d["contract"] = d.CONT_TRAV.map({"CDI": "permanent", "CDD": "fixed-term"}).where(~(d.CONT_TRAV.isna() & public), "civil servant")
    d = d[d.contract.notna() & d.TREFF.isin([f"{i:02d}" for i in range(1, 7)]) & d.REGT.notna() & (d.REGT != "99") & d.CS.notna() & ~d.CS.isin(["10", "21", "22", "23", "31", "44"])]
    d = d.rename(columns={"CS": "job", "A17": "sector", "REGT": "region", "TREFF": "size", "TRNNETO": "net_pay_bracket", "SEXE": "sex", "AGE_TR": "age_band"})
    size = {"01": "1-9", "02": "10-19", "03": "20-49", "04": "50-99", "05": "100-249", "06": "250+"}; d["size"] = d["size"].map(size)
    keep = d.groupby(["job", "sector"]).job.transform("size") >= 30                   # 30 records out of a million: rarer pairs are left out
    d = d[keep]; print(len(d), "after cleaning; above 30,000 euros:", round((d.net_pay_bracket >= "20").mean(), 3))
    pairs = [d.groupby([a, b]).size().rename("records").reset_index().set_axis(["key", "value", "records"], axis=1).assign(by=a, column=b) for a, b in (("job", "sector"), ("job", "contract"), ("sector", "contract"))]
    pairs = pd.concat(pairs); pairs[pairs.records >= 30][["by", "key", "column", "value", "records"]].to_csv(OUT / "jobs_france_pairs.csv", index=False)      # which jobs exist where
    d[["job", "sector", "region", "size", "contract", "net_pay_bracket", "sex", "age_band"]].sample(60000, random_state=0).to_csv(OUT / "jobs_france_2023.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def homes():
    use = ["id_mutation", "date_mutation", "nature_mutation", "valeur_fonciere", "code_commune", "nom_commune", "code_departement", "code_type_local", "surface_reelle_bati", "nombre_pieces_principales", "surface_terrain"]; out = []
    for y in (2024, 2025):
        d = pd.concat([c[c.nature_mutation == "Vente"] for c in pd.read_csv(get(f"dvf{y}.gz"), usecols=use, dtype={"code_commune": str, "code_departement": str}, chunksize=500000)])
        home = d[d.code_type_local.isin([1, 2])]; lines = home.id_mutation.value_counts()
        h = home.drop_duplicates(["id_mutation", "code_type_local", "surface_reelle_bati", "nombre_pieces_principales"])
        h = h[h.id_mutation.map(h.id_mutation.value_counts()).eq(1) & ~h.id_mutation.isin(set(d[d.code_type_local == 4].id_mutation))]     # one home, no shop: the price is the price of that home
        h = h[(h.code_type_local == 1) | (h.id_mutation.map(lines) == 1)]
        h["land_area"] = h.id_mutation.map(d.drop_duplicates(["id_mutation", "surface_terrain"]).groupby("id_mutation").surface_terrain.sum()).fillna(0); out.append(h)
    h = pd.concat(out).rename(columns={"valeur_fonciere": "price", "surface_reelle_bati": "living_area", "nombre_pieces_principales": "rooms"}); n = len(h)
    h["kind"] = np.where(h.code_type_local == 2, "flat", "house"); h.loc[h.kind == "flat", "land_area"] = 0; h["month"] = h.date_mutation.str[:7]
    m2 = h.price / h.living_area; h = h[h.living_area.between(9, 400) & h.rooms.between(1, 12) & m2.between(500, 20000) & (h.land_area <= 20000) & (h.living_area / h.rooms).between(7, 100)]
    print("homes:", n, "simple sales,", len(h), "after removing odd ones")
    h = h[h.groupby("code_commune").price.transform("size") >= 50]; print(len(h), "in", h.code_commune.nunique(), "towns with 50 sales or more")
    old, new = h[h.month < "2025"], h[h.month >= "2025"]; old = old.assign(m2=old.price / old.living_area)
    dep = old.groupby(["code_departement", "kind"]).m2.median(); g = old.groupby(["code_commune", "kind"]).m2.agg(["median", "size"])
    town = h.groupby("code_commune").agg(town=("nom_commune", "first"), department=("code_departement", "first")).reset_index()
    same = town.duplicated(["town", "department"], keep=False); town.loc[same, "town"] += " [" + town.code_commune[same] + "]"
    for k in ("house", "flat"):                        # usual price per m2 in 2024; with few sales, it leans on the department (as if 10 more sales had its price)
        d_ = town.department.map(dep.xs(k, level=1)); t = town.code_commune.map(g.xs(k, level=1)["median"]); c = town.code_commune.map(g.xs(k, level=1)["size"]).fillna(0)
        town[k] = np.exp((c * np.log(t.fillna(1)) + 10 * np.log(d_)) / (c + 10)).round()
    town.to_csv(OUT / "home_towns_france.csv", index=False)
    s = pd.concat([new[new.month < "2025-10"].sample(80000, random_state=0), new[new.month >= "2025-10"].sample(20000, random_state=0)])
    for c in ("rooms", "living_area", "land_area", "price"): s[c] = s[c].round().astype(int)
    s = s.sort_values(["month", "code_commune", "price"]); s[["month", "code_commune", "kind", "living_area", "rooms", "land_area", "price"]].to_csv(OUT / "home_sales_france_2025.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    flights(); electricity(); jobs(); homes()
