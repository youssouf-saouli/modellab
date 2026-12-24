"""Create the invented CSV files offered in the advanced mode. No real person or company. Run: python tools/make_samples.py"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "web/lab/samples"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

n = 450  # 1. a number to predict
size = rng.normal(52, 20, n).clip(12, 140).round(); area = rng.choice(["Centre", "North", "South", "Harbour"], n, p=[.3, .3, .25, .15]); dist = rng.gamma(2, 3, n).round(1)
furnished, floor, year = rng.choice(["yes", "no"], n), rng.integers(0, 8, n), rng.integers(1900, 2024, n)
rent = 210 + 11.5 * size + pd.Series(area).map({"Centre": 190, "North": 0, "South": 60, "Harbour": 130}).values - 14 * dist + 70 * (furnished == "yes") + 8 * floor + rng.normal(0, 55, n)
pd.DataFrame({"size_m2": size.astype(int), "district": area, "km_to_station": dist, "furnished": furnished, "floor": floor, "year_built": year, "monthly_rent": rent.round(-1).clip(250).astype(int)}).to_csv(OUT / "flat_rents.csv", index=False)

n = 700  # 2. a yes / no to predict
visits, months, age = rng.poisson(6, n), rng.integers(1, 48, n), rng.integers(18, 70, n); plan = rng.choice(["monthly", "yearly"], n, p=[.65, .35]); coach = rng.choice(["yes", "no"], n, p=[.25, .75]); price = np.where(plan == "yearly", 29.9, 39.9)
z = 1.5 - .42 * visits - .03 * months - 1.1 * (plan == "yearly") - .8 * (coach == "yes") + .9 * ((visits < 2) & (months < 12)); leave = rng.random(n) < 1 / (1 + np.exp(-z))
pd.DataFrame({"age": age, "months_member": months, "visits_last_month": visits, "plan": plan, "has_coach": coach, "monthly_price": price, "left_the_gym": np.where(leave, "yes", "no")}).to_csv(OUT / "gym_members.csv", index=False)

n = 520  # 3. a messy export: title line, semicolons, decimal commas, spellings, holes, copies, a column written after the fact
city = rng.choice(["Paris", "paris", "PARIS ", "Lyon", "lyon", "Lille"], n); km = rng.gamma(3, 60, n); kg = rng.gamma(2, 4, n); carrier = rng.choice(["Rapido", "ColisPlus", "Eco"], n); date = pd.Timestamp("2025-01-02") + pd.to_timedelta(rng.integers(0, 330, n), "D")
late = rng.random(n) < 1 / (1 + np.exp(-(-2.6 + .009 * km + .08 * kg + 1.4 * (carrier == "Eco")))); delay = np.where(late, rng.integers(1, 9, n), 0); dec = lambda v, d=1: [f"{x:.{d}f}".replace(".", ",") for x in v]
m = pd.DataFrame({"Order no": np.arange(5001, 5001 + n), "Order date": date.strftime("%d/%m/%Y"), " City": city, "Distance km": dec(km), "Weight kg": dec(kg, 2), "Price": [f"{x:.2f} €".replace(".", ",") for x in 4 + .02 * km + .5 * kg], "Carrier": carrier, "Country": "France", "Days late": delay, "Comment": np.where(rng.random(n) < .85, "", "ok"), "Late": np.where(late, "yes", "no")})
for c, q in (("Distance km", .08), ("Weight kg", .12), (" City", .03), ("Late", .02)): m.loc[rng.random(n) < q, c] = rng.choice(["", "N/A", "-", "?"])
m = pd.concat([m, m.sample(15, random_state=1)]).sample(frac=1, random_state=2)
(OUT / "messy_deliveries.csv").write_bytes(("Delivery export 2025 (invented data)\n\n" + m.to_csv(index=False, sep=";")).encode("cp1252"))

d = pd.date_range("2017-01-01", "2026-11-01", freq="MS"); t = np.arange(len(d))  # 4. a series in time
v = 1800 + 11 * t + 420 * np.sin(2 * np.pi * (d.month - 4) / 12) + 150 * (d.month == 12) + rng.normal(0, 70, len(d)); pd.DataFrame({"month": d.strftime("%Y-%m-%d"), "visitors": v.round().astype(int)}).to_csv(OUT / "cafe_visitors.csv", index=False)
print([f"{p.name} {p.stat().st_size}" for p in OUT.iterdir()])
