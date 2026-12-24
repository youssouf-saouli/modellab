"""ModelLab engine: from a visitor's CSV to a checked model and a notebook.

The same file runs in the browser (Pyodide, inside a web worker) and in normal Python (tests/).
One rule keeps it honest: the results shown on the page come from running the very cells
that are exported in the notebook. There is no second, hidden computation.
"""
import base64
import contextlib
import gzip
import io
import json
import re
import traceback
import warnings

MAX_ROWS, MAX_COLS, MAX_BYTES, MIN_ROWS = 20000, 100, 20_000_000, 30


class LabError(Exception):
    """A problem the visitor can fix. The page translates the code."""

    def __init__(self, code, **info):
        super().__init__(code)
        self.code, self.info = code, info


# ---------------------------------------------------------------- code of the notebook cells
READ = r'''import base64, gzip, io, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "#n/a", "nd", "n.d.", "inconnu", "unknown"}

def read_table(raw):
    """Read a CSV even when it is not perfect: separator, accents, title lines, missing values."""
    try: text = raw.decode("utf-8-sig")
    except UnicodeDecodeError: text = raw.decode("cp1252", errors="replace")
    lines = [l for l in text.splitlines() if l.strip(" ;,\t|")]
    def usual(sep):  # number of separators found on most lines
        counts = pd.Series([l.count(sep) for l in lines[:200]]); m = int(counts.mode().max()); return (m > 0) * (counts == m).mean() * (1 + m / 1000), m
    sep = max(";\t|,", key=lambda c: usual(c)[0]); width = usual(sep)[1]
    first = next((i for i, l in enumerate(lines) if l.count(sep) >= width), 0)          # skip title lines
    df = pd.read_csv(io.StringIO("\n".join(lines[first:])), sep=sep, dtype=str, keep_default_na=False, on_bad_lines="skip", index_col=False)
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() or f"column {i + 1}" for i, c in enumerate(df.columns)]
    df = df.loc[:, ~df.columns.duplicated()]
    for c in df.columns:
        s = df[c].astype(object).map(lambda v: v.strip() if isinstance(v, str) else v); s = s.where(~s.map(lambda v: str(v).lower() in MISSING), None)
        df[c] = convert(s, sep)
    return df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)

def convert(s, sep):
    """Text to numbers or dates, when nearly all the values allow it."""
    v = s.dropna().map(str).astype(object)
    if v.empty: return s
    n = v.str.replace(r"[\s\u00a0\u202f€$£%]", "", regex=True)
    if not n.str.match(r"^0\d+$").any():                                                # 01234 is a code, not a number
        if n.str.contains(",").any():
            thousands = n[n.str.contains(",")].str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$").all() and sep != ";"
            n = n.str.replace(",", "") if thousands else n.str.replace(r"\.(?=\d{3}(\D|$))", "", regex=True).str.replace(",", ".")
        num = pd.to_numeric(n, errors="coerce")
        if num.notna().mean() >= .95: return num.replace([np.inf, -np.inf], np.nan).reindex(s.index)
    if v.str.match(r"^\d{4}-\d{1,2}(-\d{1,2})?([ T].*)?$").mean() >= .95: return pd.to_datetime(s, errors="coerce", format="mixed").dt.tz_localize(None)
    if v.str.match(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}").mean() >= .95:
        month_first = (v.str.extract(r"^\d{1,2}[/.-](\d{1,2})")[0].astype(float) > 12).any()
        return pd.to_datetime(s, errors="coerce", dayfirst=not month_first, format="mixed")
    form = v.groupby(v.str.lower()).agg(lambda g: g.mode()[0])                          # "paris", "PARIS" -> the most common spelling
    return s.map(lambda x: form.get(str(x).lower(), x) if x is not None else None)'''

LOAD_DISK = '''if Path(FILE).exists(): raw = Path(FILE).read_bytes()
elif EMBEDDED: raw = gzip.decompress(base64.b64decode(EMBEDDED))
else:
    try:                                   # in Google Colab, ask for the file
        from google.colab import files
        raw = next(iter(files.upload().values()))
    except ImportError: raise FileNotFoundError(f"Put {FILE} in the same folder as this notebook")
df = read_table(raw)
print(df.shape[0], "rows,", df.shape[1], "columns"); print(df.head().to_string())'''

CLEAN = '''TARGET = {target!r}
DROP = {drop!r}                              # columns left out on purpose
before = len(df); df = df.drop_duplicates().drop(columns=[c for c in DROP if c in df]); print("identical rows removed:", before - len(df))
before = len(df); df = df[df[TARGET].notna()]; print("rows without an answer removed:", before - len(df))'''
CLEAN_CLASS = '''
df[TARGET] = df[TARGET].map(lambda v: str(int(v)) if isinstance(v, float) and v == int(v) else str(v))
rare = df[TARGET].value_counts()[lambda n: n < 10].index; df = df[~df[TARGET].isin(rare)]; print("answers seen fewer than 10 times, removed:", list(rare))'''
CLEAN_SORT = '''
df = df.sort_values({date!r}, kind="stable")           # oldest first'''
CLEAN_LIMIT = '''
if len(df) > {limit}: df = df.{how}; print("kept {limit} rows to stay fast")'''

FEATURES = '''X, y = df.drop(columns=TARGET).copy(), df[TARGET].copy(); offset = pd.Series(0.0, index=df.index)
for c in X.select_dtypes("datetime"):                  # a date becomes numbers a model can use
    X[c + " (year)"], X[c + " (month)"], X[c + " (weekday)"] = X[c].dt.year, X[c].dt.month, X[c].dt.dayofweek; X = X.drop(columns=c)
number = X.select_dtypes("number").columns.tolist()
text = [c for c in X if c not in number and X[c].dropna().astype(str).str.split().str.len().mean() > 4]
category = [c for c in X if c not in number + text]
for c in text: X[c] = X[c].fillna("").astype(str)
for c in category: X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
print(len(number), "number columns,", len(category), "category columns,", len(text), "text columns")'''

FEATURES_TIME = '''DATE = {date!r}
series = df.groupby(DATE)[TARGET].mean().sort_index(); step = series.index.to_series().diff().median().days
SEASON = 24 if step == 0 else 7 if step <= 1 else 4 if 80 < step < 100 else 12 if 27 < step < 32 else 1       # hours, days, quarters, months
LAGS = max(3, min(SEASON, len(series) // 6))
def table(series):
    """One row per date: what was known the day before, and nothing else."""
    last = series.shift(1); t = pd.DataFrame({{f"value {{k}} steps ago, compared with the last": series.shift(k) - last for k in range(2, LAGS + 2)}})
    t["month"], t["weekday"] = series.index.month, series.index.dayofweek; return t, last
X, offset = table(series); y = series - offset         # the models learn the CHANGE since the last value
keep = X.notna().all(axis=1) & y.notna(); X, y, offset = X[keep], y[keep], offset[keep]
number, category, text = X.columns.tolist(), [], []; print(len(series), "dates,", LAGS, "past values used")'''

SPLIT = '''from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, TimeSeriesSplit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42{stratify})
cv = {cv}(n_splits={k}, shuffle=True, random_state=42)
print(len(X_train), "rows to learn,", len(X_test), "rows kept aside for the final check")'''
SPLIT_TIME = '''from sklearn.model_selection import TimeSeriesSplit
cut = int(len(X) * 0.8); X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
cv = TimeSeriesSplit(n_splits={k})                      # always learn from the past, check on what comes next
print(len(X_train), "older rows to learn,", len(X_test), "most recent rows kept aside for the final check")'''

PREPARE = '''from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
def build(model):
    """Preparation + model in one object, so nothing is ever learned from the rows kept aside."""
    steps = [("number", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), number),
             ("category", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False), category)]
    steps += [(f"text {i}", TfidfVectorizer(max_features=300, sublinear_tf=True), c) for i, c in enumerate(text)]
    return make_pipeline(ColumnTransformer([s for s in steps if s[2]], sparse_threshold=0), model)'''

MODELS_REG = '''from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
MODELS = {{
    "baseline": {baseline},
    "linear": RidgeCV(np.logspace(-2, 3, 11)),
    "neighbours": KNeighborsRegressor(n_neighbors=min(10, len(X_train) // 5), weights="distance"),
    "tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42),
    "forest": RandomForestRegressor(n_estimators={trees}, min_samples_leaf=2, random_state=42),
    "boosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=42),
}}'''
MODELS_CLASS = '''from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
MODELS = {{
    "baseline": DummyClassifier(strategy="most_frequent"),
    "linear": LogisticRegression(max_iter=1000),
    "bayes": GaussianNB(var_smoothing=1e-3),
    "neighbours": KNeighborsClassifier(n_neighbors=min(10, len(X_train) // 5), weights="distance"),
    "tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42),
    "forest": RandomForestClassifier(n_estimators={trees}, min_samples_leaf=2, random_state=42),
    "boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=15, random_state=42),
}}'''

COMPARE_REG = '''from sklearn.model_selection import cross_validate
folds = {}                                             # error of each model on each part (smaller is better)
for name, model in MODELS.items():
    r = cross_validate(build(model), X_train, y_train, cv=cv, scoring=["neg_mean_absolute_error", "r2"], error_score="raise")
    folds[name] = -r["test_neg_mean_absolute_error"]
    print(f"{name:11s} average error {folds[name].mean():.6g}   R2 {r['test_r2'].mean():.3f}", flush=True)'''
COMPARE_CLASS = '''from sklearn.model_selection import cross_validate
folds, accuracy = {}, {}                               # error = 1 - macro F1: every answer counts the same, even a rare one
for name, model in MODELS.items():
    r = cross_validate(build(model), X_train, y_train, cv=cv, scoring=["f1_macro", "accuracy"], error_score="raise")
    folds[name], accuracy[name] = 1 - r["test_f1_macro"], r["test_accuracy"].mean()
    print(f"{name:11s} macro F1 {1 - folds[name].mean():.3f}   right answers {accuracy[name]:.1%}", flush=True)'''

VERDICT = '''from scipy import stats
CHOSEN = {model!r}
def compare(a, b):
    """By how much, in share of its error, is model a better than model b? And the smallest gap we can trust with these parts."""
    gap = 1 - folds[a] / np.maximum(folds[b], 1e-12); k, share = len(gap), len(X_test) / len(X_train)
    noise = stats.t.ppf(0.95, k - 1) * np.sqrt((1 / k + max(share, 1 / (k - 1))) * gap.var(ddof=1))     # corrected because the parts share training rows
    return gap.mean(), max(noise, 0.02)
best = min((m for m in folds if m != "baseline"), key=lambda m: folds[m].mean())
gap, needed = compare(best, CHOSEN)
useful = compare(CHOSEN, "baseline"); useful = useful[0] > useful[1]
advice = "keep" if best == CHOSEN or gap <= needed else "switch"
print("best on the comparison:", best, "| chosen:", CHOSEN, "| advice:", advice, "| better than the baseline:", bool(useful))'''

TEST_REG = '''from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
fitted = build(MODELS[CHOSEN]).fit(X_train, y_train); simple = build(MODELS["baseline"]).fit(X_train, y_train)
real = y_test + offset[y_test.index]; predicted = fitted.predict(X_test) + offset[y_test.index]; guess = simple.predict(X_test) + offset[y_test.index]
result = {"error": mean_absolute_error(real, predicted), "baseline_error": mean_absolute_error(real, guess), "rmse": root_mean_squared_error(real, predicted), "r2": r2_score(real, predicted)}
print("On rows the model never saw:"); print(pd.Series(result).round(4).to_string())'''
TEST_CLASS = '''from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
fitted = build(MODELS[CHOSEN]).fit(X_train, y_train); simple = build(MODELS["baseline"]).fit(X_train, y_train)
real, predicted, guess = y_test, pd.Series(fitted.predict(X_test), index=y_test.index), simple.predict(X_test)
labels = sorted(y.unique()); confidence = fitted.predict_proba(X_test).max(axis=1)
result = {"accuracy": accuracy_score(real, predicted), "baseline_accuracy": accuracy_score(real, guess), "f1": f1_score(real, predicted, average="macro"), "baseline_f1": f1_score(real, guess, average="macro")}
print("On rows the model never saw:"); print(classification_report(real, predicted, digits=3, zero_division=0)); print("always giving the most common answer:", round(result["baseline_accuracy"], 3))'''

PLOT_REG = '''import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 6)); ax.scatter(real, predicted, s=14, alpha=.6)
line = [min(real.min(), predicted.min()), max(real.max(), predicted.max())]; ax.plot(line, line, "--", color="grey", label="perfect prediction")
ax.set_xlabel(f"real {TARGET}"); ax.set_ylabel(f"predicted {TARGET}"); ax.legend(); plt.show()'''
PLOT_TIME = '''import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 4)); ax.plot(series.index, series, color="grey", label="real"); ax.plot(real.index, predicted, color="C1", label="predicted, one step ahead")
ax.axvline(real.index[0], ls=":", color="k"); ax.set_ylabel(TARGET); ax.legend(); plt.show()'''
PLOT_CLASS = '''import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 3, len(labels) + 3)); ConfusionMatrixDisplay.from_predictions(real, predicted, ax=ax, xticks_rotation=40, colorbar=False); plt.show()'''
IMPORTANCE = '''from sklearn.inspection import permutation_importance
part = X_test.iloc[:500]; imp = permutation_importance(fitted, part, y_test.loc[part.index] if y_test.index.is_unique else y_test.iloc[:500], n_repeats=5, random_state=42)
imp = pd.Series(imp.importances_mean, index=X_test.columns).sort_values().tail(12)
fig, ax = plt.subplots(figsize=(8, 0.4 * len(imp) + 1)); imp.plot.barh(ax=ax, title="How much worse the model gets without each column"); plt.show()'''

SAVE_REG = '''predictions = {source}; predictions["real"], predictions["predicted"] = real, predicted; predictions["difference"] = predictions["predicted"] - predictions["real"]
predictions.to_csv("predictions.csv", index={index}); print(predictions.head().to_string())'''
SAVE_CLASS = '''predictions = df.loc[X_test.index].copy(); predictions["real"], predictions["predicted"], predictions["confidence"] = real, predicted, confidence.round(3)
predictions.to_csv("predictions.csv", index=False); print(predictions.head().to_string())'''
USE = '''final = build(MODELS[CHOSEN]).fit(X, y)                 # the model you would really use learns from all the rows
new = X.head(3)                                       # replace with your own new rows, same columns
print(final.predict(new))'''
USE_TIME = '''final = build(MODELS[CHOSEN]).fit(X, y); future = series.copy(); jump = pd.infer_freq(series.index)
nexts = pd.date_range(series.index[-1], periods=min(LAGS, 12) + 1, freq=jump)[1:] if jump else [series.index[-1] + (series.index[-1] - series.index[-2]) * (i + 1) for i in range(min(LAGS, 12))]
for d in nexts:                                       # each forecast becomes the past of the next one, so errors add up
    future.loc[d] = np.nan; t, last = table(future); future.loc[d] = last.iloc[-1] + final.predict(t.iloc[[-1]])[0]
print("next values:"); print(future.loc[nexts].round(3).to_string())'''

TXT = {
    "en": {
        "title": "# {file}: predicting *{target}*\n\nNotebook made with [ModelLab](https://github.com/youssouf-saouli/modellab) from your file and your choices. It contains every step that produced the results on the page, and it runs on its own in Jupyter or Google Colab.",
        "embedded": "> Your data is stored inside this notebook. Do not share the notebook if the data is private.",
        "read": "## 1. Read the file\nReal files are rarely perfect. This function finds the separator, skips title lines, and recognises numbers, dates and missing values.",
        "clean": "## 2. Clean",
        "features": "## 3. Prepare the columns\nA model needs numbers. Dates are split into year, month and weekday; categories and texts are turned into numbers later, inside the model.",
        "features_time": "## 3. Prepare the past\nTo forecast a value, the model only sees the values before it.",
        "split": "## 4. Keep some rows aside\nThese rows are the exam: no model sees them while learning.",
        "split_time": "## 4. Keep the most recent rows aside\nThe model learns from the past and is checked on what came after.",
        "models": "## 5. The models\nThe *baseline* is a deliberately simple answer. A model is only useful if it does better.",
        "compare": "## 6. Compare all the models in the same way\nThe learning rows are cut into parts. Each model learns on some parts and is checked on another one, in turn (*cross-validation*).",
        "verdict": "## 7. Is the chosen model a good choice?\nA small gap can be luck. The advice is to switch only when the gap is larger than the noise between the parts, and larger than 2 %.",
        "test": "## 8. The exam\nThe chosen model is checked once on the rows kept aside.",
        "plot": "## 9. Charts",
        "save": "## 10. Predictions and next step"},
    "fr": {
        "title": "# {file} : prédire *{target}*\n\nNotebook créé avec [ModelLab](https://github.com/youssouf-saouli/modellab) à partir de votre fichier et de vos choix. Il contient toutes les étapes qui ont donné les résultats de la page, et s'exécute seul dans Jupyter ou Google Colab.",
        "embedded": "> Vos données sont enregistrées dans ce notebook. Ne le partagez pas si elles sont privées.",
        "read": "## 1. Lire le fichier\nLes vrais fichiers sont rarement parfaits. Cette fonction trouve le séparateur, saute les lignes de titre et reconnaît les nombres, les dates et les valeurs manquantes.",
        "clean": "## 2. Nettoyer",
        "features": "## 3. Préparer les colonnes\nUn modèle a besoin de nombres. Les dates sont découpées en année, mois et jour ; les catégories et les textes sont transformés plus loin, dans le modèle.",
        "features_time": "## 3. Préparer le passé\nPour prévoir une valeur, le modèle ne voit que les valeurs d'avant.",
        "split": "## 4. Mettre des lignes de côté\nCes lignes sont l'examen : aucun modèle ne les voit pendant l'apprentissage.",
        "split_time": "## 4. Mettre de côté les lignes les plus récentes\nLe modèle apprend du passé et il est vérifié sur la suite.",
        "models": "## 5. Les modèles\nLa *référence* (baseline) est une réponse volontairement simple. Un modèle n'est utile que s'il fait mieux.",
        "compare": "## 6. Comparer tous les modèles de la même façon\nLes lignes d'apprentissage sont coupées en parts. Chaque modèle apprend sur certaines parts et il est vérifié sur une autre, à tour de rôle (*validation croisée*).",
        "verdict": "## 7. Le modèle choisi est-il un bon choix ?\nUn petit écart peut être de la chance. On conseille de changer seulement si l'écart dépasse le bruit entre les parts, et 2 %.",
        "test": "## 8. L'examen\nLe modèle choisi est vérifié une seule fois sur les lignes mises de côté.",
        "plot": "## 9. Graphiques",
        "save": "## 10. Prédictions et suite"},
}


# ---------------------------------------------------------------- the session
class Lab:
    def __init__(self, progress=None):
        self.progress = progress or (lambda *_: None)
        self.raw, self.file, self.cells, self.ns, self.cfg = b"", "data.csv", [], {}, {}

    # ---- step 1: read
    def load(self, raw, file="data.csv"):
        raw = bytes(raw)
        if not raw.strip():
            raise LabError("empty")
        if len(raw) > MAX_BYTES:
            raise LabError("too_big", mb=MAX_BYTES // 1_000_000)
        if raw[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0"):
            raise LabError("excel")
        if b"\x00" in raw[:4000] or raw[:4] in (b"%PDF", b"\x89PNG", b"\xff\xd8\xff\xe0"):
            raise LabError("not_text")
        if raw.lstrip()[:1] in (b"{", b"[") or raw.lstrip()[:5].lower() in (b"<!doc", b"<html"):
            raise LabError("not_csv")
        self.raw, self.file, self.ns = raw, re.sub(r"[^\w .()-]", "_", file)[-80:] or "data.csv", {}
        ns = {}
        exec(compile(READ, "read", "exec"), ns)
        try:
            df = ns["read_table"](raw)
        except Exception as e:  # noqa: BLE001 - whatever pandas says, the visitor needs a clear message
            raise LabError("unreadable", detail=str(e)[:160])
        if df.shape[1] < 2:
            raise LabError("one_column")
        if len(df) < MIN_ROWS:
            raise LabError("few_rows", n=len(df), min=MIN_ROWS)
        if df.shape[1] > MAX_COLS:
            raise LabError("many_columns", n=df.shape[1], max=MAX_COLS)
        self.df = df
        text = raw.decode("utf-8", "replace")
        lost = 0 if '"' in text else max(0, sum(bool(l.strip(" ;,\t|")) for l in text.splitlines()) - 1 - len(df))
        cols = [self._column(c) for c in df]
        good = [c["name"] for c in cols if c["kind"] in ("number", "category") and c["missing"] < .5]
        named = [c for c in good if re.search(r"price|prix|rent|loyer|target|label|class|churn|left|depart|late|retard|result|visitors|sales|ventes|amount|montant|score|profit|rate$|taux|total|^cnt$|count$", c, re.I)]
        good = [c for c in good if not re.search(r"^(year|month|day|week|annee|année|mois|jour|an)s?$", c, re.I)] or good
        return {"file": self.file, "rows": len(df), "columns": cols, "duplicates": int(df.duplicated().sum()), "lost_lines": int(lost),
                "suggested": (named or good or [cols[-1]["name"]])[-1], "head": json.loads(df.head(6).astype(object).where(df.head(6).notna(), None).to_json(orient="values", date_format="iso")),
                "dates": [c["name"] for c in cols if c["kind"] == "date"], "max_rows": MAX_ROWS}

    def _column(self, c):
        import pandas as pd
        s = self.df[c][~self.df.duplicated()]; v = s.dropna(); u = int(v.nunique()); whole = pd.api.types.is_numeric_dtype(s) and (v % 1 == 0).all()
        if u <= 1: kind = "constant"
        elif pd.api.types.is_datetime64_any_dtype(s): kind = "date"
        elif pd.api.types.is_numeric_dtype(s): kind = "id" if whole and u == len(v) and (re.search(r"(^|[\s_.-])(id|index|no|num|number|ref|code)s?($|[\s_.-])", c, re.I) or (v.diff().dropna() == 1).all()) else "number"
        elif re.search(r"(^|[\s_.-])(id|ref|uuid|sku)s?($|[\s_.-])", c, re.I) and u > 50: kind = "id"                      # an identifier that comes back: customer, order
        elif v.astype(str).str.split().str.len().mean() > 4: kind = "text"
        else: kind = "id" if u > .9 * len(v) and u > 25 else "category"
        if kind == "number" and whole and u > 20 and re.search(r"(^|[\s_.-])(postal|zip|zipcode|postcode|cp|code|phone|tel|siren|siret)($|[\s_.-])", c, re.I): kind = "code"
        return {"name": c, "kind": kind, "missing": round(float(s.isna().mean()), 4), "unique": u, "example": str(v.iloc[0])[:40] if len(v) else ""}

    # ---- step 2: look at the target
    def inspect(self, target, task=None, date=None):
        import numpy as np
        import pandas as pd
        if target not in self.df:
            raise LabError("no_target")
        df = self.df.drop_duplicates(); y = df[target].dropna(); cols = {c["name"]: c for c in map(self._column, df)}
        numeric = pd.api.types.is_numeric_dtype(y); u = y.nunique(); dates = [c for c, i in cols.items() if i["kind"] == "date" and c != target]
        if u < 2:
            raise LabError("target_constant")
        if len(y) < MIN_ROWS:
            raise LabError("few_answers", n=len(y), min=MIN_ROWS)
        possible = (["regression"] if numeric and u > 5 else []) + (["classification"] if u <= 20 else []) + (["forecast"] if numeric and dates and u > 5 else [])
        if not possible:
            raise LabError("target_text" if not numeric else "target_unclear", n=int(u))
        others = [c for c in df if c != target]
        if task not in possible:
            task = "forecast" if "forecast" in possible and len(others) == 1 else "classification" if "classification" in possible and (not numeric or u <= 10) else possible[0]
        out = {"target": target, "task": task, "possible": possible, "dates": dates, "date": date if date in dates else (dates[0] if dates else None), "issues": [], "drop": []}
        say = lambda code, **k: out["issues"].append({"code": code, **k})
        if len(df) < len(self.df): say("duplicates", n=len(self.df) - len(df))
        if len(y) < len(df): say("no_answer", n=len(df) - len(y))
        if task == "classification":
            n = y.astype(str).value_counts(); out["balance"] = [[str(k), int(v)] for k, v in n.items()]
            if (n >= 10).sum() < 2:
                raise LabError("classes_small")
            if (n < 10).any(): say("rare", names=[str(i) for i in n[n < 10].index][:5])
            if n[n >= 10].min() / n.sum() < .1: say("imbalance", share=round(float(n.max() / n.sum()), 3), name=str(n.index[0]))
        if task == "forecast":
            d = df[[out["date"], target]].dropna()
            if d[out["date"]].nunique() < 40:
                raise LabError("few_dates", n=int(d[out["date"]].nunique()))
            if d[out["date"]].duplicated().any(): say("same_date", column=out["date"])
            if len(others) > 1: say("only_past", n=len(others) - 1)
        else:
            for c in others:
                i = cols[c]
                if i["kind"] in ("constant", "id", "code"): say(i["kind"], column=c); out["drop"].append(c)
                elif i["missing"] > .6: say("missing_most", column=c, share=i["missing"]); out["drop"].append(c)
                elif i["missing"] > .05: say("missing", column=c, share=i["missing"])
            for c in others:
                if c not in out["drop"] and self._gives_away(df, c, target, task): say("leak", column=c); out["drop"].append(c)
            together = self._add_up(df, [c for c in others if c not in out["drop"] and cols[c]["kind"] == "number"], target) if task == "regression" else []
            if together: say("leak_sum", names=together); out["drop"] += together
            if len(others) == len(out["drop"]):
                raise LabError("no_features")
            out["in_time"] = bool(out["dates"]) and self._regular(df[out["date"]])
            if out["dates"]: say("series" if out["in_time"] else "time", column=out["date"])
        if len(df) > MAX_ROWS: say("sampled", n=len(df), max=MAX_ROWS)
        elif len(y) < 150: say("small", n=len(y))
        out["models"] = self._suitable(task, len(y), len(others) - len(out["drop"]))
        return out

    def _regular(self, d):
        """Does (almost) every day, month or hour have its row? Then the rows are a series in time."""
        d = d.dropna().drop_duplicates().sort_values(); step = d.diff().median()
        return len(d) >= 40 and step.total_seconds() > 0 and len(d) >= .9 * ((d.iloc[-1] - d.iloc[0]) / step + 1)

    def _add_up(self, df, columns, target):
        """Columns that give the answer when added together (casual + registered = total)."""
        import numpy as np
        d = df[[*columns, target]].dropna(); d = d.sample(min(len(d), 3000), random_state=0)
        if len(columns) < 2 or len(d) < 50: return []
        y = d[target].to_numpy(float); y = y - y.mean(); total = (y ** 2).sum()
        def left(c):
            X = d[c].to_numpy(float); X = (X - X.mean(0)) / (X.std(0) + 1e-12); return ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / total
        if left(columns) > 1e-5: return []
        need = list(columns)
        for c in columns:                              # forget every column that is not needed to rebuild the answer
            if len(need) > 1 and left([k for k in need if k != c]) <= 1e-5: need.remove(c)
        return need

    def _gives_away(self, df, c, target, task):
        """Can one single column give the answer almost perfectly? Then it may have been written after the fact."""
        import numpy as np
        import pandas as pd
        from sklearn.model_selection import cross_val_score
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        d = df[[c, target]].dropna()
        if len(d) < 30 or pd.api.types.is_datetime64_any_dtype(d[c]): return False
        d = d.sample(min(len(d), 1500), random_state=0); x = d[c] if pd.api.types.is_numeric_dtype(d[c]) else pd.Series(pd.factorize(d[c])[0], index=d.index)
        if not pd.api.types.is_numeric_dtype(d[c]) and x.nunique() > 50: return False
        if task == "regression":
            line = abs(np.corrcoef(x, d[target])[0, 1]) if x.std() > 0 else 0
            return bool(line > .995 or cross_val_score(DecisionTreeRegressor(min_samples_leaf=3), x.to_frame(), d[target], cv=3).mean() > .99)
        y = d[target].astype(str); y = y[y.map(y.value_counts()) >= 10]
        if y.nunique() < 2: return False
        return bool(cross_val_score(DecisionTreeClassifier(max_leaf_nodes=30), x[y.index].to_frame(), y, cv=3, scoring="f1_macro").mean() > .985)

    def _suitable(self, task, n, p):
        """Which models can be used, and one remark on each for this file."""
        out = [{"id": "linear", "note": "wide" if p > n / 10 else "ok"}, {"id": "neighbours", "note": "wide" if p > 15 else "ok"}, {"id": "tree", "note": "ok"},
               {"id": "forest", "note": "ok"}, {"id": "boosting", "note": "little" if n < 300 else "ok"}]
        if task == "classification": out.insert(1, {"id": "bayes", "note": "ok"})
        return out

    # ---- step 3: train
    def train(self, target, task, model, drop=(), date=None, lang="en", in_time=False):
        n = len(self.df); k = 3 if n > 4000 else 5; time_ = task == "forecast" or bool(in_time and date)
        self.cfg = c = dict(target=target, task=task, model=model, drop=[d for d in drop if d != target], date=date, time=time_, lang=lang if lang in TXT else "en")
        cls = task == "classification"
        clean = CLEAN.format(target=target, drop=c["drop"]) + (CLEAN_CLASS if cls else "") + (CLEAN_SORT.format(date=date) if time_ else "")
        if n > MAX_ROWS: clean += CLEAN_LIMIT.format(limit=MAX_ROWS, how=f"tail({MAX_ROWS})" if time_ else f"sample({MAX_ROWS}, random_state=42)")
        trees = 60 if n > 4000 else 120
        base = 'DummyRegressor(strategy="constant", constant=0)          # no change since the last value' if task == "forecast" else 'DummyRegressor(strategy="median")                       # always the middle value'
        base = base.replace(")  ", "),  ", 1)
        T = lambda name: ("md", name)
        self.cells = []
        plan = [T("read"), ("load", ""), T("clean"), ("code", clean), T("features_time" if task == "forecast" else "features"), ("code", FEATURES_TIME.format(date=date) if task == "forecast" else FEATURES),
                T("split_time" if time_ else "split"), ("code", SPLIT_TIME.format(k=k) if time_ else SPLIT.format(k=k, cv="StratifiedKFold" if cls else "KFold", stratify=", stratify=y" if cls else "")),
                T("models"), ("code", PREPARE), ("code", (MODELS_CLASS.format(trees=trees) if cls else MODELS_REG.format(trees=trees, baseline=base))), T("compare"), ("compare", COMPARE_CLASS if cls else COMPARE_REG)]
        self.ns = {"__name__": "__main__"}
        for i, (kind, src) in enumerate(plan):
            self.progress("step", i, len(plan) + 4)
            self._add(kind, src)
        self.fixed = len(self.cells)
        return self.choose(model)

    def choose(self, model):
        """Everything that depends on the chosen model. Called again for a one-click switch: the comparison is not redone."""
        c = self.cfg; c["model"] = model; cls = c["task"] == "classification"; self.cells = self.cells[:self.fixed]
        self._add("md", "verdict"); self._add("code", VERDICT.format(model=model)); self._add("md", "test"); self._add("code", TEST_CLASS if cls else TEST_REG)
        self._add("md", "plot"); fc = c["task"] == "forecast"; self._add("chart", PLOT_TIME if fc else PLOT_CLASS if cls else PLOT_REG); self._add("chart", IMPORTANCE)
        self._add("md", "save"); self._add("code", SAVE_CLASS if cls else SAVE_REG.format(source="series.loc[X_test.index].to_frame()" if fc else "df.loc[X_test.index].copy()", index=fc)); self._add("code", USE_TIME if fc else USE)
        return self._result()

    def _add(self, kind, src):
        cell = {"kind": "md" if kind == "md" else "code", "src": src, "out": "", "png": [], "late": kind == "chart"}
        if kind == "load": cell["src"] = READ + "\n"; cell["load"] = True; src = READ + f"\ndf = read_table(raw)\nprint(df.shape[0], 'rows,', df.shape[1], 'columns'); print(df.head().to_string())"; self.ns["raw"] = self.raw
        self.cells.append(cell)
        if cell["kind"] == "code" and not cell["late"]: cell["out"] = self._run(src, watch=kind == "compare")

    def _run(self, src, watch=False):
        lab = self

        class Out(io.StringIO):
            def write(self, s):
                if watch and s.strip(): lab.progress("model", s.split()[0])
                return super().write(s)
        out = Out()
        try:
            with contextlib.redirect_stdout(out), warnings.catch_warnings():
                warnings.simplefilter("ignore"); exec(compile(src, "cell", "exec"), self.ns)
        except MemoryError:
            raise LabError("memory")
        except LabError:
            raise
        except Exception as e:  # noqa: BLE001
            raise LabError("training", detail=f"{type(e).__name__}: {str(e)[:200]}", trace=traceback.format_exc()[-1500:])
        return out.getvalue()

    def _result(self):
        import numpy as np
        ns, c = self.ns, self.cfg; f = ns["folds"]; cls = c["task"] == "classification"
        r = {"model": c["model"], "task": c["task"], "target": c["target"], "best": ns["best"], "advice": ns["advice"], "useful": bool(ns["useful"]), "gap": float(ns["gap"]), "needed": float(ns["needed"]), "folds": len(f["baseline"]), "n_train": len(ns["X_train"]), "n_test": len(ns["X_test"]),
             "scores": sorted(({"id": m, "error": float(e.mean()), "spread": float(e.std()), **({"accuracy": float(ns["accuracy"][m])} if cls else {})} for m, e in f.items()), key=lambda d: d["error"]), "test": {k: float(v) for k, v in ns["result"].items()}}
        if cls: r["chart"] = {"kind": "classes", "labels": ns["labels"], "table": ns["confusion_matrix"](ns["real"], ns["predicted"], labels=ns["labels"]).tolist()}
        elif c["task"] == "forecast":
            s = ns["series"].iloc[-400:]; r["chart"] = {"kind": "series", "dates": [str(d)[:16 if ns["step"] == 0 else 10] for d in s.index], "real": [float(v) for v in s], "pred": [float(v) for v in ns["predicted"].iloc[-400:]]}
        else:
            a, b = np.asarray(ns["real"], float), np.asarray(ns["predicted"], float); i = np.random.default_rng(0).permutation(len(a))[:600]; r["chart"] = {"kind": "values", "points": [[float(a[j]), float(b[j])] for j in i]}
        return r

    # ---- step 4: notebook and exports
    def _charts(self):
        import matplotlib
        matplotlib.use("agg")
        import matplotlib.pyplot as plt
        for cell in self.cells:
            if cell["late"] and not cell["png"]:
                plt.close("all"); cell["out"] = self._run(cell["src"].replace("plt.show()", "None"))
                for i in plt.get_fignums():
                    b = io.BytesIO(); plt.figure(i).savefig(b, dpi=90, bbox_inches="tight", format="png"); cell["png"].append(base64.b64encode(b.getvalue()).decode())
                plt.close("all")

    def notebook(self, embed=True, lang=None):
        """The notebook as a Python dict, in the official .ipynb format, with its outputs."""
        self._charts(); t = TXT[lang if lang in TXT else self.cfg["lang"]]; cells = []
        def md(s): cells.append({"cell_type": "markdown", "id": f"c{len(cells)}", "metadata": {}, "source": s})
        safe = lambda s: re.sub(r"([\\`*_\[\]<>])", r"\\\1", s)
        packed = base64.b64encode(gzip.compress(self.raw, mtime=0)).decode() if embed else ""
        md(t["title"].format(file=safe(self.file), target=safe(self.cfg["target"]))); n = 0
        if embed: md(t["embedded"])
        for c in self.cells:
            if c["kind"] == "md": md(t[c["src"]]); continue
            src = c["src"]
            if c.get("load"): src += f"\nFILE = {self.file!r}\nEMBEDDED = {packed!r}\n" + LOAD_DISK
            n += 1; outs = [{"output_type": "stream", "name": "stdout", "text": c["out"]}] if c["out"] else []
            outs += [{"output_type": "display_data", "metadata": {}, "data": {"image/png": p, "text/plain": "<Figure>"}} for p in c["png"]]
            cells.append({"cell_type": "code", "id": f"c{len(cells)}", "metadata": {}, "execution_count": n, "source": src, "outputs": outs})
        return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": cells}

    def predictions(self):
        b = io.StringIO(); p = self.ns["predictions"].copy()
        for c in p.select_dtypes(exclude="number"): p[c] = p[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+@" else v)   # a cell must never become a spreadsheet formula
        p.to_csv(b, index=self.cfg["task"] == "forecast"); return b.getvalue()


# ---------------------------------------------------------------- bridge with the page
LAB = Lab()


def call(name, args):
    """Run one step and answer in JSON: either {"ok": ...} or {"error": code, ...}."""
    try:
        return json.dumps({"ok": getattr(LAB, name)(**args)}, default=str)
    except LabError as e:
        return json.dumps({"error": e.code, "info": e.info}, default=str)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": "unexpected", "info": {"detail": f"{type(e).__name__}: {str(e)[:200]}", "trace": traceback.format_exc()[-1500:]}})
