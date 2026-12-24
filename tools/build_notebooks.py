"""Generate notebooks 01-09. Run: python tools/build_notebooks.py [numbers], then execute them with nbconvert.

WARNING: this overwrites the saved outputs of the notebooks it builds.
"""
from nbkit import C, DEMO, M, build


build("01_linear_regression.ipynb", "Linear Regression — how much electricity will France use?",
      "Simple and multiple linear regression with scikit-learn, from one feature to a full pipeline, on ten years of daily data.", [
(M, "## 1. Problem\nThe grid operator must know how much electricity France will use, because electricity is hard to store. Consumption is a number → **regression**. The question here: *given the temperature and the kind of day*, how much does the country use in one day?"),
(M, "## 2. Data\n`electricity_france_daily.csv` — one row per day from January 2016 to October 2026. Consumption in GWh (RTE) and the average of the 13 regional temperatures (ODRÉ), both under *Licence Ouverte 2.0*. Built by `tools/get_data.py`."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/electricity_france_daily.csv"), parse_dates=["date"], index_col="date")
print(df.shape); print("missing:", df.isna().sum().sum(), "| days not in the file:", len(pd.date_range(df.index[0], df.index[-1])) - len(df)); df.tail()"""),
(C, """fig, ax = plt.subplots(1, 2, figsize=(13, 4))
df.gwh.groupby(df.index.year).mean().plot.bar(ax=ax[0], title="Average day of each year (GWh)"); ax[0].set_ylim(1000)
sns.scatterplot(df, x="temperature", y="gwh", hue="day", s=8, ax=ax[1]).set_title("Cold days use more, hot days a little more"); plt.show()"""),
(M, "## 3. Cleaning — give the line a chance\nThe cloud is not a straight line: it goes down until about 15 °C, then up again when air conditioning starts. A linear model can only draw straight lines, so we give it two columns: **degrees below 15** (heating) and **degrees above 20** (cooling).\n\nWhich years should it learn from? Since the energy crisis of autumn 2022, France uses less. We keep the last 12 months for the final test, and the 12 months before them to choose."),
(C, """df["cold"], df["hot"] = (15 - df.temperature).clip(lower=0), (df.temperature - 20).clip(lower=0)
TARGET = "gwh"; num_cols, cat_cols = ["cold", "hot"], ["month", "day"]; X = df[num_cols + cat_cols]; y = df[TARGET]
test = slice("2025-11-01", "2026-10-31"); valid = slice("2024-11-01", "2025-10-31"); print(len(df[test]), "days for the test,", len(df[valid]), "to choose")"""),
(M, "## 4. Model\n### 4a. Simple regression (one feature)"),
(C, """from sklearn.linear_model import LinearRegression
past = slice("2022-11-01", "2024-10-31"); simple = LinearRegression().fit(X.loc[past, ["cold"]], y[past])
print(f"consumption = {simple.intercept_:,.0f} GWh + {simple.coef_[0]:.0f} GWh for each degree below 15")"""),
(M, "### 4b. Multiple regression pipeline, and the choice of the years"),
(C, """from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def make():
    pre = ColumnTransformer([("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)])
    return Pipeline([("pre", pre), ("reg", LinearRegression())])
errors = {start: mean_absolute_error(y[valid], make().fit(X[start:"2024-10-31"], y[start:"2024-10-31"]).predict(X[valid])) for start in ("2016-01-01", "2019-01-01", "2021-01-01", "2022-11-01")}
print("error on the year used to choose, by first year of learning:", {k: round(v, 1) for k, v in errors.items()}); START = min(errors, key=errors.get)
model = make().fit(X[START:"2025-10-31"], y[START:"2025-10-31"]); print("we learn from", START)"""),
(C, """reg, pre = model["reg"], model["pre"]; scale = pre.named_transformers_["num"].scale_
print(f"each degree below 15 °C: +{reg.coef_[0] / scale[0]:.0f} GWh | each degree above 20 °C: +{reg.coef_[1] / scale[1]:.0f} GWh")
pd.Series(reg.coef_[2:], index=pre.get_feature_names_out()[2:]).sort_values().plot.barh(title="GWh compared with the reference day"); plt.show()
print("reference:", pre.named_transformers_["cat"].categories_[0][0], "and", pre.named_transformers_["cat"].categories_[1][0])"""),
(M, "## 5. Evaluation\nMAE (average error in GWh), RMSE (penalises big errors), R² (share of the variation explained). Two simple answers to beat: the average day, and **the same weekday one year earlier** (364 days before)."),
(C, """def report(p, yt=y[test]): return {"MAE": mean_absolute_error(yt, p), "RMSE": mean_squared_error(yt, p) ** .5, "R2": r2_score(yt, p), "MAPE_pct": 100 * (np.abs(p - yt) / yt).mean()}
pred = pd.Series(model.predict(X[test]), index=y[test].index); year_ago = y.shift(364, freq="D").reindex(y[test].index).fillna(y.shift(371, freq="D").reindex(y[test].index))   # one week further when that day is missing
metrics = report(pred); board = pd.DataFrame({"average day": report(np.full(len(pred), y[START:"2025-10-31"].mean())), "same weekday last year": report(year_ago), "one feature": report(simple.predict(X.loc[test, ["cold"]])), "full model": metrics}).T.round(3); print(board)
metrics["baseline_MAE"] = float(mean_absolute_error(y[test], year_ago)); metrics["baseline_MAPE_pct"] = float(100 * (np.abs(year_ago - y[test]) / y[test]).mean())
ax = y[test].plot(figsize=(11, 3.5), label="real"); pred.plot(ax=ax, label="model"); ax.legend(); plt.show()"""),
(C, """res = y[test] - pred; print("largest misses:"); print(pd.DataFrame({"real": y[test], "model": pred.round(), "gap": res.round()}).loc[res.abs().nlargest(8).index])
sns.histplot(res, kde=True).set_title("Residuals (GWh)"); plt.show()"""),
(M, "**Reading the result.** One rule for temperature and one for the kind of day explain most of the year. The largest misses are the Friday after Ascension, Christmas week and a very cold spell in January: things a calendar of public holidays and a straight line do not show. This is an *explanation* of a day, not yet a forecast: to predict next week, you must also forecast the temperature."),
(C, """import joblib
joblib.dump(model, MODELS / "electricity.joblib"); save_metrics("electricity", metrics)"""),
(C, DEMO + """save_demo("electricity", demo_values(y[test], pred, "GWh", base=year_ago))"""),
(M, """## 6. Adapt it to your data
- [ ] Replace the CSV path and set `TARGET` to your numeric column.
- [ ] Plot the target against each column first. A bend? Cut the column in two, as we did with 15 and 20 °C.
- [ ] Check the residuals: centred on 0, no funnel shape, no pattern in time.
- [ ] Rows ordered in time? Test on the most recent ones, never on random ones.
- [ ] Old rows can hurt: compare several starting dates.
- [ ] Always compare with a simple answer that a person could give."""),
])

build("02_logistic_regression.ipynb", "Logistic Regression — Titanic survival",
      "Binary classification with a clean scikit-learn pipeline (imputation, encoding, scaling).", [
(M, "## 1. Problem\nPredict whether a Titanic passenger **survived** (1) or not (0). Binary target → **logistic regression**, which outputs a probability."),
(M, "## 2. Data\n`titanic.csv` — 891 passengers (Kaggle *Titanic* training set)."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/titanic.csv")); print(df.shape); df.head()"""),
(C, """fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
sns.countplot(data=df, x="Survived", ax=ax[0]); sns.barplot(data=df, x="Sex", y="Survived", ax=ax[1]); sns.barplot(data=df, x="Pclass", y="Survived", ax=ax[2]); plt.show()"""),
(M, "## 3. Cleaning\n- Drop identifiers / free text (`PassengerId`, `Name`, `Ticket`) and `Cabin` (77% missing).\n- Missing `Age` → median, missing `Embarked` → most frequent (done in the pipeline, so no leakage)."),
(C, """print((df.isna().mean() * 100).round(1).sort_values(ascending=False).head())
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]; TARGET = "Survived"
X, y = df[FEATURES], df[TARGET]
num_cols = ["Age", "SibSp", "Parch", "Fare", "Pclass"]; cat_cols = ["Sex", "Embarked"]"""),
(M, "## 4. Model"),
(C, """from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat_cols)])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
coefs = pd.Series(model["clf"].coef_[0], index=model["pre"].get_feature_names_out()).sort_values()
coefs.plot.barh(title="Coefficients (log-odds)"); plt.show()"""),
(M, "## 5. Evaluation"),
(C, """from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, ConfusionMatrixDisplay, RocCurveDisplay
pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
print(classification_report(y_te, pred))
metrics = {"accuracy": accuracy_score(y_te, pred), "F1": f1_score(y_te, pred), "ROC_AUC": roc_auc_score(y_te, proba)}; print(metrics)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[0]); RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1]); plt.show()"""),
(C, """import joblib
joblib.dump(model, MODELS / "titanic_logreg.joblib"); save_metrics("titanic_logreg", metrics)"""),
(C, DEMO + """save_demo("titanic_logreg", demo_yes_no(proba, y_te, pred))"""),
(M, """## 6. Adapt it to your data
- [ ] Set `FEATURES`, `TARGET`, `num_cols`, `cat_cols` for your dataset; target must be 0/1.
- [ ] Imbalanced classes? Use `stratify=y`, `class_weight="balanced"` and look at F1 / recall, not accuracy.
- [ ] Need a different trade-off? Change the decision threshold on `predict_proba` (default 0.5).
- [ ] Drop IDs and columns with > 50 % missing values.
- [ ] Keep all preprocessing inside the `Pipeline` so it is identical at training and prediction time."""),
])

build("03_classification_models.ipynb", "Classification Models Compared — Dry Bean (7 classes)",
      "Multiclass classification: KNN, decision tree, random forest, SVM and logistic regression side by side.", [
(M, "## 1. Problem\nIdentify the **variety of a dry bean** (7 classes) from 16 shape measurements extracted from images. Which algorithm works best?"),
(M, "## 2. Data\n`dry_bean.csv.gz` — 13 611 beans, UCI *Dry Bean Dataset* (Koklu & Ozkan, 2020)."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/dry_bean.csv.gz")); print(df.shape)
df["Class"].value_counts().plot.bar(title="Class balance"); plt.show(); df.head()"""),
(M, "## 3. Cleaning\nAll features are numeric with no missing values; we remove duplicates and scale features for distance-based models (KNN, SVM)."),
(C, """print("missing:", df.isna().sum().sum(), "| duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
TARGET = "Class"; X, y = df.drop(columns=TARGET), df[TARGET]
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)"""),
(M, "## 4. Model — compare 5 algorithms with 5-fold cross-validation"),
(C, """from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {n: cross_val_score(m, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1) for n, m in models.items()}
res = pd.DataFrame(scores).agg(["mean", "std"]).T.sort_values("mean", ascending=False); res"""),
(C, """pd.DataFrame(scores).plot.box(title="Macro-F1 per fold"); plt.show()"""),
(M, "## 5. Evaluation of the best model on the test set"),
(C, """from sklearn.metrics import classification_report, accuracy_score, f1_score, ConfusionMatrixDisplay
best_name = res.index[0]; best = models[best_name].fit(X_tr, y_tr); pred = best.predict(X_te)
print("best:", best_name); print(classification_report(y_te, pred))
ConfusionMatrixDisplay.from_predictions(y_te, pred, xticks_rotation=45); plt.show()
metrics = {"model": best_name, "accuracy": accuracy_score(y_te, pred), "F1_macro": f1_score(y_te, pred, average="macro")}"""),
(C, """import joblib
joblib.dump(best, MODELS / "drybean_classifier.joblib", compress=3); save_metrics("drybean_classifier", metrics)"""),
(C, DEMO + """labels = sorted(y_te.unique()); d = demo_classes(y_te, pred, labels)
ex = X_te.assign(real=y_te, guess=pred).groupby("real").sample(4, random_state=1).sample(frac=1, random_state=1)   # 28 test beans to play with, chosen without looking at the guess
d["examples"] = [{"real": r["real"], "x": {c: round(float(r[c]), 6) for c in X_te.columns}} for _, r in ex.iterrows()]; save_demo("drybean_classifier", d)"""),
(M, """## 6. Adapt it to your data
- [ ] Encode categorical features first (`OneHotEncoder` in a `ColumnTransformer`).
- [ ] Scale features for KNN, SVM, logistic regression; trees do not need it.
- [ ] Use `f1_macro` when classes are imbalanced.
- [ ] Add/remove models in the `models` dict; the comparison table updates automatically.
- [ ] Tune the winner with `GridSearchCV` (see notebook 04)."""),
])

build("04_model_evaluation.ipynb", "Model Evaluation & Tuning — does this job pay more than 2,500 euros a month?",
      "Train/test split, stratified K-fold, GridSearchCV, choice of the threshold, and a fairness check, on real French pay data.", [
(M, "## 1. Problem\nIn France in 2023, which jobs pay **more than €2,500 net a month** (30,000 a year), full time and all year? The answer is yes or no → **classification**.\n\nWe describe the *job*: its family, sector, region, size of the workplace and contract. Sex and age are in the file, but we do **not** give them to the model. We only use them at the end, to check it."),
(M, "## 2. Data\n`jobs_france_2023.csv.gz` — 60,000 records drawn at random from INSEE's *Description des emplois salariés en 2023* (anonymous detail file, based on employers' declarations). Kept: full time, paid all year, without private households, business owners and the rarest cases. Pay is given in brackets, so the limit of 30,000 is exact."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/jobs_france_2023.csv.gz"), dtype=str); print(df.shape); df.head()"""),
(C, """df["y"] = (df.net_pay_bracket >= "20").astype(int)      # bracket 20 starts at 30,000 euros a year
print(df.y.value_counts(normalize=True).round(3)); df.groupby("job").y.mean().sort_values().plot.bar(title="Share above 2,500 euros, by job family (INSEE code)", figsize=(11, 3)); plt.show()"""),
(M, "## 3. Cleaning\nTwo people with the same job, sector and pay are two real people here: identical rows are **not** errors, and we keep them. All columns are categories → one-hot encoding inside the pipeline."),
(C, """from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
FEATURES = ["job", "sector", "region", "size", "contract"]; print("missing:", df[FEATURES].isna().sum().sum())
X, y = df[FEATURES], df["y"]; X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), FEATURES)])"""),
(M, "## 4. Model — baselines vs. candidates with stratified K-fold\nTwo simple answers: always *no*, and *look only at the job family*."),
(C, """from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
only_job = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["job"])])
cands = {"Always no": (pre, DummyClassifier()), "Job family only": (only_job, LogisticRegression(max_iter=2000)), "LogReg": (pre, LogisticRegression(max_iter=2000)),
         "Tree": (pre, DecisionTreeClassifier(max_depth=8, random_state=42)), "RandomForest": (pre, RandomForestClassifier(100, max_depth=14, random_state=42)), "GradBoost": (pre, HistGradientBoostingClassifier(random_state=42))}
cv = StratifiedKFold(5, shuffle=True, random_state=42); rows = {}
for n, (p, c) in cands.items():
    r = cross_validate(Pipeline([("pre", p), ("clf", c)]), X_tr, y_tr, cv=cv, scoring=["accuracy", "f1", "roc_auc"])
    rows[n] = {k[5:]: v.mean() for k, v in r.items() if k.startswith("test_")}
pd.DataFrame(rows).T.sort_values("roc_auc", ascending=False).round(4)"""),
(M, "### Hyper-parameter tuning with GridSearchCV"),
(C, """from sklearn.model_selection import GridSearchCV
pipe = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(random_state=42))])
grid = GridSearchCV(pipe, {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31], "clf__max_iter": [100, 250]}, cv=cv, scoring="roc_auc").fit(X_tr, y_tr)
print(grid.best_params_, round(grid.best_score_, 4)); model = grid.best_estimator_"""),
(M, "## 5. Evaluation — threshold, curves, fairness\n### The threshold\nThe model gives a score between 0 and 1. *You* decide from which score to say yes. We choose it on the training rows only, with out-of-fold scores. Here the two mistakes cost the same, so we look for the most right answers. If a wrong *yes* cost three times more, the best threshold would move up."),
(C, """from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]; grid_t = np.round(np.arange(.2, .81, .01), 2)
acc = np.array([accuracy_score(y_tr, oof >= t) for t in grid_t]); cost = np.array([(3 * ((oof >= t) & (y_tr == 0)) + ((oof < t) & (y_tr == 1))).mean() for t in grid_t])
best_t = float(grid_t[acc.argmax()]); print("threshold with equal costs:", best_t, "| if a wrong yes costs 3 times more:", grid_t[cost.argmin()])
plt.plot(grid_t, acc); plt.axvline(best_t, ls="--"); plt.xlabel("threshold"); plt.ylabel("right answers (training, out of fold)"); plt.show()"""),
(C, """proba = model.predict_proba(X_te)[:, 1]; pred_t = (proba >= best_t).astype(int); print(classification_report(y_te, pred_t, digits=3))
job_only = Pipeline([("pre", only_job), ("clf", LogisticRegression(max_iter=2000))]).fit(X_tr, y_tr).predict(X_te)
metrics = {"accuracy": accuracy_score(y_te, pred_t), "F1": f1_score(y_te, pred_t), "ROC_AUC": roc_auc_score(y_te, proba), "threshold": best_t, "baseline_accuracy": max(y_te.mean(), 1 - y_te.mean()), "job_only_accuracy": accuracy_score(y_te, job_only)}; print(metrics)
fig, ax = plt.subplots(1, 3, figsize=(16, 4)); ConfusionMatrixDisplay.from_predictions(y_te, pred_t, ax=ax[0]); RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1]); PrecisionRecallDisplay.from_predictions(y_te, proba, ax=ax[2]); plt.show()"""),
(M, "### Fairness: a model can be unfair without seeing the sex\nThe model says the same thing for a woman and a man in the same kind of job. Reality does not."),
(C, """t = df.loc[X_te.index].assign(said=pred_t); t["sex"] = t.sex.map({"1": "men", "2": "women"})
g = t.groupby("sex").agg(people=("y", "size"), really_above=("y", "mean"), model_says_above=("said", "mean")); g["right"] = t.y.eq(t.said).groupby(t.sex).mean(); print(g.round(3))
print("\\nWhat we give up by not using age and sex:")
for extra in ([], ["age_band"], ["age_band", "sex"]):
    c = FEATURES + extra; q = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), c)])
    m = Pipeline([("pre", q), ("clf", HistGradientBoostingClassifier(random_state=42))]).fit(df.loc[X_tr.index, c], y_tr); print(f"{' + '.join(['job description'] + extra):42s} accuracy {m.score(df.loc[X_te.index, c], y_te):.3f}")"""),
(M, "**Reading the result.** Age and sex would add about one or two points, because they really go with pay in France. Using them would mean *judging a person by them*, so we do without. In reality, 48 % of the men and 38 % of the women are above the limit. The model says 39 % and 36 %: it only sees the job, so it shows the part of the gap that comes from *which* jobs they have, and misses the rest. Never use such a model to set a salary."),
(C, """from sklearn.model_selection import learning_curve
sizes, tr_s, te_s = learning_curve(model, X_tr, y_tr, cv=cv, scoring="roc_auc", train_sizes=[.1, .3, .6, 1.0])
plt.plot(sizes, tr_s.mean(1), "o-", label="train"); plt.plot(sizes, te_s.mean(1), "o-", label="validation"); plt.title("Learning curve"); plt.legend(); plt.show()"""),
(C, """import joblib
joblib.dump({"model": model, "threshold": best_t}, MODELS / "job_pay.joblib", compress=3); save_metrics("job_pay", metrics)"""),
(C, DEMO + """save_demo("job_pay", demo_yes_no(proba, y_te, pred_t))"""),
(M, """## 6. Adapt it to your data
- [ ] Always start with a `DummyClassifier`, then with the single best column.
- [ ] Unbalanced answers → report F1, recall, PR-AUC; use `StratifiedKFold`.
- [ ] Tune on the training set only (cross-validation); touch the test set once at the end.
- [ ] Never choose the threshold on the test set: use out-of-fold scores, and the real cost of each mistake.
- [ ] Keep sensitive columns (sex, age, origin) out of the model, but **use them to check it**.
- [ ] Learning curve: big gap = overfitting (simplify or add data); both low = missing information."""),
])

build("05_neural_networks_mlp.ipynb", "Neural Networks (MLP) — handwritten digits (MNIST)",
      "A multilayer perceptron in Keras: architecture, training curves, dropout and evaluation.", [
(M, "## 1. Problem\nRecognise a **handwritten digit** (0-9) from a 28×28 grey image. 10 classes → softmax output."),
(M, "## 2. Data\nMNIST (70 000 images), downloaded automatically by Keras."),
(C, """import numpy as np, matplotlib.pyplot as plt, tensorflow as tf
from tensorflow import keras
tf.random.set_seed(42); np.random.seed(42)
(X_tr, y_tr), (X_te, y_te) = keras.datasets.mnist.load_data(); print(X_tr.shape, X_te.shape)
fig, ax = plt.subplots(1, 8, figsize=(12, 2))
for i in range(8): ax[i].imshow(X_tr[i], cmap="gray"); ax[i].set_title(y_tr[i]); ax[i].axis("off")
plt.show()"""),
(M, "## 3. Cleaning / preparation\nScale pixels from [0,255] to [0,1]. The `Flatten` layer turns each image into a 784-vector."),
(C, """X_tr, X_te = X_tr.astype("float32") / 255.0, X_te.astype("float32") / 255.0"""),
(M, "## 4. Model"),
(C, """model = keras.Sequential([
    keras.Input(shape=(28, 28)), keras.layers.Flatten(),
    keras.layers.Dense(256, activation="relu"), keras.layers.Dropout(0.2),
    keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.2),
    keras.layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]); model.summary()
hist = model.fit(X_tr, y_tr, validation_split=0.1, epochs=8, batch_size=128, verbose=2,
                 callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])"""),
(C, """fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for k, a in zip(["loss", "accuracy"], ax): a.plot(hist.history[k], label="train"); a.plot(hist.history["val_" + k], label="val"); a.set_title(k); a.legend()
plt.show()"""),
(M, "## 5. Evaluation"),
(C, """from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
pred = model.predict(X_te, verbose=0).argmax(1)
print(classification_report(y_te, pred, digits=3)); ConfusionMatrixDisplay.from_predictions(y_te, pred); plt.show()
wrong = np.where(pred != y_te)[0][:8]
fig, ax = plt.subplots(1, 8, figsize=(12, 2))
for a, i in zip(ax, wrong): a.imshow(X_te[i], cmap="gray"); a.set_title(f"{y_te[i]}→{pred[i]}"); a.axis("off")
plt.show()
metrics = {"accuracy": accuracy_score(y_te, pred), "F1_macro": f1_score(y_te, pred, average="macro")}"""),
(C, """model.save(MODELS / "mnist_mlp.keras"); save_metrics("mnist_mlp", metrics)"""),
(C, DEMO + """d = demo_classes(y_te, pred, list(range(10))); pick = np.random.default_rng(3).choice(len(y_te), 24, replace=False)   # 24 test digits drawn at random
d["images"] = [{"real": int(y_te[i]), "guess": int(pred[i]), "px": "".join(f"{int(v * 15):x}" for v in X_te[i].ravel())} for i in pick]; save_demo("mnist_mlp", d)"""),
(M, """## 6. Adapt it to your data
- [ ] Tabular data? Replace `Flatten` by `keras.Input(shape=(n_features,))` and scale features (`StandardScaler`).
- [ ] Binary target → last layer `Dense(1, activation="sigmoid")` + `binary_crossentropy`.
- [ ] Regression → last layer `Dense(1)` + `mse` loss.
- [ ] Validation loss goes up while train loss goes down = overfitting → more dropout, fewer units, `EarlyStopping`.
- [ ] For images, a CNN (notebook 06) is almost always better than an MLP."""),
])

build("06_computer_vision_cnn.ipynb", "Computer Vision with a CNN — CIFAR-10",
      "Convolutional neural network in Keras with data augmentation to classify 10 kinds of objects.", [
(M, "## 1. Problem\nClassify small colour photos (32×32) into **10 categories**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck."),
(M, "## 2. Data\nCIFAR-10 (60 000 images) downloaded by Keras. To keep training fast on a laptop CPU we train on 25 000 images; use all 50 000 on a GPU (Colab) for better accuracy."),
(C, """import numpy as np, matplotlib.pyplot as plt, tensorflow as tf
from tensorflow import keras
tf.random.set_seed(42); np.random.seed(42)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
(X_tr, y_tr), (X_te, y_te) = keras.datasets.cifar10.load_data(); y_tr, y_te = y_tr.ravel(), y_te.ravel()
N_TRAIN = 25000  # set to 50000 on a GPU
X_tr, y_tr = X_tr[:N_TRAIN], y_tr[:N_TRAIN]
fig, ax = plt.subplots(1, 8, figsize=(12, 2))
for i in range(8): ax[i].imshow(X_tr[i]); ax[i].set_title(CLASSES[y_tr[i]], fontsize=8); ax[i].axis("off")
plt.show()"""),
(M, "## 3. Cleaning / preparation\nPixels are rescaled inside the model (`Rescaling` layer) so the saved model accepts raw 0-255 images. Data augmentation (flip, small rotation) reduces overfitting."),
(M, "## 4. Model"),
(C, """def block(f):
    return [keras.layers.Conv2D(f, 3, padding="same", activation="relu"), keras.layers.BatchNormalization(),
            keras.layers.Conv2D(f, 3, padding="same", activation="relu"), keras.layers.MaxPooling2D(), keras.layers.Dropout(0.25)]
model = keras.Sequential([keras.Input(shape=(32, 32, 3)), keras.layers.Rescaling(1 / 255.0),
    keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.05),
    *block(32), *block(64), *block(128),
    keras.layers.GlobalAveragePooling2D(), keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation="softmax")])
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"]); model.summary()
hist = model.fit(X_tr, y_tr, validation_split=0.1, epochs=12, batch_size=128, verbose=2,
                 callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])"""),
(C, """fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for k, a in zip(["loss", "accuracy"], ax): a.plot(hist.history[k], label="train"); a.plot(hist.history["val_" + k], label="val"); a.set_title(k); a.legend()
plt.show()"""),
(M, "## 5. Evaluation"),
(C, """from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
pred = model.predict(X_te, verbose=0).argmax(1)
print(classification_report(y_te, pred, target_names=CLASSES, digits=3))
ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=CLASSES, xticks_rotation=60); plt.show()
metrics = {"accuracy": accuracy_score(y_te, pred), "F1_macro": f1_score(y_te, pred, average="macro"), "train_images": N_TRAIN}"""),
(C, """model.save(MODELS / "cifar10_cnn.keras"); save_metrics("cifar10_cnn", metrics)"""),
(C, DEMO + """d = demo_classes(y_te, pred, list(range(10))); d["labels"] = CLASSES; save_demo("cifar10_cnn", d)"""),
(M, """## 6. Adapt it to your data
- [ ] Your own images: put them in `data/<class_name>/*.jpg` and load with `keras.utils.image_dataset_from_directory(..., image_size=(128,128))`.
- [ ] Little data (< a few thousand images)? Use **transfer learning**: `keras.applications.MobileNetV2(include_top=False, weights="imagenet")` frozen + a small Dense head.
- [ ] Keep `Rescaling` inside the model so inference takes raw images.
- [ ] Train on a GPU (Colab: *Runtime → Change runtime type → GPU*) and raise `N_TRAIN` / `epochs`.
- [ ] Look at the confusion matrix: confused pairs (cat/dog) show where more data or augmentation helps."""),
])

build("07_time_series.ipynb", "Time Series Forecasting — air passengers in France, and what to do with COVID",
      "Trend, seasonality, stationarity, ACF/PACF and SARIMA on a real series with a huge accident in the middle.", [
(M, "## 1. Problem\nForecast the monthly number of **air passengers in France** for the next 2 years. The series has a trend, a yearly season, and an accident: COVID."),
(M, "## 2. Data\n`flights_france_monthly.csv` — passengers carried, all flights to, from and inside France, January 2002 to April 2026 (Eurostat, table `avia_paoc`, updated 3 December 2026). Built by `tools/get_data.py`."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt
s = pd.read_csv(data_path("data/flights_france_monthly.csv"), parse_dates=["month"], index_col="month")["passengers"].asfreq("MS") / 1e6
print("missing:", s.isna().sum(), "| last month:", s.index[-1].date()); ax = s.plot(label="million passengers", figsize=(11, 3.5)); s.rolling(12).mean().plot(ax=ax, label="12-month average"); ax.legend(); plt.show()
print("April 2019:", round(s["2019-04-01"], 1), "| April 2020:", round(s["2020-04-01"], 2), "million")"""),
(M, "## 3. Cleaning — stationarity\nThe season grows with the level → log. The **ADF test** checks stationarity (p < 0.05 = stationary). We run it on the years before COVID, because one accident of this size would decide the result alone."),
(C, """from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
log_s = np.log(s); calm = log_s[:"2020-01"]
for name, x in {"log": calm, "log, change over 12 months": calm.diff(12).dropna(), "the same, change over 1 month": calm.diff(12).diff().dropna()}.items(): print(f"{name:32s} ADF p-value = {adfuller(x)[1]:.4f}")
seasonal_decompose(calm, model="additive", period=12).plot(); plt.show()
d = calm.diff(12).dropna(); fig, ax = plt.subplots(1, 2, figsize=(12, 3.5)); plot_acf(d, lags=36, ax=ax[0]); plot_pacf(d, lags=36, ax=ax[1]); plt.show()"""),
(M, "## 4. Model — SARIMA, with three ways to treat COVID\n1. **Pretend nothing happened:** give the model every month.\n2. **Hide the accident:** mark March 2020 to December 2022 as missing. SARIMA can cross a gap, because it estimates a hidden state.\n3. **Hide it, and allow a new level** after it.\n\nWe choose on two earlier 12-month forecasts (starting in November 2022 and May 2023). The **last 24 months** wait for the end."),
(C, """import warnings; warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.sarimax import SARIMAX
SEASONAL = (0, 1, 1, 12); GAP = slice("2020-03", "2022-12")
def fit(train, treat, order):
    y = np.log(train); x = None
    if treat != "nothing": y[GAP] = np.nan
    if treat == "gap + new level": x = (y.index >= "2020-03").astype(float)
    return SARIMAX(y, exog=x, order=order, seasonal_order=SEASONAL).fit(disp=False, maxiter=200)
def forecast(m, treat, h): return m.get_forecast(h, exog=np.ones(h) if treat == "gap + new level" else None)
def mape(real, p): return float(100 * (np.abs(np.asarray(p) - real.values) / real.values).mean())
def split(end, h): e = pd.Timestamp(end); return s[:e], s[e + pd.DateOffset(months=1):e + pd.DateOffset(months=h)]
def repeat(tr, h): return np.tile(tr[-12:].values, 3)[:h]
dev = [split("2022-10-01", 12), split("2023-04-01", 12)]; rows = {"repeat the last known year": [mape(te, repeat(tr, 12)) for tr, te in dev]}
for treat in ("nothing", "gap", "gap + new level"):
    for order in ((0, 1, 1), (1, 1, 1), (1, 0, 0), (1, 0, 1)): rows[(treat, order)] = [mape(te, np.exp(forecast(fit(tr, treat, order), treat, 12).predicted_mean)) for tr, te in dev]
board = pd.DataFrame(rows, index=["Nov 2022 - Oct 2023", "May 2023 - Apr 2024"]).T; board["average"] = board.mean(axis=1); print(board.sort_values("average").round(1).to_string())
TREAT, ORDER = min((k for k in rows if isinstance(k, tuple)), key=lambda k: np.mean(rows[k])); print("chosen:", TREAT, ORDER)"""),
(M, "## 5. Evaluation — the last 24 months, once"),
(C, """train, test = split("2024-04-01", 24); res = fit(train, TREAT, ORDER); g = forecast(res, TREAT, 24); fc = np.exp(g.predicted_mean); ci = np.exp(g.conf_int()); naive = repeat(train, 24)
metrics = {"MAE": float((fc - test).abs().mean()), "MAPE_pct": mape(test, fc), "naive_MAPE_pct": mape(test, naive), "no_covid_care_MAPE_pct": mape(test, np.exp(forecast(fit(train, "nothing", ORDER), "nothing", 24).predicted_mean))}
print({k: round(v, 2) for k, v in metrics.items()})
tr12, te12 = split("2025-04-01", 12); m12 = np.exp(forecast(fit(tr12, TREAT, ORDER), TREAT, 12).predicted_mean)
metrics["last12_MAPE_pct"], metrics["last12_naive_MAPE_pct"] = mape(te12, m12), mape(te12, repeat(tr12, 12)); print("last 12 months only, with one more year to learn:", round(metrics["last12_MAPE_pct"], 2), "| repeat the last year:", round(metrics["last12_naive_MAPE_pct"], 2))
ax = s["2017":].plot(label="real", figsize=(11, 3.5)); fc.plot(ax=ax, label="forecast"); ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=.2); ax.axvspan("2020-03", "2022-12", color="grey", alpha=.15, label="hidden from the model"); ax.legend(); plt.show()
print("real months inside the 95 % range:", int(((test >= ci.iloc[:, 0]) & (test <= ci.iloc[:, 1])).sum()), "of 24")"""),
(M, "**Reading the result.** Two lessons. *One:* what you do with COVID matters far more than the parameters of the model. *Two:* flights are so regular that repeating the last known year is almost as good; on the last 12 months alone, it is even a little better. The model still brings one thing the simple rule cannot: a range.\n\nIn the last test, some other rows of the table would have done better. We only know that now, so we do not change our choice."),
(C, """# Refit on the full history for the app (forecast the future)
import joblib
full = fit(s, TREAT, ORDER); joblib.dump({"order": ORDER, "seasonal_order": SEASONAL, "params": full.params.values, "history": s, "gap": (GAP.start, GAP.stop), "new_level": TREAT == "gap + new level"}, MODELS / "flights_sarima.joblib")
save_metrics("flights_sarima", metrics)"""),
(C, DEMO + """show = s["2016":]   # model trained until April 2024, compared with May 2024 - April 2026
save_demo("flights_sarima", {"kind": "series", "n": len(test), "dates": [d_.strftime("%Y-%m") for d_ in show.index], "real": show.round(3).tolist(), "start": len(show) - 24, "pred": fc.round(3).tolist(), "low": ci.iloc[:, 0].round(3).tolist(), "high": ci.iloc[:, 1].round(3).tolist(), "last12": [metrics["last12_MAPE_pct"], metrics["last12_naive_MAPE_pct"]]})"""),
(M, """## 6. Adapt it to your data
- [ ] Parse dates (`parse_dates`, `index_col`) and set a regular frequency with `.asfreq()` ("D", "W", "MS").
- [ ] Bigger swings when higher? Model `np.log(y)`.
- [ ] Set the seasonal period: 12 (months/year), 7 (days/week), 52 (weeks/year).
- [ ] An accident in the middle (COVID, strike, broken sensor)? Mark it as missing and compare with doing nothing.
- [ ] Always split by time, and compare with the same month of the last known year.
- [ ] If the simple rule is as good, use the simple rule."""),
])

build("08_eda_superstore.ipynb", "Exploratory Data Analysis with pandas — Superstore sales",
      "Loading, selecting, cleaning, feature engineering, grouping and visualising a retail dataset.", [
(M, "## 1. Problem\nA retailer wants to know **what sells, where, and what is profitable**. Before any model, explore and clean the data."),
(M, "## 2. Data\n`superstore.csv` — the classic *Sample Superstore* dataset (9 994 order lines)."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/superstore.csv"), encoding="latin1", parse_dates=["Order Date", "Ship Date"])
print(df.shape); df.head()"""),
(C, """df.info()"""),
(C, """# Selecting and filtering
print(df[["Order ID", "Category", "Sales", "Quantity"]].head(3))
print(df[df["Category"] == "Furniture"].shape, "furniture lines")
df.sort_values("Sales", ascending=False).head(5)[["Product Name", "Sales", "Profit"]]"""),
(M, "## 3. Cleaning"),
(C, """print("missing per column:\\n", df.isna().sum()[df.isna().sum() > 0]); print("duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df["Sales"] = df["Sales"].fillna(df["Sales"].mean()); df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())
df = df.dropna(subset=["Customer ID"])
df[["Sales", "Quantity"]] = df[["Sales", "Quantity"]].abs()  # fix impossible negative values
# Feature engineering
df["Ship Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
df["Margin %"] = df["Profit"] / df["Sales"] * 100
df["Year"] = df["Order Date"].dt.year; df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
df[["Ship Days", "Margin %"]].describe()"""),
(M, "## 4. Analysis (the 'model' of an EDA): group, aggregate, pivot"),
(C, """by_cat = df.groupby(["Category", "Sub-Category"])[["Sales", "Profit"]].sum().sort_values("Profit")
by_cat.head(5)"""),
(C, """pd.pivot_table(df, values="Sales", index="Region", columns="Year", aggfunc="sum").round(0)"""),
(M, "## 5. Evaluation — visual insights"),
(C, """fig, ax = plt.subplots(2, 2, figsize=(14, 9))
df.groupby("Month")["Sales"].sum().plot(ax=ax[0, 0], title="Monthly sales")
by_cat["Profit"].plot.barh(ax=ax[0, 1], title="Profit by sub-category")
sns.scatterplot(data=df, x="Discount", y="Margin %", hue="Category", alpha=.4, ax=ax[1, 0]); ax[1, 0].set_title("Discount vs margin")
df.groupby("Region")[["Sales", "Profit"]].sum().plot.bar(ax=ax[1, 1], title="Sales & profit by region")
plt.tight_layout(); plt.show()"""),
(C, """print("Correlation discount vs profit:", round(df["Discount"].corr(df["Profit"]), 3))
top_loss = by_cat["Profit"].head(3).index.get_level_values(1).tolist(); print("Loss-making sub-categories:", top_loss)"""),
(M, """**Key takeaways:** sales grow every year with a strong Q4 peak; a few sub-categories (see list above) lose money; high discounts almost always produce negative margins.

## 6. Adapt it to your data
- [ ] `df.info()`, `df.describe()`, `df.isna().sum()`, `df.duplicated().sum()` — always the first 4 commands.
- [ ] Parse dates at load time (`parse_dates=`) to unlock `.dt` features (year, month, weekday, delays).
- [ ] Decide per column: drop, fill with mean/median/mode, or flag missing values.
- [ ] Use `groupby` + `agg` for KPIs and `pivot_table` for cross-tables.
- [ ] One chart = one question; write the insight under each chart."""),
])

build("09_linear_algebra_numpy.ipynb", "Linear Algebra for ML with NumPy",
      "Vectors, matrices, linear systems and the normal equation behind linear regression.", [
(M, "## 1. Problem\nMachine-learning models are matrix operations. Here we solve a **linear system** and re-derive **linear regression** with pure NumPy."),
(M, "## 2. Data\nSmall hand-made matrices, then synthetic advertising data (TV budget → sales)."),
(C, """import numpy as np, matplotlib.pyplot as plt
A = np.array([[2., 1., -1.], [-3., -1., 2.], [-2., 1., 2.]]); b = np.array([8., -11., -3.])
print("A =\\n", A, "\\nshape", A.shape)
print("A transpose =\\n", A.T); print("A @ A.T =\\n", A @ A.T)
print("determinant:", round(np.linalg.det(A), 3), "| rank:", np.linalg.matrix_rank(A))"""),
(M, "## 3. Cleaning — is the system solvable?\nA square system has a unique solution if det(A) ≠ 0 (A invertible)."),
(C, """x = np.linalg.solve(A, b); print("solution x =", x); print("check A@x == b:", np.allclose(A @ x, b))
print("inverse:\\n", np.linalg.inv(A).round(3))
vals, vecs = np.linalg.eig(A @ A.T); print("eigenvalues of A·Aᵀ:", vals.round(3))"""),
(M, "## 4. Model — linear regression with the normal equation\n$\\hat\\beta = (X^TX)^{-1}X^Ty$"),
(C, """rng = np.random.default_rng(42)
tv = rng.uniform(0, 300, 200); sales = 7 + 0.05 * tv + rng.normal(0, 2, 200)
X = np.column_stack([np.ones_like(tv), tv])  # column of 1s = intercept
beta = np.linalg.inv(X.T @ X) @ X.T @ sales
beta_lstsq, *_ = np.linalg.lstsq(X, sales, rcond=None)
print("normal equation:", beta.round(4), "| lstsq:", beta_lstsq.round(4))"""),
(M, "## 5. Evaluation — compare with scikit-learn"),
(C, """from sklearn.linear_model import LinearRegression
sk = LinearRegression().fit(tv.reshape(-1, 1), sales); print("sklearn:", round(sk.intercept_, 4), round(sk.coef_[0], 4))
pred = X @ beta; r2 = 1 - ((sales - pred) ** 2).sum() / ((sales - sales.mean()) ** 2).sum(); print("R² =", round(r2, 4))
order = np.argsort(tv); plt.scatter(tv, sales, s=10); plt.plot(tv[order], pred[order], "r"); plt.xlabel("TV budget"); plt.ylabel("sales"); plt.show()"""),
(M, """## 6. Adapt it to your data
- [ ] Build `X` with a first column of ones for the intercept, one column per feature.
- [ ] Prefer `np.linalg.lstsq` or `solve` to `inv` (more stable numerically).
- [ ] `det ≈ 0` or low rank = redundant features (multicollinearity) → drop one or use Ridge.
- [ ] Check shapes at every step: `(n, p) @ (p,) → (n,)`."""),
])
