"""Generate notebooks 10-16 (regression, multi-class, boosting, forecasting, statistics, optimisation, SQL).

Run: python tools/build_advanced.py [numbers], then execute them with nbconvert.
"""
from nbkit import C, DEMO, M, build

IMPORTS = "import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns\n"

# ---------------------------------------------------------------- 10
build("10_house_prices_regularisation.ipynb", "House Prices — feature engineering and regularised regression",
      "OLS diagnostics, outliers, multicollinearity (VIF), target transform, then Ridge, Lasso and ElasticNet against tree models.", [
(M, "## 1. Problem\nEstimate the **sale price** of a house from its description. There are many correlated columns, a skewed target and missing values that carry meaning. Plain linear regression struggles here, which is why regularisation exists."),
(M, "## 2. Data\n`ames_housing.csv.gz`: 2 930 sales in Ames, Iowa, 2006-2010 (De Cock, 2011)."),
(C, IMPORTS + """df = pd.read_csv(data_path("data/ames_housing.csv.gz"), keep_default_na=False, na_values=[""])
print(df.shape)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
sns.histplot(df["SalePrice"], ax=ax[0]).set_title(f"Price (skew {df['SalePrice'].skew():.2f})")
sns.histplot(np.log1p(df["SalePrice"]), ax=ax[1]).set_title(f"log price (skew {np.log1p(df['SalePrice']).skew():.2f})")
sns.scatterplot(data=df, x="Gr Liv Area", y="SalePrice", s=8, ax=ax[2]).set_title("Living area vs price"); plt.show()"""),
(M, "The target is skewed to the right. Working on `log(price)` makes the error relative (a 10 % error counts the same on a cheap and on an expensive house)."),
(M, "## 3. Cleaning and feature engineering\nThe test set is set aside **first**. Everything learned from data (medians, clipping limits, scaling) is then fitted on the training part only."),
(C, """from sklearn.model_selection import train_test_split
# The author of the dataset recommends removing the 5 atypical sales above 4000 sq ft
df = df[df["Gr Liv Area"] <= 4000].reset_index(drop=True)
y = df["SalePrice"].astype(float)
def engineer(d):
    d = d.copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["Total SF"] = num("Total Bsmt SF") + num("1st Flr SF") + num("2nd Flr SF")
    d["Total Baths"] = num("Full Bath") + num("Bsmt Full Bath") + 0.5 * (num("Half Bath") + num("Bsmt Half Bath"))
    d["House Age"] = (num("Yr Sold") - num("Year Built")).clip(lower=0)
    d["Years Since Remodel"] = (num("Yr Sold") - num("Year Remod/Add")).clip(lower=0)
    d["Quality x Area"] = num("Overall Qual") * num("Gr Liv Area")
    d["Era"] = pd.cut(num("Year Built"), [0, 1945, 1970, 1990, 2005, 2100], labels=["pre-1945", "1945-70", "1970-90", "1990-2005", "2005+"]).astype(str)
    return d.drop(columns=["Order", "PID", "SalePrice"], errors="ignore")
X = engineer(df); X["MS SubClass"] = X["MS SubClass"].astype(str)   # a code, not a quantity
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
num_cols = X_tr.select_dtypes("number").columns.tolist(); cat_cols = [c for c in X_tr if c not in num_cols]
print(X_tr.shape, "|", len(num_cols), "numeric,", len(cat_cols), "categorical")
miss = X_tr.isna().mean().sort_values(ascending=False); print(miss[miss > 0].head(6).round(3))"""),
(M, "### Outliers with the IQR rule\nA point is flagged when it lies more than 1.5 × IQR outside the quartiles. Flagging is a question, not an order to delete: here we **clip** extreme values at the 1st and 99th percentile of the training set."),
(C, """q1, q3 = X_tr[num_cols].quantile(.25), X_tr[num_cols].quantile(.75); iqr = q3 - q1
flag = (X_tr[num_cols] < q1 - 1.5 * iqr) | (X_tr[num_cols] > q3 + 1.5 * iqr)
print("share of flagged values:"); print(flag.mean().sort_values(ascending=False).head(8).round(3))
from sklearn.base import BaseEstimator, TransformerMixin
class Winsorizer(TransformerMixin, BaseEstimator):
    \"\"\"Clip each column at quantiles learned on the training data.\"\"\"
    def __init__(self, low=.01, high=.99): self.low, self.high = low, high
    def fit(self, X, y=None): self.lo_, self.hi_ = np.nanquantile(X, self.low, axis=0), np.nanquantile(X, self.high, axis=0); return self
    def transform(self, X): return np.clip(X, self.lo_, self.hi_)
    def get_feature_names_out(self, names=None): return names"""),
(M, "### Multicollinearity with the VIF\n`VIF = 1 / (1 - R²)`, where R² comes from predicting one feature with all the others. Above about 10, a coefficient cannot be interpreted on its own."),
(C, """from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
KEY = ["Overall Qual", "Gr Liv Area", "Total Bsmt SF", "1st Flr SF", "Garage Cars", "Garage Area", "Total Baths", "House Age", "TotRms AbvGrd"]
def vif(cols):
    Z = sm.add_constant(X_tr[cols].fillna(X_tr[cols].median()).astype(float))
    return pd.Series([variance_inflation_factor(Z.values, i) for i in range(1, Z.shape[1])], index=cols).sort_values(ascending=False)
print("before:"); print(vif(KEY).round(1).head(5))
REDUCED = [c for c in KEY if c not in ("Garage Area", "1st Flr SF", "TotRms AbvGrd")]
print("after dropping 3 redundant columns:"); print(vif(REDUCED).round(1))
sns.heatmap(X_tr[KEY].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0); plt.title("Correlations"); plt.show()"""),
(M, "### Reading an OLS table\nThe statistical view: coefficients, standard errors, p-values, then checks on the residuals."),
(C, """from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera
Z = sm.add_constant(X_tr[REDUCED].fillna(X_tr[REDUCED].median()).astype(float))
for name, target in {"price": y_tr, "log(price)": np.log1p(y_tr)}.items():
    r = sm.OLS(target, Z).fit()
    print(f"{name:11s} adj. R2={r.rsquared_adj:.3f}  Breusch-Pagan p={het_breuschpagan(r.resid, Z)[1]:.1e}  Durbin-Watson={durbin_watson(r.resid):.2f}  Jarque-Bera p={jarque_bera(r.resid)[1]:.1e}")
print(r.summary().tables[1])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].scatter(r.fittedvalues, r.resid, s=5); ax[0].axhline(0, color="r"); ax[0].set_title("Residuals vs fitted (log model)"); sm.qqplot(r.resid, line="s", ax=ax[1], markersize=3); plt.show()"""),
(M, "### Which houses pull the line?\n**Leverage**: a house with unusual characteristics. **Cook's distance**: how much all the coefficients move if this one house is removed. The usual limits are 2p/n and 4/n."),
(C, """inf = r.get_influence(); h, cook = inf.hat_matrix_diag, inf.cooks_distance[0]; n, p_ = Z.shape; bad = cook > 4 / n
H = np.einsum("ij,jk,ik->i", Z.values, np.linalg.inv(Z.T.values @ Z.values), Z.values); print("leverage by hand = statsmodels:", np.allclose(H, h), "| high leverage:", int((h > 2 * p_ / n).sum()), "| Cook > 4/n:", int(bad.sum()), "of", n)
r2_ = sm.OLS(np.log1p(y_tr)[~bad], Z[~bad]).fit(); print(pd.DataFrame({"all": r.params, "without influential houses": r2_.params}).round(5))
plt.figure(figsize=(8, 3.5)); plt.scatter(h, inf.resid_studentized_internal, s=300 * cook / cook.max() + 3, alpha=.5); plt.xlabel("leverage"); plt.ylabel("standardised residual"); plt.title("Bubble size = Cook's distance"); plt.show()"""),
(M, "These houses are real sales, so they stay in the data. The table tells us which coefficients depend on them."),
(M, "Breusch-Pagan rejects constant variance and Jarque-Bera rejects normal residuals. Predictions stay useful, but the p-values above should be read with caution."),
(M, "## 4. Model — a baseline, then candidates\nThe alpha values are chosen by cross-validation inside the training set."),
(C, """from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate, GridSearchCV
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), Winsorizer(), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="None"), OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)), cat_cols)])
def logged(est): return TransformedTargetRegressor(Pipeline([("pre", pre), ("reg", est)]), func=np.log1p, inverse_func=np.expm1)
cv = KFold(5, shuffle=True, random_state=42)
A = "regressor__reg__"
tuned = {}
for name, est, grid in [("Ridge", Ridge(), {A + "alpha": np.logspace(-1, 3, 9)}),
                        ("Lasso", Lasso(max_iter=20000), {A + "alpha": np.logspace(-4, -1.5, 8)}),
                        ("ElasticNet", ElasticNet(max_iter=20000), {A + "alpha": np.logspace(-4, -1.5, 6), A + "l1_ratio": [.2, .5, .8]})]:
    g = GridSearchCV(logged(est), grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=2).fit(X_tr, y_tr)
    tuned[name] = g.best_estimator_; print(name, {k.split("__")[-1]: round(float(v), 5) for k, v in g.best_params_.items()})
models = {"Baseline (mean)": DummyRegressor(), "OLS, 1 feature": make_pipeline(ColumnTransformer([("a", "passthrough", ["Gr Liv Area"])]), LinearRegression()),
          "OLS, all, log target": logged(LinearRegression()), **tuned,
          "RandomForest": logged(RandomForestRegressor(200, min_samples_leaf=2, n_jobs=2, random_state=42)),
          "HistGradientBoosting": logged(HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=42))}
rows = {}
for n, m in models.items():
    r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
    rows[n] = {"RMSE": -r["test_neg_root_mean_squared_error"].mean(), "RMSE std": r["test_neg_root_mean_squared_error"].std(), "MAE": -r["test_neg_mean_absolute_error"].mean(), "R2": r["test_r2"].mean()}
board = pd.DataFrame(rows).T.sort_values("RMSE"); board.round(3)"""),
(M, "### What regularisation does\nRidge shrinks all coefficients. Lasso sets many of them to exactly zero, so it also selects features."),
(C, """def coefs(m): r = m.regressor_; return pd.Series(r["reg"].coef_, index=r["pre"].get_feature_names_out())
ols, la, ri = (coefs(m.fit(X_tr, y_tr)) for m in (models["OLS, all, log target"], tuned["Lasso"], tuned["Ridge"]))
print(f"non-zero coefficients: OLS {(ols.abs() > 1e-8).sum()}, Ridge {(ri.abs() > 1e-8).sum()}, Lasso {(la.abs() > 1e-8).sum()} of {len(la)}")
top = la.abs().sort_values(ascending=False).head(12).index
pd.DataFrame({"Lasso": la[top], "Ridge": ri[top]}).sort_values("Lasso").plot.barh(figsize=(9, 5), title="Largest Lasso coefficients (log scale)"); plt.show()"""),
(M, "## 5. Evaluation\nThe model with the best cross-validated RMSE is evaluated **once** on the test set."),
(C, """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
def report(m, Xt):
    p = m.predict(Xt); return {"MAE": mean_absolute_error(y_te, p), "RMSE": mean_squared_error(y_te, p) ** .5, "R2": r2_score(y_te, p), "MAPE_pct": 100 * mean_absolute_percentage_error(y_te, p)}
best_name = board.index[0]; best = models[best_name].fit(X_tr, y_tr); base = models["Baseline (mean)"].fit(X_tr, y_tr)
print("chosen by CV:", best_name); print(pd.DataFrame({"baseline": report(base, X_te), best_name: report(best, X_te)}).round(3))
p = best.predict(X_te); plt.scatter(y_te, p, s=6); plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--"); plt.xlabel("real"); plt.ylabel("predicted"); plt.show()"""),
(M, "This town is far away and these sales are old (2006-2010). The dataset stays here because its 80 columns are perfect to practise. For a model that prices homes in France today, see [notebook 23](23_home_prices_france.ipynb)."),
(C, """save_metrics("ames_prices", {"model": best_name, **report(best, X_te), "baseline_RMSE": report(base, X_te)["RMSE"], "baseline_R2": report(base, X_te)["R2"]})"""),
(M, """## 6. Adapt it to your data
- [ ] Set the test set aside before looking at outliers, medians or correlations.
- [ ] Skewed positive target (prices, salaries)? Wrap the model in `TransformedTargetRegressor(log1p, expm1)`.
- [ ] VIF above 10: drop a column, combine columns, or use Ridge.
- [ ] Need a short list of useful columns? Lasso. Correlated groups of columns? ElasticNet.
- [ ] Outliers: check them one by one before removing anything, and write down the rule.
- [ ] Always scale features before Ridge, Lasso or ElasticNet: the penalty depends on units."""),
])

# ---------------------------------------------------------------- 11
build("11_multiclass_activity_sensors.ipynb", "Multi-class Classification — movement mode from phone sensors",
      "Six movement modes, 561 features: grouped validation, feature selection, PCA, class imbalance (weights and SMOTE), one-vs-rest ROC and error analysis.", [
(M, "## 1. Problem\nGuess **how a person is moving** (walking, going upstairs, going downstairs, sitting, standing, lying) from the accelerometer and gyroscope of a phone. This is the same family of problem as transport-mode detection: windows of sensor data, several classes, and several windows per person."),
(M, "## 2. Data\nUCI *Human Activity Recognition Using Smartphones* (Anguita et al., 2013, CC BY 4.0): 30 volunteers, 10 299 windows of 2.56 s, 561 features. Downloaded once (61 MB) and cached."),
(C, IMPORTS + """import io, zipfile, urllib.request
cache = Path.home() / ".cache/modellab"; cache.mkdir(parents=True, exist_ok=True); f = cache / "har.zip"
if not f.exists(): urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip", f)
z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(f).read("UCI HAR Dataset.zip")))
rd = lambda n: pd.read_csv(z.open(f"UCI HAR Dataset/{n}"), sep=r"\\s+", header=None)
names = [f"{i}_{n}" for i, n in rd("features.txt").values]   # the original names contain duplicates
labels = dict(rd("activity_labels.txt").values)
def part(p): return rd(f"{p}/X_{p}.txt").set_axis(names, axis=1).astype("float32"), rd(f"{p}/y_{p}.txt")[0].map(labels), rd(f"{p}/subject_{p}.txt")[0]
X_tr, y_tr, g_tr = part("train"); X_te, y_te, g_te = part("test")
print(X_tr.shape, X_te.shape, "| people in both parts:", set(g_tr) & set(g_te))
y_tr.value_counts().plot.barh(title="Training windows per class"); plt.show()"""),
(M, "## 3. Cleaning and exploration\nThe official split already puts **different people** in train and test. That matters: with a random split, windows of the same person land on both sides and the score looks better than it really is."),
(C, """print("missing:", int(X_tr.isna().sum().sum()), "| duplicated rows:", int(X_tr.duplicated().sum()))
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.boxplot(x=y_tr, y=X_tr[names[200]], ax=ax[0]); ax[0].set_title("Body acceleration magnitude (mean)"); ax[0].tick_params(axis="x", rotation=30)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
pca = PCA(random_state=42).fit(StandardScaler().fit_transform(X_tr)); cum = pca.explained_variance_ratio_.cumsum()
ax[1].plot(cum); ax[1].axhline(.95, color="r", ls="--"); ax[1].set_title(f"{(cum < .95).sum() + 1} components keep 95 % of the variance"); plt.show()"""),
(M, "### How much does a random split flatter the score?"),
(C, """from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
knn = make_pipeline(StandardScaler(), PCA(50, random_state=42), KNeighborsClassifier(5))
a = cross_val_score(knn, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")
b = cross_val_score(knn, X_tr, y_tr, cv=GroupKFold(5), groups=g_tr, scoring="f1_macro")
print(f"KNN macro-F1 | random folds {a.mean():.3f} | folds by person {b.mean():.3f}")"""),
(M, "## 4. Model — candidates compared with folds by person"),
(C, """from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC, SVC
cv = GroupKFold(5)
cands = {"Baseline": DummyClassifier(strategy="most_frequent"), "KNN + PCA": knn,
         "Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
         "RandomForest": RandomForestClassifier(150, max_features="sqrt", n_jobs=2, random_state=42),
         "Multinomial LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500)),
         "SVM (RBF) + PCA": make_pipeline(StandardScaler(), PCA(100, random_state=42), SVC(C=5, random_state=42))}
res = {n: cross_val_score(m, X_tr, y_tr, cv=cv, groups=g_tr, scoring="f1_macro") for n, m in cands.items()}
board = pd.DataFrame(res).agg(["mean", "std"]).T.sort_values("mean", ascending=False); board.round(3)"""),
(M, "### Do we need all 561 features?\nThree ways to select features, each one **inside** the pipeline so that validation folds never influence the choice."),
(C, """from functools import partial
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
clf = lambda: LogisticRegression(C=.1, max_iter=300)
sel = {"ANOVA F, k=60": SelectKBest(f_classif, k=60),
       "Mutual information, k=60": SelectKBest(partial(mutual_info_classif, random_state=42, n_neighbors=3), k=60),
       "RFE, 60 left": RFE(LinearSVC(C=.01, dual=False), n_features_to_select=60, step=.3)}
fs = {n: cross_val_score(make_pipeline(StandardScaler(), s, clf()), X_tr, y_tr, cv=GroupKFold(3), groups=g_tr, scoring="f1_macro").mean() for n, s in sel.items()}
fs["All 561"] = cross_val_score(make_pipeline(StandardScaler(), clf()), X_tr, y_tr, cv=GroupKFold(3), groups=g_tr, scoring="f1_macro").mean()
pd.Series(fs, name="macro-F1").sort_values(ascending=False).round(3)"""),
(M, "### When classes are imbalanced\nThis dataset is balanced, so we make two classes rare on purpose, in the training part only, and compare the usual remedies. SMOTE creates synthetic neighbours; it must run inside each training fold, which is what the `imblearn` pipeline does."),
(C, """from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as imb_pipeline
from sklearn.metrics import f1_score, recall_score
rng = np.random.default_rng(42); rare = ["WALKING_UPSTAIRS", "STANDING"]
keep = np.concatenate([rng.choice(np.where(y_tr == c)[0], 40 if c in rare else (y_tr == c).sum(), replace=False) for c in sorted(set(y_tr))])
Xi, yi = X_tr.iloc[keep], y_tr.iloc[keep]
opts = {"nothing": make_pipeline(StandardScaler(), PCA(50, random_state=42), LogisticRegression(max_iter=500)),
        "class_weight": make_pipeline(StandardScaler(), PCA(50, random_state=42), LogisticRegression(max_iter=500, class_weight="balanced")),
        "SMOTE": imb_pipeline(StandardScaler(), PCA(50, random_state=42), SMOTE(random_state=42), LogisticRegression(max_iter=500))}
groups_i = g_tr.iloc[keep]
from sklearn.model_selection import cross_val_predict, StratifiedGroupKFold
rows = {}
for n, m in opts.items():
    p = cross_val_predict(m, Xi, yi, cv=StratifiedGroupKFold(4), groups=groups_i)
    rows[n] = {"macro-F1": f1_score(yi, p, average="macro"), **{f"recall {c}": recall_score(yi, p, labels=[c], average=None)[0] for c in rare}}
pd.DataFrame(rows).T.round(3)"""),
(M, "## 5. Evaluation of the chosen model on people it has never seen"),
(C, """from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
best_name = board.index[0]; best = cands[best_name].fit(X_tr, y_tr); pred = best.predict(X_te); base = cands["Baseline"].fit(X_tr, y_tr).predict(X_te)
print("chosen by CV:", best_name); print(classification_report(y_te, pred, digits=3))
score = best.predict_proba(X_te) if hasattr(best, "predict_proba") else best.decision_function(X_te)
Y = label_binarize(y_te, classes=best.classes_)
fig, ax = plt.subplots(1, 2, figsize=(14, 5)); ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[0], xticks_rotation=40, colorbar=False)
for i, c in enumerate(best.classes_): fpr, tpr, _ = roc_curve(Y[:, i], score[:, i]); ax[1].plot(fpr, tpr, label=c)
auc = roc_auc_score(Y, score, average="macro"); ax[1].legend(fontsize=7); ax[1].set_title(f"One-vs-rest ROC, macro AUC {auc:.3f}"); plt.show()
metrics = {"model": best_name, "accuracy": accuracy_score(y_te, pred), "F1_macro": f1_score(y_te, pred, average="macro"), "ROC_AUC_ovr": auc, "baseline_accuracy": accuracy_score(y_te, base)}
save_metrics("har_multiclass", metrics)"""),
(C, """# Error analysis: which pairs are confused, and is it the same people every time?
err = pd.DataFrame({"real": y_te, "pred": pred, "person": g_te})[lambda d: d.real != d.pred]
print(err.groupby(["real", "pred"]).size().sort_values(ascending=False).head(4))
print("\\nerror rate per person:"); print((err.groupby("person").size() / g_te.value_counts()).fillna(0).sort_values(ascending=False).round(3).head(5))"""),
(M, """## 6. Adapt it to your data
- [ ] Several rows per person, device or customer? Split by group (`GroupKFold`), never at random.
- [ ] Report macro-F1 and the confusion matrix, not only accuracy.
- [ ] Put scaling, PCA and feature selection inside the pipeline.
- [ ] Rare classes: try `class_weight="balanced"` first, SMOTE second, and check recall on the rare class.
- [ ] Transport modes: replace the features with mean, min, max and std of each sensor per window."""),
])

# ---------------------------------------------------------------- 12
build("12_trees_to_boosting.ipynb", "From one Decision Tree to XGBoost — hourly bike demand",
      "Gini and entropy, pruning, bagging, random forest, gradient boosting, XGBoost with early stopping, and three ways to tune.", [
(M, "## 1. Problem\nHow many bikes will be rented **in the next hour**? A single tree is easy to read but unstable. Ensembles fix that in two ways: *bagging* averages many independent trees, *boosting* adds small trees that correct the previous ones."),
(M, "## 2. Data\n`bike_sharing_hour.csv.gz`: 17 379 hours in Washington D.C., 2011-2012 (UCI, CC BY 4.0). `casual` and `registered` add up to the target, so they must be removed: keeping them is a classic **leak**."),
(C, IMPORTS + """df = pd.read_csv(data_path("data/bike_sharing_hour.csv.gz"), parse_dates=["dteday"]); print(df.shape)
fig, ax = plt.subplots(1, 2, figsize=(14, 3.5)); df.groupby("dteday")["cnt"].sum().plot(ax=ax[0], title="Rentals per day")
sns.lineplot(data=df, x="hr", y="cnt", hue="workingday", ax=ax[1], errorbar=None).set_title("Average by hour"); plt.show()"""),
(M, "## 3. Cleaning — a split that respects time\nThe model will predict the future, so the test set is the **last two months** and validation folds always come after their training data."),
(C, """df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
FEATS = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "hum", "windspeed"]
cut = pd.Timestamp("2012-11-01"); tr, te = df[df.dteday < cut], df[df.dteday >= cut]
X_tr, y_tr, X_te, y_te = tr[FEATS], tr["cnt"], te[FEATS], te["cnt"]; print(X_tr.shape, X_te.shape)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
cv = TimeSeriesSplit(4)"""),
(M, "### How a tree chooses its questions\nA split is good when the two groups are purer than before. **Gini** and **entropy** measure impurity for classes; a regression tree uses the variance."),
(C, """gini = lambda p: 1 - sum(q ** 2 for q in p); entropy = lambda p: -sum(q * np.log2(q) for q in p if q > 0)
print(pd.DataFrame({"group": ["10 / 0", "7 / 3", "5 / 5"], "gini": [gini(p) for p in ([1, 0], [.7, .3], [.5, .5])], "entropy": [entropy(p) for p in ([1, 0], [.7, .3], [.5, .5])]}).round(3))
def best_split(x, y):   # one step of a regression tree, by hand
    return min(((np.var(y[x <= t]) * (x <= t).sum() + np.var(y[x > t]) * (x > t).sum(), t) for t in np.unique(x)[:-1]))[1]
print("best first question on the hour, by hand: hr <=", best_split(X_tr["hr"].values, y_tr.values))
from sklearn.tree import DecisionTreeRegressor, plot_tree
small = DecisionTreeRegressor(max_depth=2).fit(X_tr[["hr"]], y_tr); print("scikit-learn: hr <=", small.tree_.threshold[0])
show = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X_tr, y_tr); plt.figure(figsize=(16, 6)); plot_tree(show, feature_names=FEATS, filled=True, fontsize=8, impurity=False); plt.show()"""),
(M, "### Depth: from too simple to memorising"),
(C, """rows = []
for d in [2, 4, 6, 8, 10, 14, 20]:
    m = DecisionTreeRegressor(max_depth=d, random_state=42)
    rows.append((d, m.fit(X_tr, y_tr).score(X_tr, y_tr), cross_val_score(m, X_tr, y_tr, cv=cv).mean()))
r = pd.DataFrame(rows, columns=["max_depth", "train R2", "validation R2"]).set_index("max_depth"); r.plot(marker="o", title="Train keeps rising, validation does not"); plt.show()"""),
(M, "## 4. Model — bagging against boosting"),
(C, """import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor
class HourAverage(RegressorMixin, BaseEstimator):
    \"\"\"Honest baseline: the average of past rentals for this hour and type of day.\"\"\"
    def fit(self, X, y): self.t_ = y.groupby([X["hr"], X["workingday"]]).mean(); self.is_fitted_ = True; return self
    def predict(self, X): return self.t_.reindex(pd.MultiIndex.from_frame(X[["hr", "workingday"]])).fillna(self.t_.mean()).values
models = {"Mean": DummyRegressor(), "Hour average": HourAverage(), "One tree": DecisionTreeRegressor(max_depth=10, random_state=42),
          "Bagging": BaggingRegressor(DecisionTreeRegressor(), 60, n_jobs=2, random_state=42),
          "Random forest": RandomForestRegressor(150, max_features=.6, min_samples_leaf=2, n_jobs=2, random_state=42),
          "Gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=.08, random_state=42),
          "XGBoost": xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=.05, subsample=.8, colsample_bytree=.8, n_jobs=2, random_state=42)}
rows = {n: -cross_val_score(m, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error") for n, m in models.items()}
pd.DataFrame(rows).agg(["mean", "std"]).T.sort_values("mean").round(1).rename(columns={"mean": "RMSE (validation)"})"""),
(M, "### Early stopping\nBoosting can overfit if it adds too many trees. We watch the last part of the training period and stop when it no longer improves."),
(C, """k = int(len(X_tr) * .85)
es = xgb.XGBRegressor(n_estimators=3000, learning_rate=.05, max_depth=6, subsample=.8, colsample_bytree=.8, early_stopping_rounds=50, eval_metric="rmse", n_jobs=2, random_state=42)
es.fit(X_tr[:k], y_tr[:k], eval_set=[(X_tr[:k], y_tr[:k]), (X_tr[k:], y_tr[k:])], verbose=False); h = es.evals_result()
plt.plot(h["validation_0"]["rmse"], label="train"); plt.plot(h["validation_1"]["rmse"], label="validation"); plt.axvline(es.best_iteration, color="r", ls="--", label=f"stop at {es.best_iteration}"); plt.legend(); plt.xlabel("trees"); plt.ylabel("RMSE"); plt.show()"""),
(M, "### Three ways to search for hyper-parameters, same budget (16 trials)\n**Grid** tries fixed combinations, **random** draws them, **Optuna** uses past trials to choose the next one."),
(C, """import optuna, time
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
optuna.logging.set_verbosity(optuna.logging.WARNING)
fast = lambda **p: xgb.XGBRegressor(n_estimators=250, n_jobs=2, random_state=42, **p); S = "neg_root_mean_squared_error"; out = {}
t = time.time(); g = GridSearchCV(fast(), {"max_depth": [4, 8], "learning_rate": [.05, .15], "subsample": [.7, 1], "colsample_bytree": [.7, 1]}, cv=cv, scoring=S).fit(X_tr, y_tr); out["Grid"] = (-g.best_score_, time.time() - t, g.best_params_)
t = time.time(); rs = RandomizedSearchCV(fast(), {"max_depth": randint(3, 11), "learning_rate": loguniform(.02, .3), "subsample": uniform(.6, .4), "colsample_bytree": uniform(.6, .4)}, n_iter=16, cv=cv, scoring=S, random_state=42).fit(X_tr, y_tr); out["Random"] = (-rs.best_score_, time.time() - t, rs.best_params_)
def objective(tr_):
    p = {"max_depth": tr_.suggest_int("max_depth", 3, 10), "learning_rate": tr_.suggest_float("learning_rate", .02, .3, log=True), "subsample": tr_.suggest_float("subsample", .6, 1), "colsample_bytree": tr_.suggest_float("colsample_bytree", .6, 1)}
    return -cross_val_score(fast(**p), X_tr, y_tr, cv=cv, scoring=S).mean()
t = time.time(); st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42)); st.optimize(objective, n_trials=16); out["Optuna"] = (st.best_value, time.time() - t, st.best_params)
tab = pd.DataFrame(out, index=["RMSE (validation)", "seconds", "params"]).T; print(tab.iloc[:, :2].astype(float).round(1)); best_p = min(out.values(), key=lambda v: v[0])[2]; print(best_p)
plt.plot(np.minimum.accumulate([x.value for x in st.trials]), "o-"); plt.title("Optuna: best validation RMSE so far"); plt.xlabel("trial"); plt.show()"""),
(M, "## 5. Evaluation on the last two months"),
(C, """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def rep(m): p = np.clip(m.fit(X_tr, y_tr).predict(X_te), 0, None); return {"MAE": mean_absolute_error(y_te, p), "RMSE": mean_squared_error(y_te, p) ** .5, "R2": r2_score(y_te, p)}
final = fast(**best_p); tab = pd.DataFrame({"Hour average": rep(models["Hour average"]), "Random forest": rep(models["Random forest"]), "XGBoost tuned": rep(final)}).T; print(tab.round(3))
m, b = tab.loc["XGBoost tuned"], tab.loc["Hour average"]
save_metrics("bike_xgboost", {**m.to_dict(), "baseline_RMSE": b.RMSE, "baseline_R2": b.R2})
wk = te.iloc[:24 * 7]; plt.figure(figsize=(13, 3)); plt.plot(wk["cnt"].values, label="real"); plt.plot(final.predict(wk[FEATS]), label="predicted"); plt.legend(); plt.title("First test week"); plt.show()"""),
(M, "### Which features matter?\nThe importance built into tree models favours columns with many values. **Permutation importance** on unseen data asks a better question: how much worse does the model get if I shuffle this column?"),
(C, """from sklearn.inspection import permutation_importance
pi = permutation_importance(final, X_te, y_te, n_repeats=5, random_state=42)
pd.DataFrame({"built-in": final.feature_importances_, "permutation": pi.importances_mean / pi.importances_mean.sum()}, index=FEATS).sort_values("permutation").plot.barh(figsize=(8, 4)); plt.show()"""),
(M, """## 6. Adapt it to your data
- [ ] Remove any column that is computed from the target or known only afterwards.
- [ ] Data ordered in time? `TimeSeriesSplit` and a test set at the end.
- [ ] Start with a random forest: good results with almost no tuning. Then try boosting.
- [ ] Boosting: small learning rate, early stopping, depth between 3 and 8.
- [ ] Trees cannot predict above the largest value seen in training: if demand grows, model the growth separately."""),
])

# ---------------------------------------------------------------- 13
build("13_unemployment_forecasting.ipynb", "Forecasting Unemployment — do its drivers beat a naive guess?",
      "Leading indicators with their real publication delays, several model families, and one honest test on years kept aside.", [
(M, "## 1. Problem\nForecast the **French unemployment rate** a few months ahead. The rate moves slowly, so *it will stay the same* is hard to beat. But unemployment is not pure chance: companies announce hiring plans, households worry, growth slows down. Do these drivers help?"),
(M, "## 2. Data\n- `unemployment_france_monthly.csv`: harmonised rate, seasonally adjusted, since 1983 (OECD via FRED);\n- `unemployment_worldbank_yearly.csv`: seven countries, yearly;\n- `unemployment_drivers_france.csv`: the rate and ten drivers from Eurostat and INSEE. Surveys: household fear of unemployment, household confidence, hiring plans in services and construction, economic sentiment, business climate, employment climate. Later data: growth, registered jobseekers, temporary jobs."),
(C, IMPORTS + """import time
s = pd.read_csv(data_path("data/unemployment_france_monthly.csv"), parse_dates=["month"], index_col="month")["unemployment_rate"].asfreq("MS")
w = pd.read_csv(data_path("data/unemployment_worldbank_yearly.csv"), index_col="year")
D = pd.read_csv(data_path("data/unemployment_drivers_france.csv"), index_col="month"); D.index = pd.PeriodIndex(D.index, freq="M"); u = D["unemployment_rate"]
print(D.apply(lambda c: pd.Series({"first month": str(c.first_valid_index()), "last month": str(c.last_valid_index()), "values": c.notna().sum()})).T)
fig, ax = plt.subplots(1, 3, figsize=(18, 4)); s.plot(ax=ax[0], title="France, monthly (%)"); w.plot(ax=ax[1], title="Seven countries, yearly (%)"); z = D[["unemployment_rate", "employment_climate"]].dropna(); ((z - z.mean()) / z.std()).plot(ax=ax[2], title="Rate and employment climate (same scale)"); plt.show()"""),
(M, "## 3. Cleaning and statistical checks"),
(C, """from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
warnings.filterwarnings("ignore")
print("missing months:", int(s.isna().sum()))
z = np.abs(stats.zscore(w, nan_policy="omit")); print("country-years with |z| > 3:", int((z > 3).sum().sum()))
def adf(x): return adfuller(x.dropna())[1]
print(pd.DataFrame({"mean": w.mean(), "std": w.std(), "ADF p (level)": w.apply(adf), "ADF p (diff)": w.diff().apply(adf), "Shapiro p": w.apply(lambda c: stats.shapiro(c.dropna())[1])}).round(3))
for n, x in {"level": s, "first difference": s.diff().dropna()}.items(): print(f"France {n:17s} ADF p={adf(x):.4f}  KPSS p={kpss(x, nlags='auto')[1]:.4f}")"""),
(M, "ADF: a small p-value suggests a stationary series. KPSS asks the opposite question, so using both is safer. Here the level is not stationary: we will predict the **change** from the last known rate."),
(C, """from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
fig, ax = plt.subplots(1, 4, figsize=(22, 4)); sns.heatmap(w.corr(), annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax[0], cbar=False); ax[0].set_title("Countries: levels"); sns.heatmap(w.diff().corr(), annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax[1], cbar=False); ax[1].set_title("Countries: yearly changes")
plot_acf(s.diff().dropna(), lags=24, ax=ax[2]); plot_pacf(s.diff().dropna(), lags=24, ax=ax[3]); plt.tight_layout(); plt.show()"""),
(M, "Two trending series can look correlated without any link (*spurious correlation*). The correlation of **changes** is the one to read."),
(M, """### What do we really know on the day of the forecast?
This is the easiest place to cheat without noticing. We stand in the first days after month `o`:

| Data | Latest value we may use |
|---|---|
| unemployment rate | month `o - 1` |
| surveys | month `o` (published before the month ends) |
| growth | a quarter that ended by `o - 1` |
| registered jobseekers | a quarter that ended by `o - 2` |
| temporary jobs | a quarter that ended by `o - 3` |

One limit remains: these are today's corrected figures, not the first versions published at the time. It can only flatter the models, not the naive guess."""),
(C, """last = u.shift(1); F = pd.DataFrame(index=D.index)
for l in (1, 2, 3, 6, 12): F[f"own_{l}"] = last - last.shift(l)
SURVEYS = ["expect_unemployment_households", "household_confidence", "hiring_plans_services", "hiring_plans_construction", "economic_sentiment", "business_climate", "employment_climate"]
for c in SURVEYS: F["s_" + c], F["s3_" + c] = D[c], D[c] - D[c].shift(3)          # level and 3-month change
for c, delay in {"gdp_growth_q": 1, "registered_jobseekers_q": 2, "temp_jobs_q": 3}.items():
    q = D[c].dropna(); q = q if c == "gdp_growth_q" else np.log(q).diff() * 100; F["q_" + c] = q.reindex(D.index).ffill(limit=5).shift(delay)
own = [c for c in F if c.startswith("own")]; key = own + [p + c for c in ("employment_climate", "expect_unemployment_households") for p in ("s_", "s3_")]
surveys = own + [c for c in F if c.startswith("s")]; everything = surveys + [c for c in F if c.startswith("q")]; print(len(own), "own-past features,", len(surveys), "with surveys,", len(everything), "with everything")"""),
(M, "## 4. Model\n### 4a. Only the past of the curve: ARIMA and friends\nThe order is chosen by AIC on data before 2015, then each model is replayed from many starting dates (*rolling origin*)."),
(C, """import itertools
from statsmodels.tsa.arima.model import ARIMA
warnings.filterwarnings("ignore")   # statsmodels switches its own warnings back on
log_s = np.log(s); past = log_s[:"2014"]; aic = {}
for o in itertools.product(range(4), [1], range(4)):
    try: aic[o] = ARIMA(past, order=o).fit().aic
    except Exception: pass
ORDER = min(aic, key=aic.get); print("best by AIC:", ORDER); H = 12; rows = []
for o in pd.date_range("2015-01-01", s.index.max() - pd.DateOffset(months=H), freq="6MS"):
    h, real = log_s[:o], s[o:].iloc[1:H + 1].values; d = (h.iloc[-1] - h.iloc[-13]) / 12; t = np.arange(len(h))
    f = {"Naive (last value)": np.repeat(h.iloc[-1], H), "Drift (last year)": h.iloc[-1] + d * np.arange(1, H + 1), "Linear trend": np.polyval(np.polyfit(t, h, 1), np.arange(len(h), len(h) + H)), f"ARIMA{ORDER}": ARIMA(h, order=ORDER).fit().forecast(H).values}
    rows += [("2015-2020" if o.year < 2021 else "2021 and later", n, np.abs(np.exp(v) - real).mean()) for n, v in f.items()]
uni = pd.DataFrame(rows, columns=["start", "model", "MAE"]).pivot_table(index="model", columns="start", values="MAE"); print("average error over the next 12 months, in points"); uni.round(3)"""),
(M, "ARIMA only knows the past of the curve, and it does not beat *no change*."),
(M, """### 4b. With the drivers
For each horizon we compare model families **on forecasts made from 2005 to 2018 only** (this includes the 2008 crisis). Every six months the models are trained again, using only targets already known on that day. The rule is fixed now: for each horizon, the model with the smallest error on 2005-2018 goes to the final test."""),
(C, """from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 13)))
enet = lambda: make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=.5, alphas=25, cv=TimeSeriesSplit(4)))
forest = lambda: RandomForestRegressor(150, min_samples_leaf=8, max_features=.4, random_state=0, n_jobs=2)
CAND = {"own past, linear": (ridge, own), "key surveys, ridge": (ridge, key), "surveys, ridge": (ridge, surveys), "all, ridge": (ridge, everything), "all, elastic net": (enet, everything), "surveys, forest": (forest, surveys), "all, forest": (forest, everything)}
def replay(h, start, end):
    y = u.shift(-(h - 1)) - last; out, fit = [], {}          # change between the last known month and h months later
    for i, o in enumerate(pd.period_range(start, end, freq="M")):
        if pd.isna(y.get(o, np.nan)): continue
        r = {"origin": o, "real": y[o], "naive": 0., "drift": h * F["own_12"][o] / 12}
        for n, (make, cols) in CAND.items():
            if i % 6 == 0: T = F.index[(F.index <= o - h) & (F.index >= "1996-09")]; T = T[F.loc[T, cols].notna().all(axis=1) & y[T].notna()]; fit[n] = make().fit(F.loc[T, cols], y[T])
            r[n] = fit[n].predict(F.loc[[o], cols])[0]
        out.append(r)
    P = pd.DataFrame(out).set_index("origin"); P["average of models"] = P[list(CAND)].mean(axis=1); return P
mae = lambda P: P.drop(columns="real").sub(P["real"], axis=0).abs().mean(); t0 = time.time()
dev = pd.DataFrame({h: mae(replay(h, "2005-01", pd.Period("2018-12") - h + 1)) for h in (1, 3, 6, 12)}); print(f"{time.time() - t0:.0f} s | error compared with the naive guess, 2005-2018 (negative = better)"); print((100 * (dev / dev.loc["naive"] - 1)).round(1).rename(columns=lambda h: f"{h} months"))
CHOICE = {h: dev[h].idxmin() for h in dev}; print("chosen, before seeing 2019:", CHOICE)"""),
(M, "On those years the drivers clearly help, most of all six months ahead: surveys saw the 2008 crisis coming before the unemployment rate did."),
(M, "## 5. Evaluation — the years kept aside (2019 and later)\nOne look, with the models chosen above. The Diebold-Mariano test asks whether the gap with the naive guess could be luck (above 0.05: it could)."),
(C, """def dm(a, b, h):
    d = (a.abs() - b.abs()).values; n = len(d); e = d - d.mean(); v = e @ e / n + 2 * sum((1 - l / (h + 1)) * (e[l:] @ e[:-l]) / n for l in range(1, h + 1)); return 2 * stats.norm.sf(abs(d.mean() / np.sqrt(v / n)))
rows, KEEP = [], {}
for h, c in CHOICE.items():
    P = KEEP[h] = replay(h, "2019-01", D.index.max()); e = P.drop(columns="real").sub(P["real"], axis=0); covid = (P.index >= "2020-01") & (P.index <= "2021-12"); g = lambda m: 100 * (e.loc[m, c].abs().mean() / e.loc[m, "naive"].abs().mean() - 1)
    rows.append({"months ahead": h, "model": c, "forecasts": len(P), "error": e[c].abs().mean(), "naive error": e["naive"].abs().mean(), "gap %": g(e.index == e.index), "gap % without 2020-21": g(~covid), "2005-2018 gap %": 100 * (dev.loc[c, h] / dev.loc["naive", h] - 1), "DM p-value": dm(e[c], e["naive"], h)})
final = pd.DataFrame(rows).set_index("months ahead"); final.round(3)"""),
(C, """h = min(CHOICE, key=lambda k: dev.loc[CHOICE[k], k] / dev.loc["naive", k]); c, P = CHOICE[h], KEEP[h]; base = last.reindex(P.index); when = [str(o + h - 1) for o in P.index]
plt.figure(figsize=(12, 4)); plt.plot(when, base + P["real"], label="real"); plt.plot(when, base + P[c], label=f"{c}, {h} months before"); plt.plot(when, base, ls=":", label="naive guess"); plt.xticks(when[::12]); plt.legend(); plt.title(f"Unemployment rate and what was forecast {h} months earlier"); plt.show()
r = final.loc[h]; save_metrics("unemployment_fr_arima", {"MAE": r["error"], "naive_MAE": r["naive error"], "horizon_months": h, "gap_2005_2018_pct": r["2005-2018 gap %"], "gap_final_pct": r["gap %"]})"""),
(C, DEMO + """save_demo("unemployment", {"kind": "experiment", "n": len(P), "horizon": h, "dates": when, "real": (base + P["real"]).round(2).tolist(), "pred": (base + P[c]).round(2).tolist(), "naive": base.round(2).tolist(),
    "rows": [[int(k), round(v["2005-2018 gap %"], 1), round(v["gap %"], 1), round(v["DM p-value"], 2), round(v["error"], 3), round(v["naive error"], 3)] for k, v in final.iterrows()]})"""),
(M, """**Reading the result.** Unemployment has causes, and on 2005-2018 the drivers did help a lot. On the years kept aside the advantage disappears: no gap is large enough to rule out luck. Two reasons are likely. In 2020-21, furlough schemes and lockdowns broke the usual link between hiring plans and unemployment. In the calm years, the rate moves by about 0.1 to 0.3 point, close to the size of its own later corrections.

Another model from the list may look better on the final years. Choosing it now would mean choosing with the answers in hand, so we do not. The honest conclusion: for this series and these horizons, use *no change* with an interval, and read the surveys as a **warning light**, not as a precise forecast. That is why the site shows this work as an experiment, not as a prediction tool.

*Not used:* job vacancies (published since 2003 only, too short to learn from before 2005), industry hiring plans (the Eurostat series stops in 2024), and the OECD leading indicator (each new month rewrites its past, so it would leak the future)."""),
(M, """## 6. Adapt it to your data
- [ ] Always include the naive forecast. If a model does not beat it, use the naive forecast.
- [ ] For every driver, write down the day it is really published, and shift it.
- [ ] Choose the model on one period, judge it once on a later one, and accept the answer.
- [ ] Compare changes, not levels, when you look for links.
- [ ] A good score on the past can come from one single event (here, 2008): look at several periods."""),
])

# ---------------------------------------------------------------- 14
build("14_statistics_hypothesis_tests.ipynb", "Statistics and Hypothesis Tests — which test, when, and what it says",
      "Descriptive statistics, distributions, normality, t-test, Mann-Whitney, ANOVA, chi-square, correlation, bootstrap and multiple testing.", [
(M, "## 1. Problem\nTwo groups have different averages. Is the difference **real or just chance**? A test gives a p-value: the probability of seeing a gap at least this large if there were no difference. It does not say how big or how useful the difference is, so we always add an **effect size** and an interval."),
(M, "## 2. Data\n`penguins.csv`: 344 penguins of three species, Palmer Station, Antarctica (CC0)."),
(C, IMPORTS + """from scipy import stats
df = pd.read_csv(data_path("data/penguins.csv")); print(df.shape); df.head(3)"""),
(M, "## 3. Cleaning and description"),
(C, """print(df.isna().sum()[lambda s: s > 0]); df = df.dropna(subset=["sex", "body_mass_g"]).reset_index(drop=True)
g = df.groupby("species")["body_mass_g"]
print(pd.DataFrame({"n": g.size(), "mean": g.mean(), "median": g.median(), "variance": g.var(), "std": g.std(), "Q1": g.quantile(.25), "Q3": g.quantile(.75), "skew": g.skew(), "kurtosis": g.apply(pd.Series.kurt)}).round(2))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5)); sns.histplot(data=df, x="body_mass_g", hue="species", kde=True, ax=ax[0]); sns.boxplot(data=df, x="species", y="body_mass_g", ax=ax[1]); sns.violinplot(data=df, x="species", y="body_mass_g", hue="sex", split=True, ax=ax[2]); plt.show()"""),
(M, "### Distributions in one minute\nThe binomial law counts successes; the average of many draws tends to a normal law, whatever the original shape (central limit theorem)."),
(C, """n, p = 20, .3; k = np.arange(n + 1); rng = np.random.default_rng(42)
print(f"binomial(20, 0.3): P(X=6)={stats.binom.pmf(6, n, p):.3f}  P(X<=4)={stats.binom.cdf(4, n, p):.3f}  95% quantile={stats.binom.ppf(.95, n, p):.0f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 3)); ax[0].bar(k, stats.binom.pmf(k, n, p)); ax[0].set_title("Binomial(20, 0.3)")
for a, m in zip(ax[1:], (1, 40)): a.hist(rng.exponential(1, (5000, m)).mean(1), bins=50); a.set_title(f"Average of {m} exponential draw(s)")
plt.show()"""),
(M, "## 4. Model — choose the right test\n| Question | Normal data | Otherwise |\n|---|---|---|\n| 2 groups | Welch t-test | Mann-Whitney |\n| 3+ groups | ANOVA, then Tukey | Kruskal-Wallis |\n| 2 categories | chi-square | Fisher exact |\n| 2 numbers | Pearson | Spearman |"),
(C, """ad, ch, ge = (df.loc[df.species == s, "body_mass_g"] for s in ("Adelie", "Chinstrap", "Gentoo"))
print("Normality (Shapiro):", {n: round(float(stats.shapiro(x)[1]), 3) for n, x in zip(("Adelie", "Chinstrap", "Gentoo"), (ad, ch, ge))})
print("Equal variances (Levene) p =", round(stats.levene(ad, ch, ge)[1], 3))
def cohen_d(a, b): return (a.mean() - b.mean()) / np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
for n, a, b in (("Chinstrap vs Adelie", ch, ad), ("Gentoo vs Adelie", ge, ad)):
    t = stats.ttest_ind(a, b, equal_var=False); lo, hi = t.confidence_interval()
    print(f"{n:20s} gap={a.mean() - b.mean():7.1f} g  95% CI [{lo:.0f}, {hi:.0f}]  Welch p={t.pvalue:.2g}  Mann-Whitney p={stats.mannwhitneyu(a, b)[1]:.2g}  Cohen d={cohen_d(a, b):.2f}")"""),
(C, """import statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
print("one-way ANOVA p =", f"{stats.f_oneway(ad, ch, ge)[1]:.2g}", "| Kruskal p =", f"{stats.kruskal(ad, ch, ge)[1]:.2g}")
print(pairwise_tukeyhsd(df.body_mass_g, df.species))
fit = smf.ols("body_mass_g ~ C(species) * C(sex)", df).fit(); an = sm.stats.anova_lm(fit, typ=2); an["eta2"] = an.sum_sq / an.sum_sq.sum(); print(an.round(3))"""),
(C, """tab = pd.crosstab(df.species, df.island); chi2, pv, dof, exp = stats.chi2_contingency(tab); print(tab, f"\\nspecies x island: chi2={chi2:.0f}, dof={dof}, p={pv:.2g}, Cramer V={np.sqrt(chi2 / tab.values.sum() / (min(tab.shape) - 1)):.2f}")
t2 = pd.crosstab(df.species, df.sex); print("species x sex: p =", round(stats.chi2_contingency(t2)[1], 3), "- no evidence of a link")
# One group against a reference value (one-sided), and one variable against expected shares
t1 = stats.ttest_1samp(ge, 5000, alternative="greater"); print(f"Gentoo heavier than 5 kg on average? mean {ge.mean():.0f} g, p={t1.pvalue:.3f}")
obs = df.species.value_counts(); print("species equally frequent? goodness of fit p =", f"{stats.chisquare(obs)[1]:.2g}", obs.to_dict())"""),
(M, "### Correlation can change sign (Simpson's paradox)"),
(C, """a, b = "bill_length_mm", "bill_depth_mm"
print("all penguins:  Pearson r = %.2f (p=%.1g), Spearman = %.2f" % (*stats.pearsonr(df[a], df[b]), stats.spearmanr(df[a], df[b])[0]))
print(df.groupby("species").apply(lambda d: stats.pearsonr(d[a], d[b])[0], include_groups=False).round(2))
R = [smf.ols(f"{c} ~ C(species)", df).fit().resid for c in (a, b)]; print("partial correlation, species removed: %.2f" % stats.pearsonr(*R)[0])
sns.lmplot(data=df, x=a, y=b, hue="species", height=3.5, aspect=1.6); plt.title("Negative overall, positive inside each species"); plt.show()"""),
(M, "### Linear regression inference by hand\nStandard errors come from $\\hat\\sigma^2 (X^TX)^{-1}$. We rebuild the table and compare it with `statsmodels`."),
(C, """X = np.column_stack([np.ones(len(df)), df.flipper_length_mm, df.bill_length_mm]); y = df.body_mass_g.values
beta = np.linalg.solve(X.T @ X, X.T @ y); res = y - X @ beta; dof = len(y) - X.shape[1]; s2 = res @ res / dof
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); tval = beta / se; pval = 2 * stats.t.sf(np.abs(tval), dof)
r2 = 1 - res @ res / ((y - y.mean()) ** 2).sum(); print(pd.DataFrame({"beta": beta, "se": se, "t": tval, "p": pval}, index=["const", "flipper", "bill"]).round(4)); print("R2", round(r2, 3), "| adjusted", round(1 - (1 - r2) * (len(y) - 1) / dof, 3))
m = sm.OLS(y, X).fit(); print("same as statsmodels:", np.allclose(m.params, beta), np.allclose(m.bse, se))"""),
(M, "## 5. Evaluation — how far can we trust a p-value?\n**Bootstrap** gives an interval without assuming a law. **Multiple testing**: 100 useless tests give about 5 false alarms at 5 %."),
(C, """from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
bs = stats.bootstrap((ch, ad), lambda a, b, axis: np.median(a, axis=axis) - np.median(b, axis=axis), n_resamples=5000, method="percentile", rng=np.random.default_rng(42)).confidence_interval
print(f"bootstrap 95% CI for the gap between medians, Chinstrap - Adelie: [{bs.low:.0f}, {bs.high:.0f}] g")
rng = np.random.default_rng(0); pv = [stats.ttest_ind(rng.normal(size=50), rng.normal(size=50))[1] for _ in range(1000)]
print("1000 tests with NO real effect: raw", sum(p < .05 for p in pv), "| Bonferroni", multipletests(pv, method="bonferroni")[0].sum(), "| Benjamini-Hochberg", multipletests(pv, method="fdr_bh")[0].sum())
print("people needed per group to detect a small effect (d=0.2) 80% of the time:", int(np.ceil(TTestIndPower().solve_power(.2, power=.8, alpha=.05))))"""),
(M, """## 6. Adapt it to your data
- [ ] Write the question and the test **before** looking at the result.
- [ ] Look at the plots first, then normality and variances, then choose the test from the table.
- [ ] Use Welch's t-test by default: it does not need equal variances.
- [ ] Report the size of the gap and its interval, not only the p-value.
- [ ] A large p-value is not proof that there is no effect: check the power.
- [ ] Many tests at once? Correct with Benjamini-Hochberg."""),
])

# ---------------------------------------------------------------- 15
build("15_pca_optimisation.ipynb", "PCA from scratch and Optimisation — gradient descent, linear and integer programming",
      "Two pieces of maths behind machine learning: compressing data with eigenvectors, and finding the best solution under constraints.", [
(M, "## 1. Problem\nTwo questions that come back everywhere: how to **summarise many correlated columns** in a few axes, and how to **find the best decision** when resources are limited."),
(M, "## 2. Data\nThe penguin measurements for PCA; small made-up planning problems for optimisation."),
(C, IMPORTS + """df = pd.read_csv(data_path("data/penguins.csv")).dropna().reset_index(drop=True)
cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]; df[cols].describe().round(1)"""),
(M, "## 3. Cleaning — standardise first\nPCA looks for the directions with the most variance. Without scaling, body mass in grams would win only because its numbers are larger."),
(C, """Z = ((df[cols] - df[cols].mean()) / df[cols].std(ddof=0)).values; raw = np.linalg.eigvalsh(np.cov(df[cols].T))[::-1]
print("without scaling, share of the first axis:", round(raw[0] / raw.sum(), 4))"""),
(M, "## 4. Model\n### 4a. PCA by hand: eigenvectors of the correlation matrix"),
(C, """R = Z.T @ Z / len(Z); val, vec = np.linalg.eigh(R); o = val.argsort()[::-1]; val, vec = val[o], vec[:, o]
print(pd.DataFrame({"eigenvalue": val, "share": val / val.sum(), "cumulative": (val / val.sum()).cumsum()}, index=[f"PC{i}" for i in range(1, 5)]).round(3))
S = Z @ vec; load = vec * np.sqrt(val)            # loadings = correlation between a column and an axis
from sklearn.decomposition import PCA
print("same as scikit-learn (up to sign):", np.allclose(np.abs(PCA().fit_transform(Z)), np.abs(S)))
U, sv, Vt = np.linalg.svd(Z, full_matrices=False); print("same with the SVD:", np.allclose(sv ** 2 / len(Z), val))
fig, ax = plt.subplots(1, 2, figsize=(12, 5)); sns.scatterplot(x=S[:, 0], y=S[:, 1], hue=df.species, ax=ax[0]); ax[0].set_title("Penguins on the first two axes")
ax[1].add_patch(plt.Circle((0, 0), 1, fill=False)); ax[1].set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal", title="Correlation circle", xlabel="PC1", ylabel="PC2"); ax[1].axhline(0, lw=.5); ax[1].axvline(0, lw=.5)
for i, c in enumerate(cols): ax[1].arrow(0, 0, load[i, 0], load[i, 1], head_width=.03, color="C3"); ax[1].text(load[i, 0] * 1.08, load[i, 1] * 1.08, c, fontsize=8)
plt.show()"""),
(M, "### 4b. Gradient descent\nMost models learn by walking downhill on the error. We fit a line this way and look at the effect of the step size."),
(C, """x, y = Z[:, 2], Z[:, 3]; exact = np.polyfit(x, y, 1); plt.figure(figsize=(8, 3.5))
for lr in (.01, .1, .9, 1.02):
    w = b = 0.; hist = []
    for _ in range(60): e = w * x + b - y; hist.append((e ** 2).mean()); w -= lr * 2 * (e * x).mean(); b -= lr * 2 * e.mean()
    plt.plot(hist, label=f"step {lr}: w={w:.3f}")
plt.ylim(0, 2); plt.legend(); plt.xlabel("iteration"); plt.ylabel("mean squared error"); plt.title(f"Exact answer: w={exact[0]:.3f}"); plt.show()"""),
(M, "Too small: slow. Too large: it jumps over the minimum and diverges.\n\n### 4c. Straightening a curve\nExponential growth becomes a straight line after a logarithm, so a simple regression can fit it. The log version gives the same weight to every *relative* error."),
(C, """from scipy.optimize import curve_fit
rng = np.random.default_rng(1); d = np.arange(1, 25); n = 40 * np.exp(.18 * d) * rng.lognormal(0, .12, len(d))
b1, a1 = np.polyfit(d, np.log(n), 1); (a2, b2), _ = curve_fit(lambda t, a, b: a * np.exp(b * t), d, n, p0=(50, .1))
print(f"true: 40 x exp(0.180 t) | line on the log: {np.exp(a1):.1f} x exp({b1:.3f} t) | direct curve fit: {a2:.1f} x exp({b2:.3f} t)"); print("doubling time:", round(np.log(2) / b1, 1), "periods")"""),
(M, "### 4d. Linear programming\nA workshop makes tables (profit 70) and chairs (profit 40). One table needs 4 h of work and 5 planks, one chair 3 h and 2 planks. There are 240 h and 200 planks. What should it make?"),
(C, """from scipy.optimize import linprog, milp, LinearConstraint, Bounds
A = [[4, 3], [5, 2]]; cap = [240, 200]; profit = [70, 40]
lp = linprog([-v for v in profit], A_ub=A, b_ub=cap); print("tables, chairs =", lp.x.round(2), "| profit =", round(-lp.fun, 1)); print("value of one more hour / plank:", (-lp.ineqlin.marginals).round(2))
t = np.linspace(0, 45, 200); plt.figure(figsize=(6, 4)); c1, c2 = (240 - 4 * t) / 3, (200 - 5 * t) / 2; plt.plot(t, c1, label="hours"); plt.plot(t, c2, label="planks"); plt.fill_between(t, 0, np.clip(np.minimum(c1, c2), 0, None), alpha=.2)
plt.plot(*lp.x, "ro", label="best plan"); plt.ylim(0, 105); plt.xlabel("tables"); plt.ylabel("chairs"); plt.legend(); plt.show()"""),
(M, "### 4e. Integer programming: a van to load (knapsack)\nEach parcel is taken or left. Rounding the linear answer is not enough, so we check the solver against brute force and a greedy rule."),
(C, """import itertools, time
rng = np.random.default_rng(7); weight, value = rng.integers(3, 25, 16), rng.integers(10, 90, 16); W = 90
t = time.time(); bf = max((c for c in itertools.product([0, 1], repeat=16) if np.dot(c, weight) <= W), key=lambda c: np.dot(c, value)); tb = time.time() - t
t = time.time(); ip = milp(-value, constraints=LinearConstraint(weight[None], ub=W), integrality=np.ones(16), bounds=Bounds(0, 1)); ti = time.time() - t
load_, greedy = 0, 0
for i in np.argsort(-value / weight):
    if load_ + weight[i] <= W: load_ += weight[i]; greedy += value[i]
print(f"brute force {np.dot(bf, value)} ({tb:.2f} s) | integer solver {-ip.fun:.0f} ({ti:.3f} s) | greedy {greedy}")"""),
(M, "## 5. Evaluation — how much information do two axes keep?"),
(C, """from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
err = [((Z - S[:, :k] @ vec[:, :k].T) ** 2).mean() for k in range(1, 5)]
acc = [cross_val_score(make_pipeline(StandardScaler(), PCA(k), LogisticRegression()), df[cols], df.species, cv=5).mean() for k in range(1, 5)]
print("always guessing the largest species:", round(df.species.value_counts(normalize=True).max(), 3)); pd.DataFrame({"reconstruction error": err, "species accuracy (5-fold)": acc}, index=pd.Index(range(1, 5), name="axes kept")).round(3)"""),
(M, """## 6. Adapt it to your data
- [ ] Scale before PCA, and fit both on the training set only when a model follows.
- [ ] Read the correlation circle: long arrows are well represented, close arrows are correlated.
- [ ] Keep the number of axes that preserves your final score, not a fixed 95 %.
- [ ] Optimisation: write the variables, the goal, then each constraint in one sentence before coding.
- [ ] Whole objects (people, vans, machines)? Use integer variables, do not round."""),
])

# ---------------------------------------------------------------- 16
build("16_sql_analysis.ipynb", "SQL for Data Analysis — from SELECT to window functions",
      "Schema design, filters, aggregation, joins, data cleaning, CTEs and window functions, all in SQLite and checked against pandas.", [
(M, "## 1. Problem\nMost company data lives in a database. Before any model, you need to ask it good questions. We turn a flat sales file into **related tables** and answer business questions in SQL."),
(M, "## 2. Data\nThe *Superstore* orders, split into three tables: customers, products and order lines. SQLite is included with Python, so there is nothing to install."),
(C, """import sqlite3, pandas as pd, matplotlib.pyplot as plt
raw = pd.read_csv(data_path("data/superstore.csv"), encoding="latin1", parse_dates=["Order Date", "Ship Date"])
raw.columns = [c.lower().replace(" ", "_").replace("-", "_") for c in raw.columns]; raw = raw.dropna(subset=["customer_id"]).drop_duplicates()
db = sqlite3.connect(":memory:")
db.executescript(\"\"\"
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, customer_name TEXT NOT NULL, segment TEXT);
CREATE TABLE products  (product_id TEXT PRIMARY KEY, product_name TEXT, category TEXT, sub_category TEXT);
CREATE TABLE lines     (order_id TEXT, order_date TEXT, ship_date TEXT, customer_id TEXT REFERENCES customers, product_id TEXT REFERENCES products,
                        region TEXT, sales REAL, quantity INTEGER, discount REAL, profit REAL);
CREATE INDEX ix_lines_customer ON lines(customer_id);\"\"\")
raw["order_date"], raw["ship_date"] = raw.order_date.dt.strftime("%Y-%m-%d"), raw.ship_date.dt.strftime("%Y-%m-%d")
for t, cols, key in (("customers", ["customer_id", "customer_name", "segment"], "customer_id"), ("products", ["product_id", "product_name", "category", "sub_category"], "product_id"),
                     ("lines", ["order_id", "order_date", "ship_date", "customer_id", "product_id", "region", "sales", "quantity", "discount", "profit"], None)):
    d = raw[cols].dropna(subset=[key]).drop_duplicates(key) if key else raw[cols]; d.to_sql(t, db, if_exists="append", index=False)
q = lambda sql, *p: pd.read_sql_query(sql, db, params=p)
q("SELECT (SELECT COUNT(*) FROM customers) customers, (SELECT COUNT(*) FROM products) products, (SELECT COUNT(*) FROM lines) lines")"""),
(M, "### First questions: SELECT, WHERE, ORDER BY, LIMIT\nValues go through `?` parameters, never through text concatenation: that is what prevents SQL injection."),
(C, """q(\"\"\"SELECT order_id, order_date, sales, profit FROM lines
WHERE region = ? AND sales BETWEEN 500 AND 5000 AND order_date LIKE '2017-%' AND profit < 0
ORDER BY profit LIMIT 5\"\"\", "West")"""),
(M, "## 3. Cleaning in SQL\nWe build a small messy table to practise the usual repairs: spaces, mixed case, numbers stored as text, empty strings and duplicates."),
(C, """db.executescript(\"\"\"
DROP TABLE IF EXISTS messy; CREATE TABLE messy (id INTEGER, city TEXT, price TEXT);
INSERT INTO messy VALUES (1,'  paris ','1 200 EUR'),(2,'PARIS','950EUR'),(3,'Lyon',''),(4,'lyon ','700 EUR'),(5,'lyon ','700 EUR'),(6,NULL,'80 EUR');\"\"\")
q(\"\"\"WITH cleaned AS (
  SELECT id, COALESCE(UPPER(SUBSTR(TRIM(city),1,1)) || LOWER(SUBSTR(TRIM(city),2)), 'Unknown') AS city,
         CAST(NULLIF(REPLACE(REPLACE(price,' ',''),'EUR',''),'') AS REAL) AS price FROM messy),
numbered AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY city, price ORDER BY id) AS copy FROM cleaned)
SELECT id, city, price, CASE WHEN price IS NULL THEN 'missing' WHEN price < 100 THEN 'to check' ELSE 'ok' END AS status FROM numbered WHERE copy = 1\"\"\")"""),
(M, "## 4. Analysis\n### Aggregate and filter groups (GROUP BY, HAVING)"),
(C, """q(\"\"\"SELECT p.category, p.sub_category, COUNT(*) AS lines, ROUND(SUM(l.sales)) AS sales, ROUND(SUM(l.profit)) AS profit, ROUND(100 * SUM(l.profit) / SUM(l.sales), 1) AS margin_pct
FROM lines l JOIN products p USING (product_id) GROUP BY p.category, p.sub_category HAVING SUM(l.profit) < 0 ORDER BY profit\"\"\")"""),
(M, "### INNER or LEFT JOIN?\nAn inner join silently drops rows without a match. A left join keeps them, which is how you find what is missing."),
(C, """db.execute("INSERT OR IGNORE INTO customers VALUES ('ZZ-00000', 'New customer', 'Consumer')")
q(\"\"\"SELECT c.customer_name, COUNT(l.order_id) AS lines FROM customers c LEFT JOIN lines l USING (customer_id) GROUP BY c.customer_id HAVING lines = 0\"\"\")"""),
(M, "### Window functions: rank, running total, previous period"),
(C, """top = q(\"\"\"WITH by_customer AS (SELECT l.region, c.customer_name, SUM(l.sales) AS sales FROM lines l JOIN customers c USING (customer_id) GROUP BY l.region, c.customer_id),
ranked AS (SELECT *, RANK() OVER (PARTITION BY region ORDER BY sales DESC) AS place FROM by_customer)
SELECT region, place, customer_name, ROUND(sales) AS sales FROM ranked WHERE place <= 2 ORDER BY region, place\"\"\"); print(top)
year = q(\"\"\"WITH y AS (SELECT SUBSTR(order_date,1,4) AS year, SUM(sales) AS sales FROM lines WHERE order_date IS NOT NULL GROUP BY 1)
SELECT year, ROUND(sales) AS sales, ROUND(100 * (sales / LAG(sales) OVER (ORDER BY year) - 1), 1) AS growth_pct, ROUND(SUM(sales) OVER (ORDER BY year)) AS running_total FROM y\"\"\"); year"""),
(M, "## 5. Evaluation — check a query with another tool\nA query that runs is not always a query that is right. We recompute one result in pandas."),
(C, """a = q("SELECT region, SUM(sales) AS s FROM lines GROUP BY region").set_index("region")["s"].sort_index(); b = raw.groupby("region")["sales"].sum().sort_index()
print("SQL and pandas agree:", ((a - b).abs() < 1e-6).all())
print(q("EXPLAIN QUERY PLAN SELECT * FROM lines WHERE customer_id = 'AA-10315'")["detail"].iloc[0], "<- the index is used")
m = q("SELECT SUBSTR(order_date,1,7) AS month, SUM(sales) AS sales FROM lines WHERE order_date IS NOT NULL GROUP BY 1"); m.plot(x="month", y="sales", figsize=(10, 3), title="Monthly sales"); plt.show()"""),
(M, """## 6. Adapt it to your data
- [ ] One table per kind of thing (customer, product, sale), linked by keys.
- [ ] Always count rows before and after a join: more rows than expected means duplicated keys.
- [ ] `WHERE` filters rows, `HAVING` filters groups.
- [ ] Use CTEs (`WITH`) to name each step instead of nesting queries.
- [ ] Pass user values as parameters, never inside the query text."""),
])


# ---------------------------------------------------------------- 23
build("23_home_prices_france.ipynb", "Home Prices in France — a model with five questions",
      "Real sales of 2024 and 2025: what one clean sale is, how to use a town without leaking the answer, and what a price model cannot see.", [
(M, "## 1. Problem\nA visitor gives a town, a kind of home, its area, its rooms and its land. What did such a home sell for in France in 2025? A number → **regression**."),
(M, "## 2. Data\nThe French tax office publishes every home sale (*Demandes de valeurs foncières*, DVF; version with town codes by Etalab, *Licence Ouverte 2.0*). `tools/get_data.py` keeps the 2024 and 2025 sales, then:\n\n- keeps a sale only if it holds **exactly one home and no shop**: otherwise the price is the price of several things;\n- removes odd rows (under €500 or above €20,000 per m², under 7 or above 100 m² per room, land above 2 hectares): about 4 %;\n- keeps the 4,547 towns with at least 50 such sales. They hold 78 % of the sales.\n\nAlsace, Moselle and Mayotte are not in DVF. The two files here: a random sample of 100,000 sales of 2025, and one row per town with the usual price per m² **in 2024**. No address and no name."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt
s = pd.read_csv(data_path("data/home_sales_france_2025.csv.gz"), dtype={"code_commune": str}); towns = pd.read_csv(data_path("data/home_towns_france.csv"), dtype={"code_commune": str, "department": str}).set_index("code_commune")
print(s.shape, len(towns), "towns"); print(s.groupby("kind").price.describe().round()); s.head()"""),
(M, "## 3. Preparation — a town is not a number\n4,547 towns would make 4,547 columns. Instead we replace the town by *what a square metre usually costs there*. If we computed that on the same sales we learn from, each sale would help to predict itself: a **leak**. So the level comes from **2024**, and the model learns from **2025**. Towns with few sales are pulled towards their department."),
(C, """s["town_price"] = np.where(s.kind == "flat", s.code_commune.map(towns.flat), s.code_commune.map(towns.house)); s["is_house"] = (s.kind == "house").astype(int)
F = ["town_price", "is_house", "living_area", "rooms", "land_area"]; train, test = s[s.month < "2025-10"], s[s.month >= "2025-10"]; print(len(train), "sales from January to September,", len(test), "from October to December (test)")
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); s.sample(4000, random_state=0).plot.scatter("living_area", "price", s=4, ax=ax[0]); s.sample(4000, random_state=0).plot.scatter("town_price", "price", s=4, ax=ax[1]); plt.show()"""),
(M, "## 4. Model\nThe simple answer to beat is what anyone would do: **area × usual price per m² of the town**. We also force common sense on the trees: with everything else equal, a larger area, more land or a dearer town never lowers the price (*monotonic constraints*)."),
(C, """from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
def off(p, real): return np.abs(np.asarray(p) - real.values) / real.values
def score(p, real): e = off(p, real); return {"half within": np.median(e), "8 of 10 within": np.quantile(e, .8), "MAE": float(np.abs(p - real.values).mean())}
def trees(leaves, sense=True):
    reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=.08, max_leaf_nodes=leaves, monotonic_cst=[1, 0, 1, 0, 1] if sense else None, random_state=0)
    return TransformedTargetRegressor(Pipeline([("pre", ColumnTransformer([("num", StandardScaler(), F)])), ("reg", reg)]), func=np.log1p, inverse_func=np.expm1)
def line(d): return np.c_[np.log(d.town_price), d.is_house, np.log(d.living_area), d.rooms, np.log1p(d.land_area)]
cv = KFold(5, shuffle=True, random_state=0); rows = {"area x town price": score(train.town_price * train.living_area, train.price), "linear on logs": score(np.exp(cross_val_predict(LinearRegression(), line(train), np.log(train.price), cv=cv)), train.price)}
for leaves in (15, 31): rows[f"boosting, {leaves} leaves"] = score(cross_val_predict(trees(leaves), train[F], train.price, cv=cv), train.price)
rows["boosting, 15 leaves, no common sense"] = score(cross_val_predict(trees(15, False), train[F], train.price, cv=cv), train.price); print(pd.DataFrame(rows).T.round(3).to_string())"""),
(M, "15 or 31 leaves give nearly the same error, so we keep the smaller model. Common sense costs almost nothing in precision, and it avoids absurd answers on the site."),
(C, """model = trees(15).fit(train[F], train.price); p = model.predict(test[F]); simple = test.town_price * test.living_area
from sklearn.metrics import r2_score
print(pd.DataFrame({"area x town price": score(simple, test.price), "model": score(p, test.price)}).round(3))
metrics = {"median_error_pct": 100 * float(np.median(off(p, test.price))), "MAE": float(np.abs(p - test.price).mean()), "R2_log": r2_score(np.log(test.price), np.log(p)), "baseline_median_error_pct": 100 * float(np.median(off(simple, test.price))), "baseline_MAE": float(np.abs(simple - test.price).mean())}; print(metrics)"""),
(M, "## 5. Evaluation — where is it wrong?"),
(C, """t = test.assign(error=off(p, test.price), too_high=p > test.price); t["price band"] = pd.qcut(t.price, 5).map(lambda i: f"{i.left/1000:.0f}-{i.right/1000:.0f} k")
print(t.groupby("kind").error.median().round(3)); print(t.groupby("price band", observed=True).agg(half_within=("error", "median"), too_high=("too_high", "mean")).round(2))
plt.scatter(test.price, p, s=3, alpha=.3); plt.plot([0, 1e6], [0, 1e6], "r--"); plt.xlim(0, 1e6); plt.ylim(0, 1e6); plt.xlabel("real"); plt.ylabel("predicted"); plt.show()"""),
(M, "**Reading the result.** Half of the answers are within about 18 % of the real price. The simple rule reaches about 19 %, so the model adds *little*. The reason is not the algorithm: the tax file does not say whether the home is new or in ruins, the floor, the view, the street or the energy grade. The cheapest homes are priced too high, because the model cannot see that they need work. More trees will not fix that. Better columns would."),
(C, """import joblib
joblib.dump(model, MODELS / "home_prices.joblib", compress=3); save_metrics("home_prices", metrics)"""),
(C, DEMO + """save_demo("home_prices", demo_values(test.price, p, "€", base=simple))"""),
(M, """## 6. Adapt it to your data
- [ ] Define what one clean row is before any model. Here: one sale = one home.
- [ ] A category with thousands of values? Replace it by a number computed on **earlier** rows, never on the same ones.
- [ ] Few rows in a category? Pull its value towards a larger group.
- [ ] Known directions (larger = dearer)? Use `monotonic_cst`.
- [ ] Compare with the rule a professional would use, not only with the average.
- [ ] Small gain? List what the data does not contain before you tune anything."""),
])
