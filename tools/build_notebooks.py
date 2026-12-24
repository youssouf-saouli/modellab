"""Generate notebooks 01-09. Run: python tools/build_notebooks.py [numbers], then execute them with nbconvert.

WARNING: this overwrites the saved outputs of the notebooks it builds.
"""
from nbkit import C, DEMO, M, build


build("01_linear_regression.ipynb", "Linear Regression — predict a startup's profit",
      "Simple and multiple linear regression with scikit-learn, from a single feature to a full pipeline.", [
(M, "## 1. Problem\nA venture fund wants to estimate the **profit** of a startup from its spending (R&D, administration, marketing) and its state. Target is continuous → **regression**."),
(M, "## 2. Data\n`50_startups.csv` — 50 companies, 4 features, 1 target (`Profit`)."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/50_startups.csv"))
print(df.shape); df.head()"""),
(C, """df.describe()"""),
(C, """sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="Blues"); plt.title("Correlations"); plt.show()"""),
(M, "## 3. Cleaning\nCheck missing values and duplicates. `State` is categorical → one-hot encoding inside the pipeline."),
(C, """print(df.isna().sum()); print("duplicates:", df.duplicated().sum())
TARGET = "Profit"
X, y = df.drop(columns=TARGET), df[TARGET]
num_cols = X.select_dtypes("number").columns.tolist(); cat_cols = ["State"]"""),
(M, "## 4. Model\n### 4a. Simple regression (one feature: R&D Spend)"),
(C, """from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
simple = LinearRegression().fit(X_tr[["R&D Spend"]], y_tr)
print(f"Profit = {simple.intercept_:,.0f} + {simple.coef_[0]:.3f} x R&D Spend")
plt.scatter(X_te["R&D Spend"], y_te, label="real"); plt.plot(X_te["R&D Spend"], simple.predict(X_te[["R&D Spend"]]), "r", label="model")
plt.xlabel("R&D Spend"); plt.ylabel("Profit"); plt.legend(); plt.show()"""),
(M, "### 4b. Multiple regression pipeline (all features)"),
(C, """from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
pre = ColumnTransformer([("num", StandardScaler(), num_cols),
                         ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)])
model = Pipeline([("pre", pre), ("reg", LinearRegression())]).fit(X_tr, y_tr)
coefs = pd.Series(model["reg"].coef_, index=model["pre"].get_feature_names_out()).sort_values()
coefs.plot.barh(title="Standardised coefficients"); plt.show()"""),
(M, "## 5. Evaluation\nMAE (average error in $), RMSE (penalises big errors), R² (share of variance explained)."),
(C, """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def reg_report(m, Xt, yt):
    p = m.predict(Xt)
    return {"MAE": mean_absolute_error(yt, p), "RMSE": mean_squared_error(yt, p) ** 0.5, "R2": r2_score(yt, p)}
print("simple  :", reg_report(simple, X_te[["R&D Spend"]], y_te))
metrics = reg_report(model, X_te, y_te); print("multiple:", metrics)
pred = model.predict(X_te)
plt.scatter(y_te, pred); plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--"); plt.xlabel("real"); plt.ylabel("predicted"); plt.show()
sns.histplot(y_te - pred, kde=True).set_title("Residuals"); plt.show()"""),
(C, """import joblib
joblib.dump(model, MODELS / "startups_linreg.joblib")
save_metrics("startups_linreg", metrics)"""),
(C, DEMO + """save_demo("startups_linreg", demo_values(y_te, pred, "$"))"""),
(M, """## 6. Adapt it to your data
- [ ] Replace the CSV path and set `TARGET` to your numeric column.
- [ ] Put numeric columns in `num_cols`, text/categorical ones in `cat_cols`.
- [ ] Check linear assumptions: residuals centred on 0, no funnel shape in the residual plot.
- [ ] Strongly skewed target (prices, salaries)? Try `np.log1p(y)` and invert with `np.expm1`.
- [ ] Many correlated features? Try `Ridge` or `Lasso` instead of `LinearRegression`.
- [ ] Always compare with a baseline (predicting the mean): R² must be clearly > 0."""),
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

build("04_model_evaluation.ipynb", "Model Evaluation & Tuning — Adult Income",
      "Train/test split, stratified K-fold, metrics for imbalanced data, GridSearchCV and threshold choice.", [
(M, "## 1. Problem\nPredict whether a person earns **more than $50K/year** from census data. Classes are imbalanced (≈ 24 % positive), so accuracy alone is misleading."),
(M, "## 2. Data\n`adult.csv.gz` — UCI *Adult* dataset, 32 561 rows, 14 features."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
df = pd.read_csv(data_path("data/adult.csv.gz")); print(df.shape); df.head()"""),
(C, """df["income"].value_counts(normalize=True).plot.bar(title="Target balance"); plt.show()"""),
(M, "## 3. Cleaning & feature engineering"),
(C, """print(df.isna().sum()[df.isna().sum() > 0]); print("duplicates:", df.duplicated().sum())
df = df.drop_duplicates().drop(columns=["fnlwgt", "education"])  # fnlwgt = sampling weight, education duplicated by education_num
df["y"] = (df["income"] == ">50K").astype(int); df = df.drop(columns="income")
df["capital_net"] = df["capital_gain"] - df["capital_loss"]
X, y = df.drop(columns="y"), df["y"]
num_cols = X.select_dtypes("number").columns.tolist(); cat_cols = X.select_dtypes(exclude="number").columns.tolist()
print(num_cols, cat_cols)"""),
(C, """from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)), cat_cols)])"""),
(M, "## 4. Model — baseline vs. candidates with stratified K-fold"),
(C, """from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
cands = {"Baseline": DummyClassifier(), "LogReg": LogisticRegression(max_iter=2000),
         "Tree": DecisionTreeClassifier(max_depth=8), "RandomForest": RandomForestClassifier(200, max_depth=14, n_jobs=-1, random_state=42),
         "GradBoost": HistGradientBoostingClassifier(random_state=42)}
cv = StratifiedKFold(5, shuffle=True, random_state=42); rows = {}
for n, c in cands.items():
    r = cross_validate(Pipeline([("pre", pre), ("clf", c)]), X_tr, y_tr, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
    rows[n] = {k[5:]: v.mean() for k, v in r.items() if k.startswith("test_")}
pd.DataFrame(rows).T.sort_values("f1", ascending=False)"""),
(M, "### Hyper-parameter tuning with GridSearchCV"),
(C, """from sklearn.model_selection import GridSearchCV
pipe = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(random_state=42))])
grid = GridSearchCV(pipe, {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [None, 6], "clf__max_iter": [200, 400]},
                    cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
print(grid.best_params_, round(grid.best_score_, 4)); model = grid.best_estimator_"""),
(M, "## 5. Evaluation — metrics, ROC/PR curves, learning curve, threshold"),
(C, """from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, precision_recall_curve, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
proba = model.predict_proba(X_te)[:, 1]; pred = (proba >= 0.5).astype(int)
print(classification_report(y_te, pred))
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[0]); RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1]); PrecisionRecallDisplay.from_predictions(y_te, proba, ax=ax[2]); plt.show()"""),
(C, """# Choose the threshold that maximises F1 with out-of-fold predictions on the TRAINING set, then apply it once to the test set
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
p, r, t = precision_recall_curve(y_tr, oof); f1s = 2 * p * r / (p + r + 1e-9)
best_t = float(t[f1s[:-1].argmax()]); pred_t = (proba >= best_t).astype(int)
metrics = {"accuracy": accuracy_score(y_te, pred_t), "F1": f1_score(y_te, pred_t), "ROC_AUC": roc_auc_score(y_te, proba), "threshold": best_t}
print(metrics)"""),
(C, """from sklearn.model_selection import learning_curve
sizes, tr, va = learning_curve(model, X_tr, y_tr, cv=3, scoring="roc_auc", train_sizes=[0.1, 0.3, 0.6, 1.0], n_jobs=-1)
plt.plot(sizes, tr.mean(1), "o-", label="train"); plt.plot(sizes, va.mean(1), "o-", label="validation"); plt.legend(); plt.title("Learning curve"); plt.show()"""),
(C, """import joblib
joblib.dump({"model": model, "threshold": best_t}, MODELS / "adult_income_gb.joblib", compress=3); save_metrics("adult_income_gb", metrics)"""),
(C, DEMO + """save_demo("adult_income_gb", demo_yes_no(proba, y_te, pred_t))"""),
(M, """## 6. Adapt it to your data
- [ ] Always start with a `DummyClassifier` baseline.
- [ ] Imbalanced target → report F1, recall, PR-AUC; use `StratifiedKFold`.
- [ ] Tune on the training set only (cross-validation); touch the test set once at the end.
- [ ] Never choose the threshold on the test set: use out-of-fold predictions, and the business cost of false positives vs false negatives.
- [ ] Learning curve: big train/validation gap = overfitting (simplify or add data); both low = underfitting."""),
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

build("07_time_series.ipynb", "Time Series Forecasting — Air passengers (SARIMA)",
      "Trend, seasonality, stationarity (ADF test), decomposition, ACF/PACF and a SARIMA forecast.", [
(M, "## 1. Problem\nForecast the monthly number of **airline passengers** for the next 2 years. The series has a trend and a yearly seasonality."),
(M, "## 2. Data\n`airpassengers.csv` — monthly totals 1949-1960 (thousands)."),
(C, """import pandas as pd, numpy as np, matplotlib.pyplot as plt
s = pd.read_csv(data_path("data/airpassengers.csv"), sep=";", parse_dates=["Month"], index_col="Month")["Passengers"].asfreq("MS")
ax = s.plot(label="passengers", figsize=(10, 3.5)); s.rolling(12).mean().plot(ax=ax, label="12-month moving average"); ax.legend(); plt.show()"""),
(M, "## 3. Cleaning — stationarity\nVariance grows with the level → log transform. The **ADF test** checks stationarity (p < 0.05 = stationary)."),
(C, """from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
print("missing:", s.isna().sum())
log_s = np.log(s)
for name, x in {"raw": s, "log": log_s, "log diff": log_s.diff().dropna(), "log diff + seasonal diff": log_s.diff().diff(12).dropna()}.items():
    print(f"{name:28s} ADF p-value = {adfuller(x)[1]:.4f}")
seasonal_decompose(log_s, model="additive", period=12).plot(); plt.show()"""),
(C, """from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
d = log_s.diff().diff(12).dropna(); fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
plot_acf(d, lags=36, ax=ax[0]); plot_pacf(d, lags=36, ax=ax[1]); plt.show()"""),
(M, "## 4. Model — SARIMA(1,1,1)(0,1,1)₁₂ on the log series\nTrain on 1949-1958, test on 1959-1960."),
(C, """from statsmodels.tsa.statespace.sarimax import SARIMAX
train, test = log_s[:"1958"], log_s["1959":]
ORDER, SEASONAL = (1, 1, 1), (0, 1, 1, 12)
res = SARIMAX(train, order=ORDER, seasonal_order=SEASONAL).fit(disp=False); print(res.summary().tables[1])"""),
(M, "## 5. Evaluation"),
(C, """fc = np.exp(res.get_forecast(len(test)).predicted_mean); real = np.exp(test)
mae = (fc - real).abs().mean(); mape = ((fc - real).abs() / real).mean() * 100
naive = np.exp(train.iloc[-12:]).values; naive_mape = (np.abs(np.tile(naive, 2) - real.values) / real.values).mean() * 100
print(f"SARIMA MAE={mae:.1f}  MAPE={mape:.2f}%  | seasonal-naive MAPE={naive_mape:.2f}%")
ax = s.plot(label="real", figsize=(10, 3.5)); fc.plot(ax=ax, label="forecast"); ax.legend(); plt.show()
res.plot_diagnostics(figsize=(11, 6)); plt.show()
metrics = {"MAE": mae, "MAPE_pct": mape, "naive_MAPE_pct": naive_mape}"""),
(C, """# Refit on the full history for the app (forecast the future)
import joblib
full = SARIMAX(log_s, order=ORDER, seasonal_order=SEASONAL).fit(disp=False)
joblib.dump({"order": ORDER, "seasonal_order": SEASONAL, "params": full.params.values, "history": s}, MODELS / "airpassengers_sarima.joblib")
save_metrics("airpassengers_sarima", metrics)"""),
(C, DEMO + """g = res.get_forecast(len(test)); ci = np.exp(g.conf_int())   # model trained before 1959, compared with 1959-1960
save_demo("airpassengers_sarima", {"kind": "series", "n": len(test), "dates": [d_.strftime("%Y-%m") for d_ in s.index], "real": s.tolist(), "start": len(train), "pred": fc.round(1).tolist(), "low": ci.iloc[:, 0].round(1).tolist(), "high": ci.iloc[:, 1].round(1).tolist()})"""),
(M, """## 6. Adapt it to your data
- [ ] Parse dates (`parse_dates`, `index_col`) and set a regular frequency with `.asfreq()` ("D", "W", "MS").
- [ ] Multiplicative pattern (bigger swings when higher)? Model `np.log(y)`.
- [ ] Set the seasonal period: 12 (monthly/yearly), 7 (daily/weekly), 52 (weekly/yearly).
- [ ] Make it stationary (ADF p < 0.05) with differencing; read p/q from PACF/ACF, or use a small grid search on AIC.
- [ ] Always split by time (never shuffle) and beat a seasonal-naive baseline."""),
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
