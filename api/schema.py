"""Description of every model: inputs, outputs, texts (EN/FR) used by the API and the web app."""
from pathlib import Path



def num(name, default, step=None, min=None, max=None):
    return {"name": name, "type": "number", "default": default, "step": step, "min": min, "max": max}


def cat(name, options, default=None):
    return {"name": name, "type": "select", "options": options, "default": default or options[0]}


def town(name, default):
    """A French town: its INSEE code, or its name as written in data/home_towns_france.csv."""
    return {"name": name, "type": "town", "default": default}


DATA = Path(__file__).resolve().parents[1] / "data"
_ALL = [r.split(",") for r in (DATA / "electricity_france_daily.csv").read_text().splitlines()[1:]]
# Coldest and hottest day of each month since 2016, with 2 degrees of margin
TEMPERATURES = {m: [round(min(v) - 2), round(max(v) + 2)] for m in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split() for v in [[float(r[3]) for r in _ALL if r[1] == m]]}
_ROWS = [r.split(",") for r in (DATA / "jobs_france_pairs.csv").read_text().splitlines()[1:]]
def _seen(by, x):
    """For each job family (or sector), what was seen at least 30 times in a million records, most common first."""
    rows = sorted((r for r in _ROWS if r[0] == by and r[2] == x), key=lambda r: (r[1], -int(r[4])))
    return {"code": "pairs", "by": by, "x": x, "allowed": {k: [r[3] for r in rows if r[1] == k] for k in dict.fromkeys(r[1] for r in rows)}}


PAIRS = [_seen("job", "sector"), _seen("job", "contract"), _seen("sector", "contract")]
SECTORS = sorted({x for v in PAIRS[0]["allowed"].values() for x in v})
REGIONS = ["11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93", "94", "01", "02", "03", "04"]

_BEAN = {"Area": 44652.0, "Perimeter": 794.941, "MajorAxisLength": 296.8834, "MinorAxisLength": 192.4317,
         "AspectRation": 1.5511, "Eccentricity": 0.7644, "ConvexArea": 45178.0, "EquivDiameter": 238.438,
         "Extent": 0.7599, "Solidity": 0.9883, "roundness": 0.8832, "Compactness": 0.8013,
         "ShapeFactor1": 0.0066, "ShapeFactor2": 0.0017, "ShapeFactor3": 0.642, "ShapeFactor4": 0.9964}

CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

MODELS = {
    "home_prices": {
        "file": "home_prices.joblib", "notebook": "23_home_prices_france.ipynb", "task": "regression",
        "algo": "Gradient boosting with common-sense constraints", "target": "price", "unit": "€",
        "title": {"en": "Home prices in France", "fr": "Prix des logements en France"},
        "desc": {"en": "What did such a home sell for in France in 2025? Real sales from the tax office.",
                 "fr": "À combien un tel logement s'est-il vendu en France en 2025 ? Vraies ventes de la DGFiP."},
        "sample": "samples/home_prices.csv",
        "features": [town("town", "44109"), cat("kind", ["flat", "house"]), num("living_area", 65, 1, 9, 400), num("rooms", 3, 1, 1, 12),
                     {**num("land_area", 0, 10, 0, 20000), "only_if": {"kind": "house"}}],
        "derive": [{"name": "town_price", "town": "town", "by": "kind"}, {"name": "is_house", "from": "kind", "equals": "house"}],
        "rules": [{"code": "per", "a": "living_area", "b": "rooms", "min": 7, "max": 100}],
    },
    "electricity": {
        "file": "electricity.joblib", "notebook": "01_linear_regression.ipynb", "task": "regression",
        "algo": "Linear regression", "target": "gwh", "unit": "GWh",
        "title": {"en": "Electricity used in France in one day", "fr": "Électricité consommée en France en un jour"},
        "desc": {"en": "Consumption of one day from the temperature, the month and the kind of day.",
                 "fr": "Consommation d'une journée selon la température, le mois et le type de jour."},
        "sample": "samples/electricity.csv",
        "features": [num("temperature", 5, 0.5, -15, 40), cat("month", list(TEMPERATURES)), cat("day", ["working day", "saturday", "sunday or holiday"])],
        "derive": [{"name": "cold", "from": "temperature", "below": 15}, {"name": "hot", "from": "temperature", "above": 20}],
        "rules": [{"code": "range_by", "by": "month", "x": "temperature", "ranges": TEMPERATURES}],
    },
    "titanic_logreg": {
        "file": "titanic_logreg.joblib", "notebook": "02_logistic_regression.ipynb", "task": "classification",
        "algo": "Logistic Regression", "target": "Survived",
        "labels": {"0": "Did not survive", "1": "Survived"},
        "title": {"en": "Titanic survival", "fr": "Survie sur le Titanic"},
        "desc": {"en": "Would this passenger have survived? Binary classification with logistic regression.",
                 "fr": "Ce passager aurait-il survécu ? Classification binaire par régression logistique."},
        "sample": "samples/titanic_logreg.csv", "optional": ["Age", "Embarked"],
        "rules": [{"code": "range_by", "by": "Pclass", "x": "Fare", "ranges": {"1": [0, 513], "2": [0, 74], "3": [0, 70]}}],
        "features": [cat("Pclass", [1, 2, 3], 3), cat("Sex", ["male", "female"]), num("Age", 29, 1, 0, 100),
                     num("SibSp", 0, 1, 0, 10), num("Parch", 0, 1, 0, 10), num("Fare", 14.45, 0.5, 0),
                     cat("Embarked", ["S", "C", "Q"])],
    },
    "drybean_classifier": {
        "file": "drybean_classifier.joblib", "notebook": "03_classification_models.ipynb", "task": "classification",
        "algo": "Best of 5 classifiers (cross-validated)", "target": "Class",
        "title": {"en": "Dry bean variety", "fr": "Variété de haricot sec"},
        "desc": {"en": "Identify 1 of 7 bean varieties from 16 shape measurements (multiclass).",
                 "fr": "Identifier 1 des 7 variétés de haricot à partir de 16 mesures de forme (multiclasse)."},
        "sample": "samples/drybean_classifier.csv", "rules": [{"code": "not_less", "a": "MajorAxisLength", "b": "MinorAxisLength"}],
        "features": [num(k, v, None, 0) for k, v in _BEAN.items()],
    },
    "job_pay": {
        "file": "job_pay.joblib", "notebook": "04_model_evaluation.ipynb", "task": "classification",
        "algo": "Gradient boosting + GridSearchCV", "target": "above_2500",
        "labels": {"0": "€2,500 or less", "1": "more than €2,500"},
        "title": {"en": "Jobs above €2,500 net a month", "fr": "Emplois à plus de 2 500 € net par mois"},
        "desc": {"en": "Does this kind of job pay more than €2,500 net a month? French pay data of 2023.",
                 "fr": "Ce type d'emploi paie-t-il plus de 2 500 € net par mois ? Données de paie françaises de 2023."},
        "sample": "samples/job_pay.csv",
        "features": [cat("job", list(PAIRS[0]["allowed"]), "38"), cat("sector", SECTORS, "MN"), cat("region", REGIONS, "11"),
                     cat("size", ["1-9", "10-19", "20-49", "50-99", "100-249", "250+"], "50-99"), cat("contract", ["permanent", "fixed-term", "civil servant"])],
        "rules": PAIRS,
    },
    "mnist_mlp": {
        "file": "mnist_mlp.keras", "notebook": "05_neural_networks_mlp.ipynb", "task": "image",
        "algo": "Multilayer Perceptron (Keras)", "input_size": 28, "channels": 1,
        "classes": [str(i) for i in range(10)], "draw": True,
        "title": {"en": "Handwritten digit", "fr": "Chiffre manuscrit"},
        "desc": {"en": "Draw a digit (0-9) or upload a photo: a neural network (MLP) trained on MNIST recognises it.",
                 "fr": "Dessinez un chiffre (0-9) ou importez une photo : un réseau de neurones (MLP) entraîné sur MNIST le reconnaît."},
        "features": [],
    },
    "cifar10_cnn": {
        "file": "cifar10_cnn.keras", "notebook": "06_computer_vision_cnn.ipynb", "task": "image",
        "algo": "Convolutional Neural Network (Keras)", "input_size": 32, "channels": 3,
        "classes": CIFAR,
        "title": {"en": "Object recognition (CNN)", "fr": "Reconnaissance d'objets (CNN)"},
        "desc": {"en": "Upload a photo of an airplane, car, bird, cat, deer, dog, frog, horse, ship or truck.",
                 "fr": "Importez une photo d'avion, voiture, oiseau, chat, cerf, chien, grenouille, cheval, bateau ou camion."},
        "features": [],
    },
    "flights_sarima": {
        "file": "flights_sarima.joblib", "notebook": "07_time_series.ipynb", "task": "forecast",
        "algo": "SARIMA(1,0,0)(0,1,1)12, March 2020 to December 2022 marked as missing",
        "title": {"en": "Air passengers in France", "fr": "Passagers aériens en France"},
        "desc": {"en": "Monthly passengers, forecast up to 24 months ahead with a 95% range.",
                 "fr": "Passagers par mois, prévus jusqu'à 24 mois à l'avance avec un intervalle à 95 %."},
        "features": [],
    },
    "sms_spam": {
        "file": "sms_spam.joblib", "notebook": "17_nlp_text_classification.ipynb", "task": "text",
        "algo": "TF-IDF + logistic regression", "labels": {"0": "Not spam", "1": "Spam"},
        "title": {"en": "Spam message", "fr": "Message indésirable"},
        "desc": {"en": "Paste an English text message: is it spam? The threshold is set to rarely block a real message.",
                 "fr": "Collez un SMS en anglais : est-ce du spam ? Le seuil est réglé pour bloquer rarement un vrai message."},
        "examples": ["Are we still on for dinner at 8? I can bring dessert.", "WINNER! Claim your free £500 voucher now, call 09061234567 before midnight."],
        "features": [],
    },
}

# Notebooks whose model is too heavy for the free host, or not useful as a live demo
LIBRARY = [
    {"id": "ames_prices", "notebook": "10_house_prices_regularisation.ipynb", "score": "R2", "base": "baseline_R2",
     "title": {"en": "House prices: Ridge, Lasso, ElasticNet", "fr": "Prix de maisons : Ridge, Lasso, ElasticNet"}},
    {"id": "har_multiclass", "notebook": "11_multiclass_activity_sensors.ipynb", "score": "accuracy", "base": "baseline_accuracy",
     "title": {"en": "Movement from phone sensors", "fr": "Mouvement par capteurs de téléphone"}},
    {"id": "bike_xgboost", "notebook": "12_trees_to_boosting.ipynb", "score": "R2", "base": "baseline_R2",
     "title": {"en": "From decision tree to XGBoost", "fr": "De l'arbre de décision à XGBoost"}},
    {"id": "unemployment_fr_arima", "notebook": "13_unemployment_forecasting.ipynb", "score": "MAE", "base": "naive_MAE",
     "title": {"en": "Forecasting unemployment", "fr": "Prévoir le chômage"}},
    {"id": None, "notebook": "14_statistics_hypothesis_tests.ipynb", "title": {"en": "Statistics and hypothesis tests", "fr": "Statistiques et tests d'hypothèse"}},
    {"id": None, "notebook": "15_pca_optimisation.ipynb", "title": {"en": "PCA and optimisation", "fr": "ACP et optimisation"}},
    {"id": None, "notebook": "16_sql_analysis.ipynb", "title": {"en": "SQL for data analysis", "fr": "SQL pour l'analyse de données"}},
    {"id": "sentiment_sequence", "notebook": "18_nlp_sequence_models.ipynb", "score": "accuracy", "base": "tfidf_baseline_accuracy",
     "title": {"en": "RNN, LSTM, GRU and CNN on text", "fr": "RNN, LSTM, GRU et CNN sur du texte"}},
    {"id": "transformers_sentiment", "notebook": "19_transformers_ner.ipynb", "score": "accuracy", "base": "tfidf_baseline_accuracy",
     "title": {"en": "Transformers and named entities", "fr": "Transformers et entités nommées"}},
    {"id": "rag_qwen05", "notebook": "20_rag_and_prompting.ipynb", "score": "answer_F1_rag", "base": "answer_F1_no_context",
     "title": {"en": "RAG and prompting", "fr": "RAG et prompting"}},
    {"id": "pedestrian_detection", "notebook": "21_detection_segmentation.ipynb", "score": "AP50", "base": "baseline_AP50",
     "title": {"en": "Detection and segmentation", "fr": "Détection et segmentation"}},
    {"id": "training_tricks", "notebook": "22_training_neural_networks.ipynb", "score": "accuracy", "base": "logistic_baseline_accuracy",
     "title": {"en": "Training neural networks", "fr": "Entraîner des réseaux de neurones"}},
    {"id": None, "notebook": "08_eda_superstore.ipynb", "title": {"en": "Exploratory data analysis", "fr": "Analyse exploratoire"}},
    {"id": None, "notebook": "09_linear_algebra_numpy.ipynb", "title": {"en": "Linear algebra with NumPy", "fr": "Algèbre linéaire avec NumPy"}},
]
