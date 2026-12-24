"""Description of every model: inputs, outputs, texts (EN/FR) used by the API and the web app."""


def num(name, default, step=None, min=None, max=None):
    return {"name": name, "type": "number", "default": default, "step": step, "min": min, "max": max}


def cat(name, options, default=None):
    return {"name": name, "type": "select", "options": options, "default": default or options[0]}


_BEAN = {"Area": 44652.0, "Perimeter": 794.941, "MajorAxisLength": 296.8834, "MinorAxisLength": 192.4317,
         "AspectRation": 1.5511, "Eccentricity": 0.7644, "ConvexArea": 45178.0, "EquivDiameter": 238.438,
         "Extent": 0.7599, "Solidity": 0.9883, "roundness": 0.8832, "Compactness": 0.8013,
         "ShapeFactor1": 0.0066, "ShapeFactor2": 0.0017, "ShapeFactor3": 0.642, "ShapeFactor4": 0.9964}

CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

MODELS = {
    "startups_linreg": {
        "file": "startups_linreg.joblib", "notebook": "01_linear_regression.ipynb", "task": "regression",
        "icon": "📈", "algo": "Linear Regression", "target": "Profit", "unit": "$",
        "title": {"en": "Startup profit", "fr": "Profit d'une startup"},
        "desc": {"en": "Predict a startup's yearly profit from its spending and state (multiple linear regression).",
                 "fr": "Prédire le profit annuel d'une startup à partir de ses dépenses et de son état (régression linéaire multiple)."},
        "sample": "data/samples/startups_sample.csv",
        "features": [num("R&D Spend", 73721.6, 1000, 0), num("Administration", 121344.6, 1000, 0),
                     num("Marketing Spend", 211025.1, 1000, 0), cat("State", ["California", "Florida", "New York"])],
    },
    "titanic_logreg": {
        "file": "titanic_logreg.joblib", "notebook": "02_logistic_regression.ipynb", "task": "classification",
        "icon": "🚢", "algo": "Logistic Regression", "target": "Survived",
        "labels": {"0": "Did not survive", "1": "Survived"},
        "title": {"en": "Titanic survival", "fr": "Survie sur le Titanic"},
        "desc": {"en": "Would this passenger have survived? Binary classification with logistic regression.",
                 "fr": "Ce passager aurait-il survécu ? Classification binaire par régression logistique."},
        "sample": "data/samples/titanic_sample.csv",
        "features": [cat("Pclass", [1, 2, 3], 3), cat("Sex", ["male", "female"]), num("Age", 29, 1, 0, 100),
                     num("SibSp", 0, 1, 0, 10), num("Parch", 0, 1, 0, 10), num("Fare", 14.45, 0.5, 0),
                     cat("Embarked", ["S", "C", "Q"])],
    },
    "drybean_classifier": {
        "file": "drybean_classifier.joblib", "notebook": "03_classification_models.ipynb", "task": "classification",
        "icon": "🫘", "algo": "Best of 5 classifiers (cross-validated)", "target": "Class",
        "title": {"en": "Dry bean variety", "fr": "Variété de haricot sec"},
        "desc": {"en": "Identify 1 of 7 bean varieties from 16 shape measurements (multiclass).",
                 "fr": "Identifier 1 des 7 variétés de haricot à partir de 16 mesures de forme (multiclasse)."},
        "sample": "data/samples/dry_bean_sample.csv",
        "features": [num(k, v, None, 0) for k, v in _BEAN.items()],
    },
    "adult_income_gb": {
        "file": "adult_income_gb.joblib", "notebook": "04_model_evaluation.ipynb", "task": "classification",
        "icon": "💼", "algo": "Gradient Boosting + GridSearchCV + tuned threshold", "target": "income",
        "labels": {"0": "<=50K", "1": ">50K"}, "derived": ["capital_net"],
        "title": {"en": "Income > $50K", "fr": "Revenu > 50 K$"},
        "desc": {"en": "Census data: does this person earn more than $50K a year? Tuned and evaluated with K-fold CV.",
                 "fr": "Données de recensement : cette personne gagne-t-elle plus de 50 K$ par an ? Modèle optimisé et validé par K-fold."},
        "sample": "data/samples/adult_sample.csv",
        "features": [num("age", 38, 1, 17, 90),
                     cat("workclass", ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay", "Never-worked"]),
                     num("education_num", 10, 1, 1, 16),
                     cat("marital_status", ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"]),
                     cat("occupation", ["Prof-specialty", "Exec-managerial", "Craft-repair", "Adm-clerical", "Sales", "Other-service", "Machine-op-inspct", "Transport-moving", "Handlers-cleaners", "Farming-fishing", "Tech-support", "Protective-serv", "Priv-house-serv", "Armed-Forces"]),
                     cat("relationship", ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife", "Other-relative"]),
                     cat("race", ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]),
                     cat("sex", ["Male", "Female"]), num("capital_gain", 0, 100, 0), num("capital_loss", 0, 100, 0),
                     num("hours_per_week", 40, 1, 1, 99),
                     cat("native_country", ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India", "England", "Cuba", "Jamaica", "Puerto-Rico", "El-Salvador", "South"])],
    },
    "mnist_mlp": {
        "file": "mnist_mlp.keras", "notebook": "05_neural_networks_mlp.ipynb", "task": "image",
        "icon": "✍️", "algo": "Multilayer Perceptron (Keras)", "input_size": 28, "channels": 1,
        "classes": [str(i) for i in range(10)], "draw": True,
        "title": {"en": "Handwritten digit", "fr": "Chiffre manuscrit"},
        "desc": {"en": "Draw a digit (0-9) or upload a photo: a neural network (MLP) trained on MNIST recognises it.",
                 "fr": "Dessinez un chiffre (0-9) ou importez une photo : un réseau de neurones (MLP) entraîné sur MNIST le reconnaît."},
        "features": [],
    },
    "cifar10_cnn": {
        "file": "cifar10_cnn.keras", "notebook": "06_computer_vision_cnn.ipynb", "task": "image",
        "icon": "🖼️", "algo": "Convolutional Neural Network (Keras)", "input_size": 32, "channels": 3,
        "classes": CIFAR,
        "title": {"en": "Object recognition (CNN)", "fr": "Reconnaissance d'objets (CNN)"},
        "desc": {"en": "Upload a photo of an airplane, car, bird, cat, deer, dog, frog, horse, ship or truck.",
                 "fr": "Importez une photo d'avion, voiture, oiseau, chat, cerf, chien, grenouille, cheval, bateau ou camion."},
        "features": [],
    },
    "airpassengers_sarima": {
        "file": "airpassengers_sarima.joblib", "notebook": "07_time_series.ipynb", "task": "forecast",
        "icon": "✈️", "algo": "SARIMA(1,1,1)(0,1,1)12",
        "title": {"en": "Air traffic forecast", "fr": "Prévision du trafic aérien"},
        "desc": {"en": "Forecast monthly airline passengers with a seasonal ARIMA model and a 95% confidence interval.",
                 "fr": "Prévoir le nombre mensuel de passagers aériens avec un modèle ARIMA saisonnier et un intervalle de confiance à 95 %."},
        "features": [],
    },
    "ames_prices": {
        "file": "ames_prices.joblib", "notebook": "10_house_prices_regularisation.ipynb", "task": "regression",
        "icon": "", "algo": "Gradient boosting on log(price)", "target": "SalePrice", "unit": "$",
        "title": {"en": "House price", "fr": "Prix d'une maison"},
        "desc": {"en": "Estimate the sale price of a house in Ames, Iowa (2006-2010) from ten characteristics.",
                 "fr": "Estimer le prix de vente d'une maison à Ames, Iowa (2006-2010) à partir de dix caractéristiques."},
        "sample": "data/samples/ames_sample.csv",
        "features": [num("Overall Qual", 6, 1, 1, 10), num("Gr Liv Area", 1440, 10, 300, 4000), num("Total Bsmt SF", 990, 10, 0, 3500),
                     num("Garage Cars", 2, 1, 0, 5), num("Full Bath", 2, 1, 0, 4), num("Year Built", 1973, 1, 1870, 2010),
                     num("Year Remod/Add", 1993, 1, 1950, 2010), num("Lot Area", 9400, 100, 1300, 220000), num("Fireplaces", 1, 1, 0, 4),
                     cat("Neighborhood", ["NAmes", "Blmngtn", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards", "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NPkVill", "NWAmes", "NoRidge", "NridgHt", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker"])],
    },
    "sms_spam": {
        "file": "sms_spam.joblib", "notebook": "17_nlp_text_classification.ipynb", "task": "text",
        "icon": "", "algo": "TF-IDF + logistic regression", "labels": {"0": "Not spam", "1": "Spam"},
        "title": {"en": "Spam message", "fr": "Message indésirable"},
        "desc": {"en": "Paste an English text message: is it spam? The threshold is set to rarely block a real message.",
                 "fr": "Collez un SMS en anglais : est-ce du spam ? Le seuil est réglé pour bloquer rarement un vrai message."},
        "examples": ["Are we still on for dinner at 8? I can bring dessert.", "WINNER! Claim your free £500 voucher now, call 09061234567 before midnight."],
        "features": [],
    },
}

# Notebooks whose model is too heavy for the free host, or not useful as a live demo
LIBRARY = [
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
