"""Shared template of the ModelLab notebooks."""
import sys
from pathlib import Path
import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"
AUTHOR = "Youssouf SAOULI"
REPO = "youssouf-saouli/modellab"

FR = {
    "01": "Régression linéaire simple et multiple : la consommation d'électricité de la France selon la température et le type de jour (2016-2026).",
    "02": "Régression logistique : prédire la survie d'un passager du Titanic (classification binaire).",
    "03": "Comparaison de 5 modèles de classification (KNN, arbre, forêt aléatoire, SVM, régression logistique) sur le Dry Bean Dataset.",
    "04": "Évaluation et optimisation de modèles : validation croisée K-fold, GridSearchCV, choix du seuil et contrôle d'équité, sur les salaires en France (Insee, 2023).",
    "05": "Réseau de neurones multicouche (MLP) avec Keras pour reconnaître les chiffres manuscrits (MNIST).",
    "06": "Vision par ordinateur : réseau de neurones convolutif (CNN) avec Keras sur CIFAR-10.",
    "07": "Séries temporelles : stationnarité (test ADF), décomposition, ACF/PACF et prévision SARIMA du trafic aérien français (2002-2026), avec trois façons de traiter le COVID.",
    "08": "Analyse exploratoire (EDA) avec pandas : nettoyage, feature engineering, agrégations et graphiques sur Superstore.",
    "09": "Algèbre linéaire avec NumPy : matrices, systèmes linéaires et équation normale de la régression linéaire.",
    "10": "Prix immobiliers (Ames) : diagnostic OLS, valeurs extrêmes, VIF, feature engineering et régression régularisée (Ridge, Lasso, ElasticNet).",
    "11": "Classification multiclasse d'activités à partir de capteurs de smartphone : sélection de variables, ACP, déséquilibre des classes, validation par personne.",
    "12": "De l'arbre de décision au boosting : bagging, forêt aléatoire, gradient boosting, XGBoost, et recherche d'hyperparamètres (grille, aléatoire, Optuna).",
    "13": "Prévision du chômage en France : indicateurs avancés avec leurs vrais délais de publication, plusieurs familles de modèles, et un test honnête sur des années mises de côté.",
    "14": "Statistiques et tests d'hypothèse : lois, normalité, t-test, Mann-Whitney, ANOVA, khi-deux, corrélation partielle, bootstrap, tests multiples.",
    "15": "ACP recalculée à la main, cercle des corrélations, descente de gradient et programmation linéaire (production, sac à dos).",
    "16": "SQL pour l'analyse de données : filtres, agrégations, jointures, nettoyage, CTE et fonctions de fenêtre avec SQLite.",
    "17": "Classification de texte (spam) : expressions régulières, nettoyage, one-hot, sac de mots, TF-IDF, Naive Bayes, SVM et régression logistique.",
    "18": "Modèles séquentiels pour le texte : embeddings, CNN 1D, RNN simple, LSTM et GRU comparés à TF-IDF.",
    "19": "Transformers : mécanisme d'attention, modèles pré-entraînés, fine-tuning d'un petit BERT et reconnaissance d'entités nommées.",
    "20": "RAG et prompting : découpage, recherche lexicale et sémantique, métriques de recherche, réponses générées et sorties JSON validées.",
    "21": "Détection et segmentation d'objets : IoU, NMS codés à la main, seuil de confiance et modèles pré-entraînés évalués sur des piétons.",
    "23": "Prix des logements en France : ventes réelles de 2024 et 2025 (DVF), encodage d'une ville sans fuite, contraintes de bon sens et limites du modèle.",
    "22": "Entraîner un réseau de neurones : perceptron, convolution à la main, L2, dropout, batch norm, taux d'apprentissage et transfert d'apprentissage.",
}

SETUP = r'''# --- Setup: works locally (repo cloned) AND in Google Colab ---
from pathlib import Path
import json, warnings
warnings.filterwarnings("ignore")
RAW = "https://raw.githubusercontent.com/REPO/main/"

def data_path(rel):
    """Local file if the repo is cloned, otherwise download from GitHub."""
    p = Path("..") / rel
    return str(p) if p.exists() else RAW + rel

MODELS = Path("../api/models")
MODELS.mkdir(parents=True, exist_ok=True)

def save_metrics(name, metrics):
    """Store the test metrics next to the model so the web app can show them."""
    f = MODELS / "metrics.json"
    allm = json.loads(f.read_text()) if f.exists() else {}
    allm[name] = {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in metrics.items()}
    f.write_text(json.dumps(allm, indent=2))
    print("saved metrics for", name, "->", allm[name])'''.replace("REPO", REPO)


def header(title, nb_name, summary):
    badge = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
             f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{nb_name})")
    return (f"# {title}\n\n{badge}\n\n**Author:** {AUTHOR} · part of "
            f"[ModelLab](https://github.com/{REPO})\n\n{summary}\n\n"
            f"> 🇫🇷 **Résumé :** {FR[nb_name[:2]]} Le notebook est en anglais et suit le même plan que tous les autres.\n\n"
            "**Template:** 1. Problem → 2. Data → 3. Cleaning → 4. Model → 5. Evaluation → 6. Adapt it to your data")


def build(name, title, summary, cells):
    if len(sys.argv) > 1 and name[:2] not in sys.argv[1:]:  # e.g. python tools/build_advanced.py 10 12
        return
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells.append(nbf.v4.new_markdown_cell(header(title, name, summary)))
    nb.cells.append(nbf.v4.new_code_cell(SETUP))
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(nb, OUT / name)
    print("wrote", name)


M, C = "md", "code"

# Added at the end of the notebooks whose model is on the web site
DEMO = r'''# Held-out results for the charts of the web app: only data the model never saw
def save_demo(name, d):
    p = Path("../web/demo"); p.mkdir(parents=True, exist_ok=True); f = p / f"{name}.json"
    f.write_text(json.dumps(d, separators=(",", ":"), default=float)); print("saved", f.name, f.stat().st_size, "bytes")
def demo_yes_no(score, real, pred):
    """Real share of 'yes' for each range of scores, and the table real x predicted."""
    import numpy as np
    score, real, pred = np.asarray(score), np.asarray(real).astype(int), np.asarray(pred).astype(int); b = np.minimum((score * 10).astype(int), 9)
    return {"kind": "yes_no", "n": len(real), "bins": [[int((b == i).sum()), int(real[b == i].sum())] for i in range(10)], "table": [[int(((real == r) & (pred == q)).sum()) for q in (0, 1)] for r in (0, 1)]}
def demo_classes(real, pred, labels):
    from sklearn.metrics import confusion_matrix
    return {"kind": "classes", "n": len(real), "labels": [str(l) for l in labels], "table": confusion_matrix(real, pred, labels=labels).tolist()}
def demo_values(real, pred, unit="", base=None):
    """At most 800 points to draw; the error figures use every test row. base = the simple answer."""
    import numpy as np
    real, pred = np.asarray(real, float), np.asarray(pred, float); keep = np.sort(np.random.default_rng(0).permutation(len(real))[:800]); half = lambda p: [round(100 * float(np.quantile(np.abs(np.asarray(p, float) - real) / real, x)), 2) for x in (.5, .8)]
    return {"kind": "values", "n": len(real), "unit": unit, "points": [[round(float(real[i]), 1), round(float(pred[i]), 1)] for i in keep], "off": half(pred), "ratio": [round(float(np.quantile(real / pred, x)), 4) for x in (.1, .9)], **({"base_off": half(base)} if base is not None else {})}
'''
