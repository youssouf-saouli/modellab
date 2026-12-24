<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="Logo ModelLab" height="64"></picture></p>

# ModelLab — Posez une question à un vrai modèle, et voyez s'il a souvent raison

![Accueil ModelLab](docs/screenshots/home-desktop-fr-light.png)

[English](README.md) · **Français**

> **Démo en ligne : https://youssouf-saouli.github.io/modellab/** — aucune installation nécessaire.

Réalisé par **Youssouf SAOULI**. Trois parties :

1. **Pour tout le monde.** Dix questions du quotidien : combien vaut ce logement en France, ce métier paie-t-il plus de 2 500 €, ce message est-il un spam… Vous répondez à quelques questions, le modèle répond, et un graphique montre ses réponses face à la vérité sur des cas jamais vus.
2. **Avancé, pour les développeurs.** Apportez votre CSV et choisissez un modèle. ModelLab vérifie les données, compare votre modèle aux autres et dit s'il faut en changer. Il vous donne ensuite le notebook et les prédictions.
3. **23 notebooks.** Un par technique, enregistrés avec leurs résultats.

Il n'y a **aucun serveur**. Les modèles, et même l'entraînement sur votre fichier, tournent dans votre navigateur : le fichier ne quitte jamais votre ordinateur.

Tous les notebooks suivent le même plan, réutilisable pour vos propres données :

**1. Problème → 2. Données → 3. Nettoyage → 4. Modèle → 5. Évaluation → 6. Check-list « Adaptez-le à vos données »**

## Notebooks

| # | Technique | Jeu de données | Ouvrir |
|---|-----------|----------------|--------|
| 01 | Régression linéaire, sur l'électricité consommée en France | RTE, ODRÉ 2016-2026 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/01_linear_regression.ipynb) |
| 02 | Régression logistique (classification binaire) | Titanic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/02_logistic_regression.ipynb) |
| 03 | Comparaison de modèles de classification | Dry Bean (UCI) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/03_classification_models.ipynb) |
| 04 | Évaluation et optimisation (K-fold, GridSearchCV, seuil, équité) | Paie Insee 2023 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/04_model_evaluation.ipynb) |
| 05 | Réseau de neurones — perceptron multicouche (Keras) | MNIST | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/05_neural_networks_mlp.ipynb) |
| 06 | Vision par ordinateur — réseau convolutif (CNN) | CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/06_computer_vision_cnn.ipynb) |
| 07 | Séries temporelles : stationnarité, SARIMA, et comment traiter le COVID | Vols Eurostat 2002-2026 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/07_time_series.ipynb) |
| 08 | Analyse exploratoire avec pandas | Sample Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/08_eda_superstore.ipynb) |
| 09 | Algèbre linéaire pour le ML avec NumPy | synthétique | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/09_linear_algebra_numpy.ipynb) |
| 10 | Prix immobiliers : valeurs extrêmes, VIF, influence, Ridge, Lasso, ElasticNet | Ames Housing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/10_house_prices_regularisation.ipynb) |
| 11 | Multiclasse sur capteurs de téléphone : validation par personne, sélection de variables, SMOTE | UCI HAR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/11_multiclass_activity_sensors.ipynb) |
| 12 | De l'arbre de décision à XGBoost, arrêt anticipé, recherche grille / aléatoire / Optuna | UCI Bike Sharing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/12_trees_to_boosting.ipynb) |
| 13 | Chômage : dix indicateurs avancés contre une prévision naïve, origine glissante, un seul test final | Eurostat, INSEE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/13_unemployment_forecasting.ipynb) |
| 14 | Statistiques et tests d'hypothèse | Palmer penguins | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/14_statistics_hypothesis_tests.ipynb) |
| 15 | ACP à la main, descente de gradient, programmation linéaire et entière | Penguins, synthetic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/15_pca_optimisation.ipynb) |
| 16 | SQL : jointures, nettoyage, CTE, fonctions de fenêtre | Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/16_sql_analysis.ipynb) |
| 17 | Classification de texte : regex, nettoyage, TF-IDF, Naive Bayes, SVM | UCI SMS Spam | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/17_nlp_text_classification.ipynb) |
| 18 | Embeddings, CNN 1D, RNN, LSTM, GRU | UCI Sentiment Sentences | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/18_nlp_sequence_models.ipynb) |
| 19 | Transformers : attention, fine-tuning, entités nommées | Sentiment Sentences, WikiANN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/19_transformers_ner.ipynb) |
| 20 | RAG et prompting, recherche mesurée et JSON vérifié | SQuAD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/20_rag_and_prompting.ipynb) |
| 21 | Détection et segmentation d'objets : IoU, NMS, AP | Penn-Fudan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/21_detection_segmentation.ipynb) |
| 22 | Perceptron, convolution à la main, régularisation, transfert d'apprentissage | MNIST, CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/22_training_neural_networks.ipynb) |
| 23 | Prix des logements : ventes propres, encodage d'une ville sans fuite, contraintes de bon sens | DVF 2024-2025 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/23_home_prices_france.ipynb) |

Les notebooks 18 à 21 téléchargent des modèles ou des données publics à la première exécution. Dans Colab, 12, 19 et 20 demandent d'abord `!pip install -q optuna seqeval rank_bm25`. Sources et licences des données : [data/SOURCES.md](data/SOURCES.md).

Les notebooks sont en anglais (avec un résumé en français en haut), enregistrés **avec leurs résultats** et exécutables tels quels dans Google Colab.

## Le mode simple

| Question | Données | Sur des cas jamais vus | Réponse simple |
|---|---|---|---|
| Combien vaut ce logement en France ? | DVF, impôts, ventes de 2024-2025 | la moitié à moins de 18 % | 19 % (surface × prix habituel de la ville) |
| Combien d'électricité la France consomme-t-elle en un jour ? | RTE et ODRÉ, chaque jour, 2016 à octobre 2026 | 3,0 % d'erreur en moyenne | 6,2 % (même jour l'an dernier) |
| Ce métier paie-t-il plus de 2 500 € net par mois ? | Insee, données de paie de 2023 | raison 81 fois sur 100 | 56 (toujours « non »), 77 (famille de métier seule) |
| Combien de personnes prendront l'avion en France ? | Eurostat, chaque mois, 2002 à avril 2026 | 4,6 % d'erreur sur 24 mois | 4,9 % (répéter la dernière année) |
| Ce message est-il un spam ? | UCI SMS Spam, messages des années 2000 | raison 99 fois sur 100 | 87 |
| Un ordinateur peut-il lire votre écriture ? | MNIST, années 1990 | raison 98 fois sur 100 | 11 |
| Ce passager aurait-il survécu au Titanic ? | Liste des passagers de 1912 | raison 80 fois sur 100 | 61 |
| Qu'y a-t-il sur cette photo ? | CIFAR-10, 2009 | raison 69 fois sur 100 | 10 |
| De quelle variété est ce haricot ? | UCI Dry Bean, 2020 | raison 92 fois sur 100 | 26 |

La réponse suit chaque changement. Une réponse impossible (40 m² avec 12 pièces, −5 °C en août, un ouvrier agricole dans une banque) reçoit une explication et aucune prédiction. Les mois de COVID sont cachés au modèle des vols : sans cela, son erreur est de 21,7 %. Sur les 12 derniers mois seuls, répéter l'année d'avant fait mieux que le modèle (1,6 % contre 1,9 %).

Chaque modèle de tableau peut aussi répondre à un CSV entier. Il lui faut ses propres colonnes : la page les liste, aide à retrouver celles qui ont un autre nom, et envoie un fichier qui parle d'autre chose vers le mode avancé.

Le **chômage** est présenté comme une expérience, pas comme une prédiction en direct. Les dix indicateurs aidaient sur 2005-2018 (jusqu'à 23 % d'erreur en moins, à 6 mois) mais pas sur le test final à partir de 2019 (pas de gain net face à « rien ne change »).

## Le mode avancé

![Mode avancé](docs/screenshots/advanced-desktop-fr-light.png)

- **Il vérifie le fichier :** séparateurs, lignes de titre, types, trous, doublons, identifiants, réponses déséquilibrées, et colonnes qui donnent la réponse (fuites).
- **Il compare équitablement :** le modèle choisi, tous les autres et une réponse très simple, sur les mêmes 5 découpages. Pour une série dans le temps, il apprend toujours sur le passé et vérifie sur le futur.
- **Il donne un verdict clair :** changer seulement si le gain atteint 2 % *et* dépasse ce que le hasard explique. Sinon, il dit que l'écart peut venir du hasard.
- **Il teste une seule fois :** 20 % des lignes restent de côté jusqu'à la fin.
- **Il vous donne le travail :** le notebook complet pour *votre* fichier (il s'exécute seul dans Jupyter ou Colab) et les prédictions en CSV. Les résultats de la page viennent de l'exécution de ces mêmes cellules.

Six familles de modèles sont entraînables : linéaire, Bayes naïf, plus proches voisins, arbre de décision, forêt aléatoire, gradient boosting. Limites : 20 Mo, 100 colonnes, 20 000 lignes utilisées. Les réseaux pour images et les transformers ne s'y entraînent pas : un onglet est trop petit pour eux.

Quatre fichiers d'exemple inventés sont fournis, dont un volontairement abîmé.

## Comment ça marche

- Les modèles scikit-learn sont exportés en JSON et rejoués en JavaScript. `tools/export_models.py` compare chaque export avec l'original.
- Les deux réseaux Keras sont convertis en ONNX. Sur 10 000 images de test chacun, ils donnent les mêmes réponses que Keras.
- Le mode avancé exécute le vrai scikit-learn, dans un Web Worker, grâce à Pyodide.

**Tailles mesurées :** 0,3 Mo pour l'accueil, 0,6 à 1,6 Mo pour une question, 4 Mo pour une question sur image. Le mode avancé demande environ 33 Mo la première fois. Sur une machine de test à deux cœurs très occupée, il était prêt en 22 à 69 secondes, puis comparait les modèles en 9 à 39 secondes.

## Lancer sur votre ordinateur

Guide complet : **[docs/INSTALL.fr.md](docs/INSTALL.fr.md)**. Python 3.10 à 3.13.

- **Site :** double-cliquez sur `scripts\run.bat` (Windows) ou lancez `scripts/run.sh` (macOS, Linux). Rien à installer, mais la page a besoin d'internet pour ses bibliothèques.
- **Notebooks :** `scripts\run.bat notebooks` ou `scripts/run.sh notebooks` (environ 3 Go de bibliothèques)
- **API facultative :** `scripts\run.bat api` ou `scripts/run.sh api`, puis http://localhost:8000/docs
- **Tests :** `pip install pytest httpx`, puis `python -m pytest tests`

## Hébergement gratuit

GitHub Pages publie le dossier `web/` (`.github/workflows`). N'importe quel hébergeur statique convient. Il n'y a aucun serveur à payer ni à réveiller.

## Auteur

**Youssouf SAOULI** — Ingénieur Data & IA · [GitHub](https://github.com/youssouf-saouli)

## Licence

[MIT](LICENSE). Données : DGFiP / Etalab, Insee, RTE et ODRÉ (*Licence Ouverte 2.0*), Eurostat, UCI et d'autres. Toutes les sources sont dans [data/SOURCES.md](data/SOURCES.md).
