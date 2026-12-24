<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="ModelLab logo" height="64"></picture></p>

# ModelLab — Ask a real model a question, see how often it is right

![ModelLab home](docs/screenshots/home-desktop-en-light.png)

**English** · [Français](README.fr.md)

> **Live demo: https://yous-ai.github.io/modellab/** — no installation needed.

Made by **Youssouf SAOULI**. Three parts:

1. **For everyone.** Ten everyday questions: what is this house worth, is this message spam, which digit did I draw… You answer a few questions, the model replies, and a chart shows its answers next to the truth on cases it had never seen.
2. **Advanced, for developers.** Bring your own CSV and choose a model. ModelLab checks the data, compares your model with the others, and says if you should switch. It then gives you the notebook and the predictions.
3. **22 notebooks.** One per technique, saved with their results.

There is **no server**. The models, and even the training on your file, run in your browser: the file never leaves your computer.

Every notebook follows the same template, so it doubles as a starting point for your own data:

**1. Problem → 2. Data → 3. Cleaning → 4. Model → 5. Evaluation → 6. "Adapt it to your data" checklist**

## Notebooks

| # | Technique | Dataset | Open |
|---|-----------|---------|------|
| 01 | Linear regression (simple & multiple) | 50 Startups | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/01_linear_regression.ipynb) |
| 02 | Logistic regression (binary classification) | Titanic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/02_logistic_regression.ipynb) |
| 03 | Classification models compared (KNN, tree, random forest, SVM, logistic) | Dry Bean (UCI) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/03_classification_models.ipynb) |
| 04 | Model evaluation & tuning (K-fold, GridSearchCV, ROC/PR, threshold) | Adult Income (UCI) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/04_model_evaluation.ipynb) |
| 05 | Neural networks — multilayer perceptron (Keras) | MNIST | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/05_neural_networks_mlp.ipynb) |
| 06 | Computer vision — convolutional neural network (Keras) | CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/06_computer_vision_cnn.ipynb) |
| 07 | Time series — stationarity, ACF/PACF, SARIMA forecast | Air Passengers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/07_time_series.ipynb) |
| 08 | Exploratory data analysis with pandas | Sample Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/08_eda_superstore.ipynb) |
| 09 | Linear algebra for ML with NumPy | synthetic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/09_linear_algebra_numpy.ipynb) |
| 10 | House prices: outliers, VIF, influence, Ridge, Lasso, ElasticNet | Ames Housing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/10_house_prices_regularisation.ipynb) |
| 11 | Multi-class from phone sensors: folds by person, feature selection, SMOTE | UCI HAR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/11_multiclass_activity_sensors.ipynb) |
| 12 | Decision tree to XGBoost, early stopping, grid / random / Optuna search | UCI Bike Sharing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/12_trees_to_boosting.ipynb) |
| 13 | Unemployment: ten leading indicators against a naive forecast, rolling origin, one final test | Eurostat, INSEE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/13_unemployment_forecasting.ipynb) |
| 14 | Statistics and hypothesis tests | Palmer penguins | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/14_statistics_hypothesis_tests.ipynb) |
| 15 | PCA by hand, gradient descent, linear and integer programming | Penguins, synthetic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/15_pca_optimisation.ipynb) |
| 16 | SQL: joins, cleaning, CTEs, window functions | Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/16_sql_analysis.ipynb) |
| 17 | Text classification: regex, cleaning, TF-IDF, Naive Bayes, SVM | UCI SMS Spam | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/17_nlp_text_classification.ipynb) |
| 18 | Embeddings, 1D CNN, RNN, LSTM, GRU | UCI Sentiment Sentences | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/18_nlp_sequence_models.ipynb) |
| 19 | Transformers: attention, fine-tuning, named entities | Sentiment Sentences, WikiANN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/19_transformers_ner.ipynb) |
| 20 | RAG and prompting, with measured search and checked JSON | SQuAD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/20_rag_and_prompting.ipynb) |
| 21 | Object detection and segmentation: IoU, NMS, AP | Penn-Fudan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/21_detection_segmentation.ipynb) |
| 22 | Perceptron, convolution by hand, regularisation, transfer learning | MNIST, CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yous-ai/modellab/blob/main/notebooks/22_training_neural_networks.ipynb) |

Notebooks 18 to 21 download public models or data on the first run. In Colab, 12, 19 and 20 need `!pip install -q optuna seqeval rank_bm25` first. Data sources and licences: [data/SOURCES.md](data/SOURCES.md).

All notebooks are saved **with their outputs** (readable directly on GitHub) and run as-is in Google Colab.

## The simple mode

| Question | Model | On cases it had never seen |
|---|---|---|
| What is this house worth? | gradient boosting | half of the answers less than 6 % away, 8 out of 10 less than 12 % |
| Is this message spam? | TF-IDF + logistic regression | right 99 times out of 100 (simple answer: 87) |
| Which digit did you draw? | neural network (MLP) | right 98 times out of 100 (simple answer: 11) |
| What is in this photo? | CNN | right 69 times out of 100 (simple answer: 10) |
| How many people will take the plane? | SARIMA | 8 % off on average (simple answer: 16 % off) |
| Would this passenger have survived? | logistic regression | right 80 times out of 100 (simple answer: 61) |
| Which kind of bean is this? | SVM | right 92 times out of 100 (simple answer: 26) |
| More than $50,000 a year in 1994? | gradient boosting | right 87 times out of 100 (simple answer: 76) |
| What profit for this company? | linear regression | half of the answers less than 6 % away, but only 10 test cases |

**Unemployment** is shown as an experiment, not as a live prediction. The ten indicators helped on 2005-2018 (up to 23 % less error, 6 months ahead) but not on the final test from 2019 (no clear gain over "no change").

## The advanced mode

![Advanced mode](docs/screenshots/advanced-desktop-en-light.png)

- **Checks the file:** separators, title lines, types, holes, repeated rows, identifiers, unbalanced answers, and columns that give the answer away (leaks).
- **Compares fairly:** the model you chose, all the others and a very simple answer, on the same 5 splits. For a time series, it always learns on the past and checks on the future.
- **Gives a clear verdict:** switch only if the gain is at least 2 % *and* larger than what luck can explain. Otherwise it says the gap could be luck.
- **Tests once:** 20 % of the rows are kept aside until the end.
- **Gives you the work:** the full notebook for *your* file (it runs alone in Jupyter or Colab) and the predictions as a CSV. The results on the page come from running those very cells.

Six kinds of models can be trained: linear, naive Bayes, nearest neighbours, decision tree, random forest, gradient boosting. Limits: 20 MB, 100 columns, 20,000 rows used. Image networks and transformers cannot be trained there: a browser tab is too small for them.

Four invented sample files are included, one of them messy on purpose.

## How it works

```
notebooks ──train──> api/models ──tools/export_models.py──> web/models (JSON, ONNX)
                                                                 │
          visitor's browser:  predict.js / ONNX Runtime Web  <───┘   simple mode
                              engine.py in Pyodide (Python)          advanced mode
```

- The scikit-learn models are exported to JSON and replayed in JavaScript. `tools/export_models.py` compares every export with the original.
- The two Keras networks are converted to ONNX. On 10,000 test images each, they give the same answers as Keras.
- The advanced mode runs real scikit-learn, in a Web Worker, thanks to Pyodide.

**Download sizes, measured:** 0.3 MB for the home page, 0.6 to 1.6 MB for a question, 4 MB for a question on images. The advanced mode needs about 33 MB the first time. On a busy two-core test machine it was ready after 22 to 69 seconds, then compared the models in 9 to 39 seconds.

## Run it on your computer

Full guide: **[INSTALL.md](INSTALL.md)**. Python 3.10 to 3.13.

- **Website:** double-click `run.bat` (Windows) or run `./run.sh` (macOS, Linux). Nothing to install, but the page needs internet for its libraries.
- **Notebooks:** `run.bat notebooks` or `./run.sh notebooks` (about 3 GB of libraries)
- **Optional API:** `run.bat api` or `./run.sh api`, then http://localhost:8000/docs
- **Tests:** `pip install pytest httpx`, then `python -m pytest tests`

## Structure

```
notebooks/   22 notebooks, saved with their results
data/        small datasets, sources and licences
web/         the website: app.js (simple mode), predict.js, lab/ (advanced mode), models/, demo/
api/         optional FastAPI service, and the trained models
tools/       scripts that build the notebooks, export the models, make the sample files
tests/       tests of the advanced engine and of the API
```

## Free hosting

Any static host works. On Vercel: import the repository, set *Root Directory* to `web` and the framework to *Other*. There is no server to pay for or to wake up.

## Keywords

machine learning portfolio, data science projects, scikit-learn, Keras, TensorFlow, linear regression, logistic regression,
classification, random forest, SVM, KNN, model evaluation, cross-validation, GridSearchCV, neural network, MLP, CNN,
Pyodide, ONNX Runtime Web, in-browser machine learning,
computer vision, image classification, MNIST, CIFAR-10, time series forecasting, SARIMA, ARIMA, pandas EDA, FastAPI,
Youssouf SAOULI.

## Author

**Youssouf SAOULI** — Data & AI engineer · [GitHub](https://github.com/yous-ai)

## License

[MIT](LICENSE). Datasets belong to their original authors (Kaggle Titanic, UCI Dry Bean — Koklu & Ozkan 2020, UCI Adult, Box & Jenkins Air Passengers, Tableau Sample Superstore, MNIST, CIFAR-10).
