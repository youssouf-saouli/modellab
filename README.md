<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="ModelLab logo" height="64"></picture></p>

# ModelLab — Ask a real model a question, see how often it is right

![ModelLab home](docs/screenshots/home-desktop-en-light.png)

**English** · [Français](README.fr.md)

> **Live demo: https://youssouf-saouli.github.io/modellab/** — no installation needed.

Made by **Youssouf SAOULI**. Three parts:

1. **For everyone.** Ten everyday questions: what is this home worth in France, does this job pay more than €2,500, is this message spam… You answer a few questions, the model replies, and a chart shows its answers next to the truth on cases it had never seen.
2. **Advanced, for developers.** Bring your own CSV and choose a model. ModelLab checks the data, compares your model with the others, and says if you should switch. It then gives you the notebook and the predictions.
3. **23 notebooks.** One per technique, saved with their results.

There is **no server**. The models, and even the training on your file, run in your browser: the file never leaves your computer.

Every notebook follows the same template, so it doubles as a starting point for your own data:

**1. Problem → 2. Data → 3. Cleaning → 4. Model → 5. Evaluation → 6. "Adapt it to your data" checklist**

## Notebooks

| # | Technique | Dataset | Open |
|---|-----------|---------|------|
| 01 | Linear regression, on the electricity France uses | RTE, ODRÉ 2016-2026 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/01_linear_regression.ipynb) |
| 02 | Logistic regression (binary classification) | Titanic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/02_logistic_regression.ipynb) |
| 03 | Classification models compared (KNN, tree, random forest, SVM, logistic) | Dry Bean (UCI) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/03_classification_models.ipynb) |
| 04 | Model evaluation & tuning (K-fold, GridSearchCV, threshold, fairness) | INSEE pay data 2023 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/04_model_evaluation.ipynb) |
| 05 | Neural networks — multilayer perceptron (Keras) | MNIST | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/05_neural_networks_mlp.ipynb) |
| 06 | Computer vision — convolutional neural network (Keras) | CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/06_computer_vision_cnn.ipynb) |
| 07 | Time series: stationarity, SARIMA, and how to treat COVID | Eurostat flights 2002-2026 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/07_time_series.ipynb) |
| 08 | Exploratory data analysis with pandas | Sample Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/08_eda_superstore.ipynb) |
| 09 | Linear algebra for ML with NumPy | synthetic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/09_linear_algebra_numpy.ipynb) |
| 10 | House prices: outliers, VIF, influence, Ridge, Lasso, ElasticNet | Ames Housing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/10_house_prices_regularisation.ipynb) |
| 11 | Multi-class from phone sensors: folds by person, feature selection, SMOTE | UCI HAR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/11_multiclass_activity_sensors.ipynb) |
| 12 | Decision tree to XGBoost, early stopping, grid / random / Optuna search | UCI Bike Sharing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/12_trees_to_boosting.ipynb) |
| 13 | Unemployment: ten leading indicators against a naive forecast, rolling origin, one final test | Eurostat, INSEE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/13_unemployment_forecasting.ipynb) |
| 14 | Statistics and hypothesis tests | Palmer penguins | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/14_statistics_hypothesis_tests.ipynb) |
| 15 | PCA by hand, gradient descent, linear and integer programming | Penguins, synthetic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/15_pca_optimisation.ipynb) |
| 16 | SQL: joins, cleaning, CTEs, window functions | Superstore | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/16_sql_analysis.ipynb) |
| 17 | Text classification: regex, cleaning, TF-IDF, Naive Bayes, SVM | UCI SMS Spam | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/17_nlp_text_classification.ipynb) |
| 18 | Embeddings, 1D CNN, RNN, LSTM, GRU | UCI Sentiment Sentences | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/18_nlp_sequence_models.ipynb) |
| 19 | Transformers: attention, fine-tuning, named entities | Sentiment Sentences, WikiANN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/19_transformers_ner.ipynb) |
| 20 | RAG and prompting, with measured search and checked JSON | SQuAD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/20_rag_and_prompting.ipynb) |
| 21 | Object detection and segmentation: IoU, NMS, AP | Penn-Fudan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/21_detection_segmentation.ipynb) |
| 22 | Perceptron, convolution by hand, regularisation, transfer learning | MNIST, CIFAR-10 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/22_training_neural_networks.ipynb) |
| 23 | Home prices: clean sales, encoding a town without a leak, common-sense constraints | DVF 2024-2025 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssouf-saouli/modellab/blob/main/notebooks/23_home_prices_france.ipynb) |

Notebooks 18 to 21 download public models or data on the first run. In Colab, 12, 19 and 20 need `!pip install -q optuna seqeval rank_bm25` first. Data sources and licences: [data/SOURCES.md](data/SOURCES.md).

All notebooks are saved **with their outputs** (readable directly on GitHub) and run as-is in Google Colab.

## The simple mode

| Question | Data | On cases never seen | Simple answer |
|---|---|---|---|
| What is this home worth in France? | DVF, tax office, sales of 2024-2025 | half within 18 % | 19 % (area × usual price of the town) |
| How much electricity will France use in a day? | RTE and ODRÉ, daily, 2016 to October 2026 | 3.0 % off on average | 6.2 % (same weekday last year) |
| Does this job pay more than €2,500 net a month? | INSEE, pay records of 2023 | right 81 times out of 100 | 56 (always “no”), 77 (job family only) |
| How many people will take the plane in France? | Eurostat, monthly, 2002 to April 2026 | 4.6 % off on 24 months | 4.9 % (repeat the last year) |
| Is this message a scam or spam? | UCI SMS Spam, messages of the 2000s | right 99 times out of 100 | 87 |
| Can a computer read your handwriting? | MNIST, 1990s | right 98 times out of 100 | 11 |
| Would this passenger have survived the Titanic? | Passenger list of 1912 | right 80 times out of 100 | 61 |
| What is in this photo? | CIFAR-10, 2009 | right 69 times out of 100 | 10 |
| Which kind of bean is this? | UCI Dry Bean, 2020 | right 92 times out of 100 | 26 |

The answer follows each change you make. An impossible answer (40 m² with 12 rooms, −5 °C in August, a farm worker in a bank) gets an explanation and no prediction. COVID months are hidden from the flight model: without that, its error is 21.7 %. On the last 12 months alone, repeating the year before is better than the model (1.6 % against 1.9 %).

Each table model can also answer a whole CSV. It needs its own columns: the page lists them, helps to match other names, and sends a file about something else to the advanced mode.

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

Full guide: **[docs/INSTALL.md](docs/INSTALL.md)**. Python 3.10 to 3.13.

- **Website:** double-click `scripts\run.bat` (Windows) or run `scripts/run.sh` (macOS, Linux). Nothing to install, but the page needs internet for its libraries.
- **Notebooks:** `scripts\run.bat notebooks` or `scripts/run.sh notebooks` (about 3 GB of libraries)
- **Optional API:** `scripts\run.bat api` or `scripts/run.sh api`, then http://localhost:8000/docs
- **Tests:** `pip install pytest httpx`, then `python -m pytest tests`

## Structure

```
notebooks/   23 notebooks, saved with their results
docs/        installation guide, screenshots
scripts/     run.sh and run.bat
data/        small datasets; sources, periods and licences in SOURCES.md
web/         the website: app.js (simple mode), predict.js, lab/ (advanced mode), models/, demo/, samples/
api/         optional FastAPI service, and the trained models
tools/       scripts that download the official data, build the notebooks, export the models
tests/       tests of the advanced engine, of the impossible answers and of the API
```

## Free hosting

GitHub Pages serves the `web/` folder (`.github/workflows`). Any static host works. There is no server to pay for or to wake up.

## Keywords

machine learning portfolio, data science projects, scikit-learn, Keras, TensorFlow, linear regression, logistic regression,
classification, random forest, SVM, KNN, model evaluation, cross-validation, GridSearchCV, neural network, MLP, CNN,
Pyodide, ONNX Runtime Web, in-browser machine learning,
computer vision, image classification, MNIST, CIFAR-10, time series forecasting, SARIMA, ARIMA, pandas EDA, FastAPI,
Youssouf SAOULI.

## Author

**Youssouf SAOULI** — Data & AI engineer · [GitHub](https://github.com/youssouf-saouli)

## License

[MIT](LICENSE). Data: DGFiP / Etalab, INSEE, RTE and ODRÉ (*Licence Ouverte 2.0*), Eurostat, UCI and others. Every source is in [data/SOURCES.md](data/SOURCES.md).
