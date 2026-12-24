# Installation guide (beginner friendly)

**English** · [Français](INSTALL.fr.md)

> Just want to try the models? Use the **live demo** (link at the top of the [README](../README.md)) — nothing to install.
> Want to read or run a notebook? Click its **Open in Colab** badge — it runs in Google's cloud, nothing to install.

Follow the steps below only if you want everything on your own computer.

## 1. Install Python (once)

1. Go to https://www.python.org/downloads/ and download **Python 3.12**.
2. Windows: during installation **tick "Add python.exe to PATH"**, then click *Install Now*.
3. Check: open a terminal (Windows: press `Win`, type `cmd`, Enter) and type `python --version`. You should see `Python 3.12.x`.

## 2. Download the project

- Easiest: on the GitHub page click the green **Code** button → **Download ZIP**, then unzip it.
- Or with Git: `git clone https://github.com/youssouf-saouli/modellab.git`

## 3. Start the app

| System | What to do |
|--------|------------|
| Windows | Open the folder and **double-click `scripts\run.bat`** |
| macOS / Linux | Open a terminal in the folder and run `scripts/run.sh` |

Nothing is installed: the website runs in your browser. It opens on **http://localhost:8000** and needs internet to load its libraries. To stop, close the black window (or press `Ctrl+C`).

## 4. Open the notebooks locally

The first launch creates a private environment (`.venv`) and installs the libraries (about 3 GB, because of TensorFlow and PyTorch).

- Windows: open a terminal in the folder and run `scripts\run.bat notebooks`
- macOS / Linux: `scripts/run.sh notebooks`

Jupyter opens in the browser; click a notebook, then *Run → Run All Cells*.
Running a notebook re-trains its model and updates `api/models/`. To send it to the website, run `python tools/export_models.py`.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `'python' is not recognized` | Python is not in PATH: reinstall it and tick *Add python.exe to PATH*. |
| Installation fails on TensorFlow | Use Python 3.10–3.13 (64-bit). Check with `python --version`. |
| `Address already in use` / port 8000 busy | Another app uses port 8000: close it, or run `python tools/serve.py 8001`. |
| The advanced mode cannot start Python | It downloads Python once from a public server (jsdelivr.net). Check that your network allows it, then click *Try again*. |
| Windows SmartScreen blocks `scripts\run.bat` | Click *More info* → *Run anyway* (read it first: it only starts the website). |

## Deploy your own copy for free (optional)

On https://vercel.com import the GitHub repo, set *Root Directory* = `web`, framework = *Other*. That is all: there is no server.
