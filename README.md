<p align="center">
  <img src="docs/assets/Dingir.png" alt="TiamaT logo" width="100"/>
</p>

<h1 align="center">TiamaT</h1>

<p align="center">
  <strong>Toolkit for Integrated Annotation and Machine-learning Assisted Training</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11–3.13-blue" alt="Python 3.11–3.13"/>
  <a href="https://github.com/TiamaT-app/TiamaT_app/actions/workflows/tests.yml"><img src="https://github.com/TiamaT-app/TiamaT_app/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License: Apache 2.0"/></a>
</p>

<p align="center">
  <a href="https://tiamat-app.github.io"><strong>Website & documentation</strong></a>
</p>

---

**TiamaT** is a local web application that turns raw, unannotated image collections into annotated, machine learning–ready datasets, and trains object-detection models on them — without writing a line of code.

Rather than evaluating a model against a fixed test set, TiamaT builds the manual correction of predictions into a continuous cycle of training and evaluation. Human expertise stays at the heart of the process, which makes it especially suited to heritage corpora, for which no ideal ground truth exists in advance.

TiamaT was originally built for the analysis of historical documents (medieval manuscripts, museum collections, iconography), but it fits any project where annotations are built incrementally.

> The name is a nod to [Tiamat](https://en.wikipedia.org/wiki/Tiamat), the Mesopotamian goddess of the primordial ocean and chaos — a fitting symbol for turning raw data into structured knowledge.

> [!NOTE]
> The interface is currently available in **French only**. An English version is planned for a future release.

## Table of contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Launching TiamaT](#launching-tiamat)
- [First run: connecting Label Studio](#first-run-connecting-label-studio)
- [Configuration](#configuration)
- [Running the tests](#running-the-tests)
- [Contributing](#contributing)
- [License & attribution](#license--attribution)

---

## How it works

TiamaT guides you through an iterative cycle. Each pass uses your corrections as new ground truth to refine the model, until its results meet your research criteria. At any point you can download annotated images, datasets and performance metrics for publication or further analysis.

| Step | What you do | Powered by |
|------|-------------|------------|
| **1. Import your corpus** | Load your images (manuscripts, photographs, museum records…) through the interface. | |
| **2. Annotate a sample** | Draw bounding boxes around the visual elements you want to detect: miniatures, iconographic motifs, decorations… | [Label Studio](https://labelstud.io/) |
| **3. Check your dataset** | Before training, review the class distribution, the share of annotated images and any imbalance to address. | |
| **4. Train a model** | Set the key parameters (epochs, batch size, image size) and start from scratch or from an existing model, including one trained earlier in TiamaT. | [YOLO (Ultralytics)](https://docs.ultralytics.com/) |
| **5. Run inference** | Apply the model to new, unannotated images; TiamaT generates predictions for each one. | YOLO |
| **6. Review & correct** | Inspect the predictions in Label Studio, fix the errors and validate the results. | Label Studio |
| **7. Evaluate the model** | From the predictions and your corrections, TiamaT computes precision, recall, F1 score and a confusion matrix. | |
| **8. Iterate** | Corrected annotations join the training set. Repeat the cycle as many times as needed. | |

Everything runs on your own machine: your images never leave your computer.

---

## Requirements

- **Python 3.11, 3.12 or 3.13.** Python 3.14 is not supported yet (Label Studio incompatibility).
- **Git**, to clone the repository.
- A few GB of free disk space for the dependencies, plus space for your images and models.
- A GPU (NVIDIA with CUDA, or Apple Silicon) is recommended for training but not required: TiamaT also runs on CPU, more slowly.

Check your Python version:

```bash
python3 --version
```

**macOS users:** if Python is not installed, we recommend using [Homebrew](https://brew.sh):

```bash
brew install python@3.13
```

On Windows, install Python from [python.org](https://www.python.org/downloads/) and tick *Add Python to PATH*; the commands below may then use `python` or `py` instead of `python3`.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/TiamaT-app/TiamaT_app.git
cd TiamaT_app
```

(or with SSH: `git clone git@github.com:TiamaT-app/TiamaT_app.git`)

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv env
source env/bin/activate
```

**Windows**
```bash
python -m venv env
env\Scripts\activate
```

### 3. Install PyTorch

PyTorch is **not** listed in `requirements.txt`, because the right build depends on your hardware (CUDA GPU, Apple Silicon or CPU only). Go to [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), select your configuration and run the command it gives you, inside the activated environment.

Versions tested with TiamaT: `torch==2.12.1`, `torchvision==0.27.1`.

### 4. Install TiamaT's dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This also installs Label Studio, which TiamaT launches for you.

---

## Launching TiamaT

With the virtual environment activated, from the repository folder:

**macOS / Linux**
```bash
source env/bin/activate
python3 run.py
```

**Windows**
```bash
env\Scripts\activate
python run.py
```

Then open **<http://127.0.0.1:5001>** in your browser.

To stop TiamaT, press `Ctrl+C` in the terminal.

---

## First run: connecting Label Studio

TiamaT relies on [Label Studio](https://labelstud.io/) for annotation and correction. It starts Label Studio in the background (at <http://localhost:8080> by default) the first time you reach the annotation step. You then need to link the two once:

1. Open Label Studio in your browser and create an account (it stays local to your machine).
2. In Label Studio, open your account settings and copy your **personal access token**.
3. Paste the token into the form TiamaT displays.

TiamaT then creates and configures the Label Studio projects for you.

---

## Configuration

On first launch, TiamaT creates a `.env` file at the root of the repository with a randomly generated `SECRET_KEY`. You can add the following optional settings to it:

| Variable | Default | Description |
|----------|---------|-------------|
| `LABEL_STUDIO_PORT` | `8080` | Port used by Label Studio. |

Your projects (images, annotations, trained models) are stored in the `projects/` folder, which is excluded from Git.

---

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The test suite also runs automatically on GitHub Actions (Python 3.11 and 3.13) for every push and pull request.

---

## Contributing

Bug reports, ideas and pull requests are welcome. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

Looking for the command-line scripts and Jupyter notebooks instead of the application? They live in a separate repository: [Chaouabti/Tiamat](https://github.com/Chaouabti/Tiamat).

---

## License & attribution

Any use, even partial, of the content of this repository must be accompanied by proper citation.

**Made with ❤️ by [Marion Charpier](https://github.com/Chaouabti/), [Fantin Le Ber](https://github.com/fant1-LB/) & [Eva Riviere](https://github.com/evaaaaaaa894)**
© 2023–2026 • Project **TiamaT** — developed within the TORNE-H project, École nationale des chartes – PSL

Licensed under the [Apache License 2.0](LICENSE).