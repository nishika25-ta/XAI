# XAI-PE Analyzer

**Explainable AI for Windows malware detection**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple.svg)](https://shap.readthedocs.io/)

Detects malware in Windows Portable Executable (PE) files and shows *why*: every verdict comes
with the features that pushed it toward benign or malware, measured with SHAP.

![XAI-PE report: verdict, malware probability and the features that moved it](docs/screenshot.png)

## Features

- **Explainable verdicts:** SHAP values for every prediction, drawn to scale in the web UI.
- **412 features** per file: headers, sections, imports, exports, entropy, byte histogram and strings.
- **XGBoost or LightGBM** classifiers, with GPU training.
- **Web interface:** drop several files to queue a batch, or scan a path on the machine. Each report
  shows the malware probability against the 50% cut-off, the top features, sections with entropy and
  permissions, flagged imports and hashes, with JSON export. The **Model** tab shows what the model
  weighs most and retrains the demo model.
- **Command line** for single files, folders, HTML reports and feature importance.
- **EMBER compatible:** train on the EMBER 2018 dataset (1.1 million samples).

## Quick start

```bash
git clone https://github.com/nishika25-ta/XAI.git
cd XAI

python -m venv venv
.\venv\Scripts\activate        # Windows
source venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

### Web interface

```bash
python app.py
```

Open http://localhost:5000. The app loads the model in `models/demo`. If there is none, it trains a
demo model on synthetic data first, which takes a minute.

![XAI-PE welcome screen](docs/screenshot-welcome.png)

### Command line

```bash
# Windows PowerShell: $env:PYTHONPATH="src"   Linux / macOS: export PYTHONPATH=src

# Train a demo model on synthetic data
python -m xai_pe train --demo --samples 5000 --output ./models/demo --no-gpu

# Scan one file (SHAP explanation is on by default)
python -m xai_pe scan C:\Windows\System32\notepad.exe --model ./models/demo

# Scan every .exe and .dll in a folder and save the results
python -m xai_pe scan ./samples/ --model ./models/demo --output results.json
```

`pip install -e .` also installs the `xai-pe` command, so `xai-pe scan …` works without `PYTHONPATH`.

## Sample output

```
✅ BENIGN
   Confidence: 99.89%

Top Contributing Features:
┏━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ #  ┃ Feature                  ┃ SHAP Value ┃
┡━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ 1  │ Section 0 entropy        │ -5.192     │
│ 2  │ Section 1 entropy        │ -1.335     │
│ 3  │ Section 2 entropy        │ -0.328     │
│ 4  │ Suspicious API imports   │ +0.060     │
└────┴──────────────────────────┴────────────┘
```

## CLI commands

| Command | What it does |
|---|---|
| `train --demo --samples 10000 --output ./models/trained` | Trains on synthetic data |
| `train --data-dir ./ember2018/ --gpu --output ./models/ember` | Trains on EMBER |
| `train … --model-type lightgbm` | Uses LightGBM instead of XGBoost |
| `scan <file or folder> --model <dir>` | Scans; add `--output results.json`, `--html report.html`, `--no-explain` |
| `explain <file> --model <dir> --output report.html` | Writes an HTML report for one file |
| `features --model <dir> --top 20` | Shows the most important features |
| `info` | Shows the Python, OS and package versions |

`scan`, `explain` and `features` also take `--demo`, which trains a model on synthetic data first.

## Web API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web interface |
| `/api/analyze` | POST | Upload a PE file (up to 100 MB): verdict, probabilities, top features, PE structure, hashes |
| `/api/scan-path` | POST | Same, for a file path on the machine running the server |
| `/api/model-info` | GET | Whether a model is loaded, and its 20 most important features |
| `/api/train` | POST | Retrains the demo model (`n_samples`, default 3000) and saves it to `models/demo` |

Uploaded files are deleted after each scan.

## Feature categories

| Category | Count | Description |
|---|---|---|
| General | 9 | File and virtual size, debug info, relocations, resources, signature, TLS |
| Header | 35 | PE header fields, timestamp, characteristics, versions, sizes |
| Sections | 100 | 10 sections × 10 features (entropy, sizes, permissions) |
| Imports | 3 | DLL count, function count, suspicious APIs |
| Exports | 1 | Exported function count |
| Byte histogram | 256 | Byte frequency distribution |
| Entropy | 4 | Mean, minimum, maximum and spread of byte entropy |
| Strings | 4 | String count, length, URLs, IP addresses |

## Project structure

```
XAI/
├── src/xai_pe/
│   ├── analyzer.py            # Main interface: analyze, explain, train, save, load
│   ├── cli.py                 # Command line (python -m xai_pe)
│   ├── features/
│   │   ├── extractor.py       # PE parsing with pefile
│   │   └── vectorizer.py      # 412-feature vectors
│   ├── model/
│   │   ├── trainer.py         # XGBoost / LightGBM classifier
│   │   └── config.py          # Training settings
│   ├── explainer/
│   │   ├── shap_explainer.py  # SHAP TreeExplainer
│   │   └── visualization.py   # Plots and HTML reports
│   └── data/
│       ├── ember_loader.py    # EMBER dataset loader
│       └── sample_generator.py # Synthetic training data
├── web/
│   ├── templates/index.html   # Web interface
│   └── static/                # CSS (tokens, base, style), JavaScript, logo and icons
├── tests/                     # pytest tests
├── docs/                      # Screenshots, logo and thumbnails
├── app.py                     # Flask server
├── requirements.txt
└── setup.py
```

## Tech stack

- **Python 3.9+**
- **XGBoost / LightGBM:** gradient-boosted classifiers
- **SHAP:** explanations (TreeExplainer)
- **pefile:** PE parsing
- **Flask:** web server and API
- **HTML, CSS and JavaScript:** web interface, no build step
- **Click and Rich:** command line

## Training on EMBER

For real detection, train on the [EMBER dataset](https://github.com/elastic/ember) instead of synthetic data:

```bash
# Download EMBER 2018 (about 60 GB) and extract it to ./ember2018/
pip install git+https://github.com/elastic/ember.git
python -c "import ember; ember.create_vectorized_features('./ember2018/')"

python -m xai_pe train --data-dir ./ember2018/ --gpu --output ./models/production
```

## Tests

```bash
pytest tests/
```

## Disclaimer

For **educational and research use only**.

- Only scan files you own or are allowed to analyze.
- The demo model is trained on synthetic data and is not fit for real malware detection.
- Run it in a controlled environment. It does not replace antivirus software.
- The web server only listens on your own machine (127.0.0.1) and only answers its own page, because
  it scans any path it is given. Do not expose it to a network.

## License

MIT. See [LICENSE](LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Fork the repository, create a branch and open a pull request.
Questions and bugs go in GitHub issues.
