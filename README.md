# 🔬 XAI-PE Analyzer

**Explainable AI for Windows Malware Detection**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple.svg)](https://shap.readthedocs.io/)

A machine learning tool for detecting malware in Windows Portable Executable (PE) files with **explainable AI** - understand *why* a file is classified as malicious or benign.

![XAI-PE report: verdict, malware probability and the features that moved it](docs/screenshot.png)

---

## ✨ Features

- 🎯 **High Accuracy Detection** - XGBoost/LightGBM classifiers with GPU acceleration
- 🔍 **Explainable Predictions** - SHAP-based explanations for every decision
- 📊 **412 Security Features** - Headers, sections, imports, entropy, byte histograms
- 🌐 **Web Interface** - Drop several files to queue a batch, or scan a path on the machine. Each report shows the verdict, the features that pushed it toward benign or malware, sections with entropy, flagged imports and hashes, with JSON export
- 💻 **CLI Tool** - Command-line interface for automation and scripting
- 📈 **EMBER Compatible** - Train on the EMBER dataset (1.1M samples)

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/nishika25-ta/XAI.git
cd XAI

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Train a Demo Model

```bash
# Set Python path
$env:PYTHONPATH="src"  # Windows PowerShell
export PYTHONPATH=src   # Linux/Mac

# Train on synthetic data
python -m xai_pe train --demo --samples 5000 --output ./models/demo --no-gpu
```

### Scan Files

```bash
# Scan a single file
python -m xai_pe scan C:\Windows\System32\notepad.exe --model ./models/demo

# Scan with explanation
python -m xai_pe scan suspicious.exe --model ./models/demo --explain

# Scan a directory
python -m xai_pe scan ./samples/ --model ./models/demo --output results.json
```

### Launch Web UI

```bash
python app.py
# Open http://localhost:5000
```

![XAI-PE welcome screen](docs/screenshot-welcome.png)

---

## 📊 Sample Output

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

---

## 🏗️ Project Structure

```
xai-pe-analyzer/
├── src/xai_pe/
│   ├── analyzer.py          # Main unified interface
│   ├── cli.py               # Command-line interface
│   ├── features/
│   │   ├── extractor.py     # PE feature extraction (pefile)
│   │   └── vectorizer.py    # Convert to 412-feature vectors
│   ├── model/
│   │   ├── trainer.py       # XGBoost/LightGBM classifier
│   │   └── config.py        # Training configuration
│   ├── explainer/
│   │   ├── shap_explainer.py # SHAP TreeExplainer
│   │   └── visualization.py  # Plots & HTML reports
│   └── data/
│       ├── ember_loader.py  # EMBER dataset loader
│       └── sample_generator.py # Synthetic data
├── web/
│   ├── templates/index.html # Web UI template
│   └── static/              # CSS & JavaScript
├── tests/                   # Unit tests
├── app.py                   # Flask web server
├── requirements.txt
├── setup.py
└── README.md
```

---

## � Feature Categories

| Category | Count | Description |
|----------|-------|-------------|
| **General** | 9 | File size, virtual size, debug info, TLS, signatures |
| **Header** | 35 | PE header fields, timestamps, characteristics |
| **Sections** | 100 | 10 sections × 10 features (entropy, size, permissions) |
| **Imports** | 3 | Import count, DLLs, suspicious APIs |
| **Exports** | 1 | Exported function count |
| **Histogram** | 256 | Byte frequency distribution |
| **Entropy** | 4 | Mean, min, max, std entropy |
| **Strings** | 4 | String count, length, URLs, IPs |

---

## 🔧 CLI Commands

```bash
# Train model
python -m xai_pe train --demo --samples 10000 --output ./models/trained

# Train on EMBER dataset
python -m xai_pe train --data-dir ./ember2018/ --gpu --output ./models/ember

# Scan file
python -m xai_pe scan file.exe --model ./models/trained

# Generate HTML report
python -m xai_pe explain file.exe --model ./models/trained --output report.html

# View feature importance
python -m xai_pe features --model ./models/trained --top 20

# System info
python -m xai_pe info
```

---

## 🌐 Web API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/analyze` | POST | Upload and analyze PE file |
| `/api/scan-path` | POST | Analyze file from local path |
| `/api/model-info` | GET | Get model information |
| `/api/train` | POST | Train new demo model |

---

## 🛠️ Tech Stack

- **Python 3.8+** - Core language
- **XGBoost / LightGBM** - Gradient boosted classifiers
- **SHAP** - Explainable AI (TreeExplainer)
- **pefile** - PE file parsing
- **Flask** - Web API
- **Rich** - Beautiful CLI output

---

## 📚 Training on EMBER Dataset

For production use, train on the full [EMBER dataset](https://github.com/elastic/ember):

```bash
# Download EMBER 2018 (~60GB)
# Extract to ./ember2018/

# Create vectorized features
python -c "import ember; ember.create_vectorized_features('./ember2018/')"

# Train with GPU
python -m xai_pe train --data-dir ./ember2018/ --gpu --output ./models/production
```

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. 

- Do not use for scanning files you don't own
- Demo models use synthetic data - not for production malware detection
- Always use in a controlled environment
- Not a replacement for professional antivirus software

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

---

## 📧 Contact

For questions or issues, please open a GitHub issue.
