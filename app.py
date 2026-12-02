"""
XAI-PE Web API

Flask-based REST API for the XAI-PE Analyzer.
"""

import os
import sys
import json
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from xai_pe.analyzer import XAIPEAnalyzer
from xai_pe.model.config import ModelConfig

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
# Only the app's own page may call the API, not other websites open in the browser.
CORS(app, origins=["http://localhost:5000", "http://127.0.0.1:5000"])

# Configuration
UPLOAD_FOLDER = tempfile.mkdtemp()
ALLOWED_EXTENSIONS = {"exe", "dll", "sys", "scr", "ocx"}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Global analyzer instance
analyzer = None


def get_analyzer():
    """Get or initialize the analyzer."""
    global analyzer
    if analyzer is None:
        model_path = Path("models/demo")
        if model_path.exists():
            print("Loading model from models/demo...")
            analyzer = XAIPEAnalyzer(model_path=str(model_path))
        else:
            print("No model found. Training demo model...")
            analyzer = XAIPEAnalyzer()
            analyzer.train_demo(n_samples=2000)
            analyzer.save_model("models/demo")
    return analyzer


def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


MACHINES = {0x14C: "x86", 0x8664: "x64", 0x1C0: "ARM", 0x1C4: "ARM Thumb-2", 0xAA64: "ARM64"}
SUBSYSTEMS = {1: "Native", 2: "Windows GUI", 3: "Windows console", 9: "Windows CE", 10: "EFI application"}
MAX_TOP_FEATURES = 10


def describe_pe(xai, filepath):
    """Summarise the PE structure for the report; None if it cannot be parsed."""
    try:
        raw = xai.extractor.extract_features(filepath)
    except Exception as exc:  # the verdict still stands without the details
        app.logger.warning("PE details unavailable for %s: %s", filepath, exc)
        return None

    general = raw.get("general", {})
    header = raw.get("header", {})
    imports = raw.get("imports", {})
    machine = header.get("machine")
    return {
        "size": general.get("file_size"),
        "kind": "DLL" if header.get("is_dll") else "Executable",
        "machine": MACHINES.get(machine, hex(machine) if machine else None),
        "subsystem": SUBSYSTEMS.get(header.get("subsystem"), header.get("subsystem")),
        "compiled": header.get("timestamp") or None,
        "signed": bool(general.get("has_signature")),
        "has_debug": bool(general.get("has_debug")),
        "has_tls": bool(general.get("has_tls")),
        "sections": [
            {
                "name": s.get("name") or "(unnamed)",
                "raw_size": s.get("raw_size"),
                "virtual_size": s.get("virtual_size"),
                "entropy": round(float(s.get("entropy", 0)), 3),
                "read": bool(s.get("is_readable")),
                "write": bool(s.get("is_writable")),
                "execute": bool(s.get("is_executable")),
            }
            for s in raw.get("sections", [])
        ],
        "imports": {
            "dll_count": imports.get("num_dlls", 0),
            "function_count": imports.get("num_imports", 0),
            "dlls": list(imports.get("dll_names", []))[:60],
            "suspicious": list(imports.get("suspicious_imports", [])),
        },
    }


def build_response(xai, result, filepath, filename, path=None):
    """Shape an analyzer result into the JSON both scan routes return."""
    response = {
        "success": True,
        "filename": filename,
        "prediction": result["prediction_label"],
        "confidence": round(result["confidence"] * 100, 2),
        "probability_malware": round(result["probability_malware"] * 100, 2),
        "probability_benign": round(result["probability_benign"] * 100, 2),
        "hashes": result.get("hashes", {}),
        "pe": describe_pe(xai, filepath),
    }
    if path:
        response["path"] = path
    if "explanation" in result:
        response["explanation"] = {
            "top_features": result["explanation"]["top_features"][:MAX_TOP_FEATURES],
            "text": result["explanation"]["explanation_text"],
        }
    return response


@app.route("/")
def index():
    """Serve the main UI."""
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    """Serve the logo mark as the browser icon."""
    return send_from_directory(Path(app.static_folder) / "img", "favicon.ico", mimetype="image/vnd.microsoft.icon")


@app.route("/api/analyze", methods=["POST"])
def analyze_file():
    """Analyze an uploaded PE file."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400
    
    filename = secure_filename(file.filename) or "upload.exe"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    try:
        file.save(filepath)
        
        # Analyze
        xai = get_analyzer()
        result = xai.analyze(filepath, explain=True)
        return jsonify(build_response(xai, result, filepath, filename))

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/api/scan-path", methods=["POST"])
def scan_path():
    """Analyze a PE file from a local path."""
    data = request.get_json()
    if not data or "path" not in data:
        return jsonify({"error": "No path provided"}), 400
    
    filepath = data["path"]
    if not os.path.exists(filepath):
        return jsonify({"error": f"File not found: {filepath}"}), 404
    
    try:
        xai = get_analyzer()
        result = xai.analyze(filepath, explain=True)
        return jsonify(build_response(xai, result, filepath, os.path.basename(filepath), path=filepath))
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Get information about the loaded model."""
    try:
        xai = get_analyzer()
        
        top_features = xai.get_feature_importance(20)
        
        return jsonify({
            "success": True,
            "model_loaded": xai.classifier.is_fitted,
            "top_features": [
                {"name": name, "importance": round(float(imp), 4)}
                for name, imp in top_features
            ],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/train", methods=["POST"])
def train_model():
    """Train a new demo model."""
    data = request.get_json() or {}
    n_samples = data.get("n_samples", 3000)
    
    try:
        global analyzer
        analyzer = XAIPEAnalyzer()
        metrics = analyzer.train_demo(n_samples=n_samples)
        analyzer.save_model("models/demo")
        
        return jsonify({
            "success": True,
            "metrics": {
                "train_auc": round(metrics["train"]["train_auc"], 4),
                "test_auc": round(metrics["test"]["auc"], 4),
                "test_accuracy": round(metrics["test"]["accuracy"], 4),
                "test_f1": round(metrics["test"]["f1"], 4),
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 50)
    print(" XAI-PE Analyzer Web UI")
    print("=" * 50)
    print("\nStarting server...")
    
    # Pre-load model
    get_analyzer()
    
    print("\n🌐 Open http://localhost:5000 in your browser")
    print("=" * 50)
    
    # This machine only: the API scans any path it is given, so it must not be reachable
    # from the network, and Flask's debug mode must never be.
    app.run(host="127.0.0.1", port=5000, debug=False)
