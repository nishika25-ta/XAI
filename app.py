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
CORS(app)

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


@app.route("/")
def index():
    """Serve the main UI."""
    return render_template("index.html")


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
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)
        
        # Analyze
        xai = get_analyzer()
        result = xai.analyze(filepath, explain=True)
        
        # Clean up
        os.remove(filepath)
        
        # Format response
        response = {
            "success": True,
            "filename": filename,
            "prediction": result["prediction_label"],
            "confidence": round(result["confidence"] * 100, 2),
            "probability_malware": round(result["probability_malware"] * 100, 2),
            "probability_benign": round(result["probability_benign"] * 100, 2),
            "hashes": result.get("hashes", {}),
        }
        
        # Add explanation if available
        if "explanation" in result:
            response["explanation"] = {
                "top_features": result["explanation"]["top_features"][:10],
                "text": result["explanation"]["explanation_text"],
            }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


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
        
        response = {
            "success": True,
            "filename": os.path.basename(filepath),
            "path": filepath,
            "prediction": result["prediction_label"],
            "confidence": round(result["confidence"] * 100, 2),
            "probability_malware": round(result["probability_malware"] * 100, 2),
            "probability_benign": round(result["probability_benign"] * 100, 2),
            "hashes": result.get("hashes", {}),
        }
        
        if "explanation" in result:
            response["explanation"] = {
                "top_features": result["explanation"]["top_features"][:10],
                "text": result["explanation"]["explanation_text"],
            }
        
        return jsonify(response)
        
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
                {"name": name, "importance": round(imp, 4)}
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
    
    app.run(host="0.0.0.0", port=5000, debug=True)
