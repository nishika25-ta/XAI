"""
XAI-PE Analyzer

Main unified interface for malware analysis with explainability.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .features.extractor import PEFeatureExtractor
from .features.vectorizer import FeatureVectorizer
from .model.trainer import MalwareClassifier
from .model.config import ModelConfig
from .explainer.shap_explainer import MalwareExplainer
from .explainer.visualization import ExplanationVisualizer
from .data.sample_generator import SampleDataGenerator


class XAIPEAnalyzer:
    """
    Unified interface for explainable malware detection.
    
    Combines feature extraction, classification, and SHAP-based explanations
    into a single, easy-to-use API.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[ModelConfig] = None,
    ):
        """
        Initialize the analyzer.
        
        Args:
            model_path: Path to a saved model. If None, creates untrained model.
            config: Model configuration. Uses default if None.
        """
        self.extractor = PEFeatureExtractor()
        self.vectorizer = FeatureVectorizer()
        self.config = config or ModelConfig.default_xgboost(use_gpu=False)
        
        if model_path:
            self.classifier = MalwareClassifier.load(model_path)
        else:
            self.classifier = MalwareClassifier(self.config)
        
        self.explainer: Optional[MalwareExplainer] = None
        self.visualizer = ExplanationVisualizer(self.vectorizer.feature_names)
    
    def analyze(
        self,
        file_path: str,
        explain: bool = True,
        output_html: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Analyze a PE file for malware with optional explanation.
        
        Args:
            file_path: Path to the PE file
            explain: Whether to generate SHAP explanation
            output_html: Optional path to save HTML report
            
        Returns:
            Dictionary with analysis results
        """
        if not self.classifier.is_fitted:
            raise RuntimeError(
                "Model is not trained. Call train() or train_demo() first."
            )
        
        # Extract features
        raw_features = self.extractor.extract_features(file_path)
        feature_vector = self.vectorizer.vectorize(raw_features)
        
        # Get prediction
        proba = self.classifier.predict_proba(feature_vector.reshape(1, -1))[0]
        prediction = int(proba[1] > 0.5)
        
        result = {
            "file_path": file_path,
            "file_name": os.path.basename(file_path),
            "hashes": raw_features.get("hashes", {}),
            "prediction": prediction,
            "prediction_label": "MALWARE" if prediction == 1 else "BENIGN",
            "confidence": float(proba[1] if prediction == 1 else proba[0]),
            "probability_malware": float(proba[1]),
            "probability_benign": float(proba[0]),
        }
        
        # Add explanation if requested
        if explain:
            if self.explainer is None:
                self.explainer = MalwareExplainer(self.classifier, self.vectorizer)
            
            explanation = self.explainer.explain(
                feature_vector, 
                feature_values=raw_features
            )
            
            result["explanation"] = {
                "top_features": explanation["top_features"],
                "explanation_text": explanation["explanation_text"],
                "shap_values": explanation["shap_values"],
            }
            
            # Generate HTML report if requested
            if output_html:
                self.visualizer.create_html_report(
                    explanation,
                    output_html,
                    include_plots=True,
                    shap_values=np.array(explanation["shap_values"]),
                )
                result["html_report"] = output_html
        
        return result
    
    def analyze_batch(
        self,
        file_paths: List[str],
        explain: bool = False,
        output_json: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Analyze multiple PE files.
        
        Args:
            file_paths: List of file paths
            explain: Whether to generate explanations
            output_json: Optional path to save JSON results
            
        Returns:
            List of analysis results
        """
        results = []
        
        for i, path in enumerate(file_paths, 1):
            print(f"📁 Analyzing {i}/{len(file_paths)}: {os.path.basename(path)}")
            
            try:
                result = self.analyze(path, explain=explain)
                results.append(result)
            except Exception as e:
                results.append({
                    "file_path": path,
                    "error": str(e),
                })
        
        if output_json:
            with open(output_json, "w") as f:
                # Remove shap_values for cleaner JSON
                clean_results = []
                for r in results:
                    r_copy = r.copy()
                    if "explanation" in r_copy:
                        r_copy["explanation"] = {
                            k: v for k, v in r_copy["explanation"].items()
                            if k != "shap_values"
                        }
                    clean_results.append(r_copy)
                json.dump(clean_results, f, indent=2)
            print(f"📄 Results saved to {output_json}")
        
        return results
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train the classifier on provided data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Optional validation features
            y_val: Optional validation labels
            feature_names: Optional feature names
            
        Returns:
            Training metrics
        """
        feature_names = feature_names or self.vectorizer.feature_names
        
        metrics = self.classifier.fit(
            X_train, y_train,
            X_val, y_val,
            feature_names=feature_names
        )
        
        # Initialize explainer with trained model
        self.explainer = MalwareExplainer(self.classifier, self.vectorizer)
        
        return metrics
    
    def train_demo(
        self,
        n_samples: int = 10000,
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Train on synthetic demo data.
        
        Args:
            n_samples: Number of samples to generate
            test_size: Proportion for test set
            
        Returns:
            Training and test metrics
        """
        print("🔧 Generating synthetic training data...")
        generator = SampleDataGenerator()
        
        X_train, X_test, y_train, y_test = generator.generate_train_test(
            n_samples=n_samples,
            test_size=test_size,
        )
        
        feature_names = generator.get_feature_names()
        
        # Train
        train_metrics = self.train(
            X_train, y_train,
            X_val=X_test, y_val=y_test,
            feature_names=feature_names
        )
        
        # Evaluate
        print("\n📊 Evaluating on test set...")
        test_metrics = self.classifier.evaluate(X_test, y_test)
        
        print(f"✅ Test Results:")
        print(f"   Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"   AUC: {test_metrics['auc']:.4f}")
        print(f"   F1: {test_metrics['f1']:.4f}")
        
        return {
            "train": train_metrics,
            "test": test_metrics,
        }
    
    def train_ember(
        self,
        data_dir: str,
        use_gpu: bool = True,
    ) -> Dict[str, Any]:
        """
        Train on EMBER dataset.
        
        Args:
            data_dir: Path to EMBER data directory
            use_gpu: Whether to use GPU acceleration
            
        Returns:
            Training metrics
        """
        from .data.ember_loader import EmberDataLoader
        
        loader = EmberDataLoader(data_dir)
        
        print("📂 Loading EMBER dataset...")
        X_train, y_train = loader.load_vectorized(train=True)
        X_test, y_test = loader.load_vectorized(train=False)
        
        # Filter out unlabeled samples (label == -1)
        train_mask = y_train >= 0
        test_mask = y_test >= 0
        
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]
        
        print(f"   Train samples: {len(y_train):,} (Malware: {np.sum(y_train):,})")
        print(f"   Test samples: {len(y_test):,}")
        
        # Update config for GPU
        self.config.use_gpu = use_gpu
        self.classifier = MalwareClassifier(self.config)
        
        # Train
        train_metrics = self.train(X_train, y_train, X_test, y_test)
        
        # Evaluate
        test_metrics = self.classifier.evaluate(X_test, y_test)
        
        return {
            "train": train_metrics,
            "test": test_metrics,
        }
    
    def save_model(self, path: str):
        """Save the trained model."""
        self.classifier.save(path)
    
    def load_model(self, path: str):
        """Load a trained model."""
        self.classifier = MalwareClassifier.load(path)
        self.explainer = MalwareExplainer(self.classifier, self.vectorizer)
    
    def get_feature_importance(self, n: int = 20) -> List[tuple]:
        """Get top N important features."""
        return self.classifier.get_top_features(n)
    
    def print_report(self, result: Dict[str, Any]):
        """Print a formatted analysis report."""
        try:
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            self._print_rich_report(result)
        except ImportError:
            self._print_simple_report(result)
    
    def _print_rich_report(self, result: Dict[str, Any]):
        """Print report using rich library."""
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        
        console = Console()
        
        # Header
        is_malware = result["prediction"] == 1
        color = "red" if is_malware else "green"
        icon = "⚠️" if is_malware else "✅"
        
        console.print()
        console.print(Panel(
            f"[bold {color}]{icon} {result['prediction_label']}[/]\n"
            f"Confidence: {result['confidence']:.1%}",
            title=f"[bold]Analysis: {result['file_name']}[/]",
            border_style=color,
        ))
        
        # Hashes
        if "hashes" in result:
            console.print("\n[bold]File Hashes:[/]")
            for hash_type, value in result["hashes"].items():
                console.print(f"  {hash_type.upper()}: {value}")
        
        # Explanation
        if "explanation" in result:
            console.print("\n[bold]Top Contributing Features:[/]")
            
            table = Table(show_header=True)
            table.add_column("#", style="dim", width=3)
            table.add_column("Feature", style="cyan")
            table.add_column("Category")
            table.add_column("SHAP", justify="right")
            
            for i, feat in enumerate(result["explanation"]["top_features"][:10], 1):
                shap_val = feat["shap_value"]
                shap_style = "red" if shap_val > 0 else "green"
                table.add_row(
                    str(i),
                    feat["description"],
                    feat["category"],
                    f"[{shap_style}]{shap_val:+.3f}[/]"
                )
            
            console.print(table)
        
        console.print()
    
    def _print_simple_report(self, result: Dict[str, Any]):
        """Print simple text report."""
        print()
        print("=" * 60)
        print(f"File: {result['file_name']}")
        print("=" * 60)
        
        icon = "⚠️" if result["prediction"] == 1 else "✅"
        print(f"\n{icon} {result['prediction_label']} (Confidence: {result['confidence']:.1%})")
        
        if "hashes" in result:
            print("\nFile Hashes:")
            for hash_type, value in result["hashes"].items():
                print(f"  {hash_type.upper()}: {value}")
        
        if "explanation" in result:
            print("\nTop Contributing Features:")
            for i, feat in enumerate(result["explanation"]["top_features"][:5], 1):
                direction = "↑" if feat["shap_value"] > 0 else "↓"
                print(f"  {i}. {direction} {feat['description']} ({feat['shap_value']:+.3f})")
        
        print("=" * 60)
        print()
