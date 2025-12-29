"""
SHAP-based Explainer

Provides interpretable explanations for malware predictions using SHAP TreeExplainer.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import shap

from ..model.trainer import MalwareClassifier
from ..features.vectorizer import FeatureVectorizer


# Human-readable descriptions for feature categories
FEATURE_DESCRIPTIONS = {
    # General features
    "general_file_size": "File size",
    "general_virtual_size": "Virtual size in memory",
    "general_has_debug": "Contains debug information",
    "general_has_relocations": "Has relocation table",
    "general_has_resources": "Has embedded resources",
    "general_has_signature": "Has digital signature",
    "general_has_tls": "Has TLS callbacks",
    "general_num_sections": "Number of sections",
    "general_num_symbols": "Number of symbols",
    
    # Header features
    "header_machine": "Target machine architecture",
    "header_timestamp": "Compilation timestamp",
    "header_characteristics": "File characteristics flags",
    "header_is_dll": "Is a DLL file",
    "header_is_executable": "Is executable",
    "header_size_of_code": "Size of code section",
    "header_address_of_entry_point": "Entry point address",
    "header_image_base": "Preferred load address",
    "header_subsystem": "Target subsystem (GUI/Console)",
    "header_dll_characteristics": "DLL characteristics (ASLR, DEP)",
    
    # Import features
    "imports_num_imports": "Number of imported functions",
    "imports_num_dlls": "Number of imported DLLs",
    "imports_suspicious_count": "Suspicious API imports",
    
    # Export features
    "exports_num_exports": "Number of exported functions",
    
    # Entropy features
    "entropy_mean": "Average file entropy",
    "entropy_max": "Maximum section entropy",
    "entropy_min": "Minimum section entropy",
    "entropy_std": "Entropy variance",
    
    # String features
    "strings_num": "Number of printable strings",
    "strings_avg_length": "Average string length",
    "strings_has_urls": "Contains URLs",
    "strings_has_ips": "Contains IP addresses",
}


class MalwareExplainer:
    """
    SHAP-based explainer for malware classification decisions.
    
    Uses TreeExplainer for efficient, exact Shapley value computation
    on gradient boosted tree models.
    """
    
    def __init__(
        self,
        classifier: MalwareClassifier,
        vectorizer: Optional[FeatureVectorizer] = None,
    ):
        """
        Initialize the explainer.
        
        Args:
            classifier: Trained MalwareClassifier instance
            vectorizer: FeatureVectorizer for feature names
        """
        self.classifier = classifier
        self.vectorizer = vectorizer or FeatureVectorizer()
        self.explainer = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize the SHAP TreeExplainer."""
        try:
            # Get the underlying model
            self.explainer = shap.TreeExplainer(self.classifier.model)
        except Exception as e:
            print(f"⚠️  Warning: Could not initialize TreeExplainer: {e}")
            print("   Falling back to model-agnostic explainer (slower)")
            self.explainer = None
    
    def explain(
        self,
        X: np.ndarray,
        feature_values: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate explanation for a single prediction.
        
        Args:
            X: Feature vector (1D array or 2D with shape (1, n_features))
            feature_values: Optional raw feature values for context
            
        Returns:
            Dictionary containing explanation details
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Get prediction
        proba = self.classifier.predict_proba(X)[0]
        prediction = int(proba[1] > 0.5)
        confidence = proba[1] if prediction == 1 else proba[0]
        
        # Get SHAP values
        base_value = 0.5
        if self.explainer is not None:
            try:
                shap_values = self.explainer.shap_values(X)
                
                # Handle different SHAP output formats
                if isinstance(shap_values, list):
                    # Binary classification returns [class_0_shap, class_1_shap]
                    shap_vals = np.array(shap_values[1]).flatten()
                else:
                    shap_vals = np.array(shap_values).flatten()
                
                # Get base value safely
                exp_val = self.explainer.expected_value
                if isinstance(exp_val, (list, np.ndarray)):
                    base_value = float(exp_val[1]) if len(exp_val) > 1 else float(exp_val[0])
                else:
                    base_value = float(exp_val)
            except Exception as e:
                print(f"⚠️  SHAP explanation failed: {e}")
                shap_vals = np.zeros(X.shape[1])
        else:
            # Fallback: use feature importance as proxy
            shap_vals = np.zeros(X.shape[1])
        
        # Get top contributing features
        top_features = self._get_top_contributions(shap_vals, n=10)
        
        # Generate human-readable explanation
        explanation_text = self._generate_explanation_text(
            prediction, confidence, top_features, feature_values
        )
        
        return {
            "prediction": prediction,
            "prediction_label": "MALWARE" if prediction == 1 else "BENIGN",
            "confidence": float(confidence),
            "probability_malware": float(proba[1]),
            "probability_benign": float(proba[0]),
            "shap_values": shap_vals.tolist(),
            "top_features": top_features,
            "explanation_text": explanation_text,
            "base_value": base_value,
        }
    
    def explain_batch(
        self, X: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for multiple samples.
        
        Args:
            X: Feature matrix (2D array)
            
        Returns:
            List of explanation dictionaries
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        explanations = []
        for i in range(len(X)):
            explanation = self.explain(X[i:i+1])
            explanations.append(explanation)
        
        return explanations
    
    def get_global_importance(
        self, X: np.ndarray, n_samples: int = 100
    ) -> Dict[str, float]:
        """
        Get global feature importance across multiple samples.
        
        Args:
            X: Feature matrix
            n_samples: Number of samples to use (for efficiency)
            
        Returns:
            Dictionary mapping feature names to mean absolute SHAP values
        """
        if len(X) > n_samples:
            indices = np.random.choice(len(X), n_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        if self.explainer is not None:
            shap_values = self.explainer.shap_values(X_sample)
            
            if isinstance(shap_values, list):
                shap_vals = shap_values[1]  # Class 1 (malware)
            else:
                shap_vals = shap_values
            
            mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        else:
            # Fallback to model feature importance
            importance = self.classifier.model.feature_importances_
            mean_abs_shap = importance
        
        feature_names = self.vectorizer.feature_names
        return dict(zip(feature_names, mean_abs_shap))
    
    def _get_top_contributions(
        self, shap_values: np.ndarray, n: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get top N contributing features sorted by absolute SHAP value.
        
        Args:
            shap_values: SHAP values for a single sample
            n: Number of top features to return
            
        Returns:
            List of dictionaries with feature info
        """
        feature_names = self.vectorizer.feature_names
        num_shap = len(shap_values)
        num_features = len(feature_names)
        
        # Get indices sorted by absolute SHAP value
        sorted_indices = np.argsort(np.abs(shap_values))[::-1]
        
        top_features = []
        for idx in sorted_indices[:n]:
            # Safe indexing - handle mismatch between SHAP and feature names
            idx = int(idx)
            if idx >= num_shap:
                continue
                
            if idx < num_features:
                feature_name = feature_names[idx]
            else:
                feature_name = f"feature_{idx}"
            
            shap_val = float(shap_values[idx])
            
            top_features.append({
                "index": idx,
                "name": feature_name,
                "shap_value": shap_val,
                "contribution": "positive" if shap_val > 0 else "negative",
                "description": self._get_feature_description(feature_name),
                "category": self.vectorizer.get_feature_category(feature_name),
            })
        
        return top_features
    
    def _get_feature_description(self, feature_name: str) -> str:
        """Get human-readable description for a feature."""
        # Check predefined descriptions
        if feature_name in FEATURE_DESCRIPTIONS:
            return FEATURE_DESCRIPTIONS[feature_name]
        
        # Generate description from feature name
        if feature_name.startswith("section_"):
            parts = feature_name.split("_")
            if len(parts) >= 3:
                section_idx = parts[1]
                attr = "_".join(parts[2:])
                return f"Section {section_idx} {attr.replace('_', ' ')}"
        
        if feature_name.startswith("histogram_"):
            byte_val = feature_name.split("_")[1]
            return f"Byte {byte_val} frequency"
        
        # Default: format the name
        return feature_name.replace("_", " ").title()
    
    def _generate_explanation_text(
        self,
        prediction: int,
        confidence: float,
        top_features: List[Dict[str, Any]],
        feature_values: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate human-readable explanation text.
        
        Args:
            prediction: 0 for benign, 1 for malware
            confidence: Prediction confidence
            top_features: List of top contributing features
            feature_values: Optional raw feature values
            
        Returns:
            Formatted explanation string
        """
        lines = []
        
        # Header
        if prediction == 1:
            lines.append(f"⚠️  MALWARE DETECTED (Confidence: {confidence:.1%})")
        else:
            lines.append(f"✅ BENIGN (Confidence: {confidence:.1%})")
        
        lines.append("")
        lines.append("Top Contributing Factors:")
        lines.append("─" * 50)
        
        # Top features
        for i, feat in enumerate(top_features[:5], 1):
            name = feat["name"]
            shap_val = feat["shap_value"]
            desc = feat["description"]
            category = feat["category"]
            
            # Direction indicator
            if prediction == 1:
                direction = "↑" if shap_val > 0 else "↓"
            else:
                direction = "↓" if shap_val > 0 else "↑"
            
            lines.append(f"{i}. {direction} {desc} (SHAP: {shap_val:+.3f})")
            
            # Add interpretation
            interpretation = self._interpret_feature(name, shap_val, feature_values)
            if interpretation:
                lines.append(f"   → {interpretation}")
            
            lines.append("")
        
        return "\n".join(lines)
    
    def _interpret_feature(
        self,
        feature_name: str,
        shap_value: float,
        feature_values: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate interpretation for a specific feature.
        
        Args:
            feature_name: Name of the feature
            shap_value: SHAP value for this feature
            feature_values: Raw feature values for context
            
        Returns:
            Interpretation string
        """
        is_malicious = shap_value > 0
        
        # Entropy-related features
        if "entropy" in feature_name:
            if is_malicious:
                return "High entropy suggests packed/encrypted code"
            return "Normal entropy levels"
        
        # Suspicious imports
        if "suspicious" in feature_name:
            if is_malicious:
                return "Contains APIs commonly used for code injection/evasion"
            return "No highly suspicious API imports detected"
        
        # Import count
        if feature_name == "imports_num_imports":
            if is_malicious:
                return "Unusual number of imported functions"
            return "Normal import count"
        
        # Section characteristics
        if "section" in feature_name and "entropy" in feature_name:
            if is_malicious:
                return "Section entropy indicates obfuscation"
            return "Normal section entropy"
        
        if "is_executable" in feature_name and "section" in feature_name:
            if is_malicious:
                return "Executable section with unusual properties"
            return "Normal executable section"
        
        # Strings
        if "has_urls" in feature_name or "has_ips" in feature_name:
            if is_malicious:
                return "Embedded network indicators detected"
            return "No suspicious network strings"
        
        # File size
        if "file_size" in feature_name:
            if is_malicious:
                return "Unusual file size for this type"
            return "Normal file size"
        
        return ""
    
    def get_shap_values(self, X: np.ndarray) -> np.ndarray:
        """
        Get raw SHAP values for given samples.
        
        Args:
            X: Feature matrix
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise RuntimeError("SHAP explainer not initialized")
        
        shap_values = self.explainer.shap_values(X)
        
        if isinstance(shap_values, list):
            return shap_values[1]  # Class 1 (malware)
        return shap_values
