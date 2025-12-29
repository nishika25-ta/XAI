"""SHAP-based explainability module."""

from .shap_explainer import MalwareExplainer
from .visualization import ExplanationVisualizer

__all__ = ["MalwareExplainer", "ExplanationVisualizer"]
