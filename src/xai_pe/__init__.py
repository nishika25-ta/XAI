"""
XAI-PE Analyzer: Explainable Malware Detection for Windows PE Files

This package provides tools for:
- Static analysis of PE files
- Machine learning-based malware classification
- Explainable predictions using SHAP
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .analyzer import XAIPEAnalyzer

__all__ = ["XAIPEAnalyzer", "__version__"]
