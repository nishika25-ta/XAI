"""
Visualization Utilities

Generate SHAP plots and explanation visualizations.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ExplanationVisualizer:
    """
    Generate visualizations for malware explanations.
    
    Creates SHAP summary plots, force plots, and feature importance charts.
    """
    
    def __init__(self, feature_names: Optional[List[str]] = None):
        """
        Initialize the visualizer.
        
        Args:
            feature_names: List of feature names for labeling
        """
        self.feature_names = feature_names
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def plot_summary(
        self,
        shap_values: np.ndarray,
        X: np.ndarray,
        output_path: Optional[str] = None,
        max_display: int = 20,
        figsize: Tuple = (12, 8),
    ) -> Optional[str]:
        """
        Create SHAP summary plot.
        
        Args:
            shap_values: SHAP values array
            X: Feature matrix
            output_path: Path to save the plot
            max_display: Maximum features to display
            figsize: Figure size
            
        Returns:
            Output path if saved, None otherwise
        """
        if not SHAP_AVAILABLE:
            print("⚠️  SHAP not available. Cannot create summary plot.")
            return None
        
        plt.figure(figsize=figsize)
        
        shap.summary_plot(
            shap_values,
            X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        
        plt.title("SHAP Feature Importance Summary", fontsize=14, fontweight="bold")
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path
        
        plt.show()
        return None
    
    def plot_bar_importance(
        self,
        shap_values: np.ndarray,
        output_path: Optional[str] = None,
        max_display: int = 20,
        figsize: Tuple = (10, 8),
    ) -> Optional[str]:
        """
        Create bar plot of mean absolute SHAP values.
        
        Args:
            shap_values: SHAP values array
            output_path: Path to save the plot
            max_display: Maximum features to display
            figsize: Figure size
            
        Returns:
            Output path if saved, None otherwise
        """
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
        # Get top features
        sorted_idx = np.argsort(mean_abs_shap)[::-1][:max_display]
        
        if self.feature_names:
            names = [self.feature_names[i] for i in sorted_idx]
        else:
            names = [f"feature_{i}" for i in sorted_idx]
        
        values = mean_abs_shap[sorted_idx]
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(values)))
        bars = ax.barh(range(len(values)), values, color=colors)
        
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title("Feature Importance (Global)", fontsize=14, fontweight="bold")
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}",
                va="center",
                fontsize=9,
            )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path
        
        plt.show()
        return None
    
    def plot_waterfall(
        self,
        shap_values: np.ndarray,
        base_value: float,
        output_path: Optional[str] = None,
        max_display: int = 15,
        figsize: Tuple = (12, 8),
    ) -> Optional[str]:
        """
        Create waterfall plot for a single prediction.
        
        Args:
            shap_values: SHAP values for a single sample (1D)
            base_value: Expected value (base prediction)
            output_path: Path to save the plot
            max_display: Maximum features to display
            figsize: Figure size
            
        Returns:
            Output path if saved, None otherwise
        """
        if not SHAP_AVAILABLE:
            print("⚠️  SHAP not available. Cannot create waterfall plot.")
            return None
        
        # Create Explanation object
        explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            feature_names=self.feature_names,
        )
        
        plt.figure(figsize=figsize)
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        plt.title("Prediction Breakdown", fontsize=14, fontweight="bold")
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path
        
        plt.show()
        return None
    
    def plot_force(
        self,
        shap_values: np.ndarray,
        base_value: float,
        features: np.ndarray,
        output_path: Optional[str] = None,
        figsize: Tuple = (20, 3),
    ) -> Optional[str]:
        """
        Create force plot for a single prediction.
        
        Args:
            shap_values: SHAP values for a single sample (1D)
            base_value: Expected value
            features: Feature values for the sample
            output_path: Path to save the plot
            figsize: Figure size
            
        Returns:
            Output path if saved, None otherwise
        """
        if not SHAP_AVAILABLE:
            print("⚠️  SHAP not available. Cannot create force plot.")
            return None
        
        # Create static force plot
        force_plot = shap.force_plot(
            base_value,
            shap_values,
            features,
            feature_names=self.feature_names,
            matplotlib=True,
            show=False,
            figsize=figsize,
        )
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path
        
        plt.show()
        return None
    
    def create_html_report(
        self,
        explanation: Dict[str, Any],
        output_path: str,
        include_plots: bool = True,
        shap_values: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
    ) -> str:
        """
        Create an HTML report with explanation and visualizations.
        
        Args:
            explanation: Explanation dictionary from MalwareExplainer
            output_path: Path to save the HTML file
            include_plots: Whether to include embedded plots
            shap_values: SHAP values for plot generation
            X: Features for plot generation
            
        Returns:
            Path to saved HTML file
        """
        output_path = Path(output_path)
        
        # Generate plot images if requested
        plot_paths = {}
        if include_plots and shap_values is not None:
            plots_dir = output_path.parent / "plots"
            plots_dir.mkdir(exist_ok=True)
            
            # Bar plot
            bar_path = plots_dir / "importance_bar.png"
            if shap_values.ndim == 1:
                shap_values_2d = shap_values.reshape(1, -1)
            else:
                shap_values_2d = shap_values
            self.plot_bar_importance(shap_values_2d, str(bar_path))
            plot_paths["bar"] = bar_path.name
            
            # Waterfall plot
            if shap_values.ndim == 1:
                waterfall_path = plots_dir / "waterfall.png"
                self.plot_waterfall(
                    shap_values,
                    explanation.get("base_value", 0.5),
                    str(waterfall_path)
                )
                plot_paths["waterfall"] = waterfall_path.name
        
        # Build HTML
        is_malware = explanation["prediction"] == 1
        confidence = explanation["confidence"]
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>XAI-PE Analysis Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #e4e4e4;
            padding: 2rem;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
        }}
        .header {{
            text-align: center;
            margin-bottom: 2rem;
        }}
        .header h1 {{
            font-size: 2.5rem;
            color: #00d9ff;
            margin-bottom: 0.5rem;
        }}
        .header p {{
            color: #888;
        }}
        .card {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .verdict {{
            text-align: center;
            padding: 2rem;
        }}
        .verdict.malware {{
            border-top: 4px solid #ff4757;
        }}
        .verdict.benign {{
            border-top: 4px solid #2ed573;
        }}
        .verdict-icon {{
            font-size: 4rem;
            margin-bottom: 1rem;
        }}
        .verdict-label {{
            font-size: 2rem;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }}
        .verdict.malware .verdict-label {{
            color: #ff4757;
        }}
        .verdict.benign .verdict-label {{
            color: #2ed573;
        }}
        .confidence {{
            font-size: 1.2rem;
            color: #888;
        }}
        .confidence-bar {{
            width: 200px;
            height: 8px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
            margin: 1rem auto;
            overflow: hidden;
        }}
        .confidence-fill {{
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }}
        .verdict.malware .confidence-fill {{
            background: linear-gradient(90deg, #ff4757, #ff6b81);
        }}
        .verdict.benign .confidence-fill {{
            background: linear-gradient(90deg, #2ed573, #7bed9f);
        }}
        h2 {{
            color: #00d9ff;
            margin-bottom: 1rem;
            font-size: 1.3rem;
        }}
        .feature-list {{
            list-style: none;
        }}
        .feature-item {{
            display: flex;
            align-items: center;
            padding: 0.75rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        .feature-item:last-child {{
            border-bottom: none;
        }}
        .feature-rank {{
            width: 30px;
            height: 30px;
            background: rgba(0, 217, 255, 0.2);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-right: 1rem;
            font-weight: bold;
            color: #00d9ff;
        }}
        .feature-info {{
            flex: 1;
        }}
        .feature-name {{
            font-weight: 500;
            margin-bottom: 0.25rem;
        }}
        .feature-description {{
            font-size: 0.85rem;
            color: #888;
        }}
        .shap-value {{
            padding: 0.25rem 0.75rem;
            border-radius: 20px;
            font-weight: 500;
            font-size: 0.9rem;
        }}
        .shap-positive {{
            background: rgba(255, 71, 87, 0.2);
            color: #ff4757;
        }}
        .shap-negative {{
            background: rgba(46, 213, 115, 0.2);
            color: #2ed573;
        }}
        .plot-container {{
            text-align: center;
            margin-top: 1rem;
        }}
        .plot-container img {{
            max-width: 100%;
            border-radius: 8px;
        }}
        .footer {{
            text-align: center;
            margin-top: 2rem;
            color: #666;
            font-size: 0.9rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔬 XAI-PE Analyzer</h1>
            <p>Explainable Malware Detection Report</p>
        </div>
        
        <div class="card verdict {'malware' if is_malware else 'benign'}">
            <div class="verdict-icon">{'⚠️' if is_malware else '✅'}</div>
            <div class="verdict-label">{explanation['prediction_label']}</div>
            <div class="confidence">
                Confidence: {confidence:.1%}
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence * 100}%"></div>
            </div>
        </div>
        
        <div class="card">
            <h2>🔍 Top Contributing Features</h2>
            <ul class="feature-list">
"""
        
        # Add top features
        for i, feat in enumerate(explanation["top_features"][:10], 1):
            shap_val = feat["shap_value"]
            shap_class = "shap-positive" if shap_val > 0 else "shap-negative"
            
            html += f"""
                <li class="feature-item">
                    <div class="feature-rank">{i}</div>
                    <div class="feature-info">
                        <div class="feature-name">{feat['description']}</div>
                        <div class="feature-description">{feat['category']} • {feat['name']}</div>
                    </div>
                    <span class="shap-value {shap_class}">{shap_val:+.3f}</span>
                </li>
"""
        
        html += """
            </ul>
        </div>
"""
        
        # Add plots if available
        if plot_paths:
            html += """
        <div class="card">
            <h2>📊 SHAP Analysis</h2>
"""
            if "waterfall" in plot_paths:
                html += f"""
            <div class="plot-container">
                <img src="plots/{plot_paths['waterfall']}" alt="Waterfall Plot">
            </div>
"""
            if "bar" in plot_paths:
                html += f"""
            <div class="plot-container">
                <img src="plots/{plot_paths['bar']}" alt="Feature Importance">
            </div>
"""
            html += """
        </div>
"""
        
        html += f"""
        <div class="footer">
            <p>Generated by XAI-PE Analyzer</p>
            <p>Probabilities: Malware {explanation['probability_malware']:.1%} | Benign {explanation['probability_benign']:.1%}</p>
        </div>
    </div>
</body>
</html>
"""
        
        # Save HTML
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        
        return str(output_path)


# Type alias for Tuple (for older Python versions)
from typing import Tuple
