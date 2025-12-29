"""
Malware Classifier

XGBoost/LightGBM-based malware classifier with GPU acceleration support.
"""

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import ModelConfig, ModelType


class MalwareClassifier:
    """
    Gradient Boosted Decision Tree classifier for malware detection.
    
    Supports XGBoost and LightGBM with optional GPU acceleration.
    """
    
    def __init__(self, config: Optional[ModelConfig] = None):
        """
        Initialize the classifier.
        
        Args:
            config: Model configuration. Uses default XGBoost config if None.
        """
        self.config = config or ModelConfig.default_xgboost()
        self.model = None
        self.feature_names: Optional[List[str]] = None
        self.is_fitted = False
        self._check_gpu_availability()
    
    def _check_gpu_availability(self):
        """Check if GPU is available and update config if needed."""
        if self.config.use_gpu:
            try:
                if self.config.model_type == ModelType.XGBOOST:
                    import xgboost as xgb
                    # Try to create a small GPU-enabled model
                    try:
                        test_params = {"tree_method": "gpu_hist", "device": "cuda"}
                        xgb.XGBClassifier(**test_params)
                    except Exception:
                        print("⚠️  GPU not available for XGBoost. Falling back to CPU.")
                        self.config.use_gpu = False
                else:
                    import lightgbm as lgb
                    # LightGBM GPU check
                    try:
                        lgb.LGBMClassifier(device="gpu")
                    except Exception:
                        print("⚠️  GPU not available for LightGBM. Falling back to CPU.")
                        self.config.use_gpu = False
            except ImportError:
                print("⚠️  Required library not installed. Falling back to CPU.")
                self.config.use_gpu = False
    
    def _create_model(self):
        """Create the underlying model based on configuration."""
        if self.config.model_type == ModelType.XGBOOST:
            import xgboost as xgb
            params = self.config.get_xgboost_params()
            self.model = xgb.XGBClassifier(**params)
        else:
            import lightgbm as lgb
            params = self.config.get_lightgbm_params()
            self.model = lgb.LGBMClassifier(**params)
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train the classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels (0 for benign, 1 for malware)
            X_val: Validation features for early stopping
            y_val: Validation labels
            feature_names: Optional list of feature names
            
        Returns:
            Dictionary with training metrics
        """
        self._create_model()
        self.feature_names = feature_names
        
        print(f"🚀 Training {self.config.model_type.value} classifier...")
        print(f"   GPU: {'Enabled' if self.config.use_gpu else 'Disabled'}")
        print(f"   Training samples: {len(X_train):,}")
        
        fit_params = {}
        
        if X_val is not None and y_val is not None:
            print(f"   Validation samples: {len(X_val):,}")
            
            if self.config.model_type == ModelType.XGBOOST:
                fit_params["eval_set"] = [(X_val, y_val)]
                fit_params["verbose"] = self.config.verbose
            else:
                fit_params["eval_set"] = [(X_val, y_val)]
                fit_params["callbacks"] = None  # Will use default early stopping
        
        # Train
        self.model.fit(X_train, y_train, **fit_params)
        self.is_fitted = True
        
        # Calculate training metrics
        y_train_pred = self.model.predict(X_train)
        y_train_proba = self.model.predict_proba(X_train)[:, 1]
        
        metrics = {
            "train_accuracy": accuracy_score(y_train, y_train_pred),
            "train_auc": roc_auc_score(y_train, y_train_proba),
            "train_f1": f1_score(y_train, y_train_pred),
        }
        
        if X_val is not None and y_val is not None:
            y_val_pred = self.model.predict(X_val)
            y_val_proba = self.model.predict_proba(X_val)[:, 1]
            metrics.update({
                "val_accuracy": accuracy_score(y_val, y_val_pred),
                "val_auc": roc_auc_score(y_val, y_val_proba),
                "val_f1": f1_score(y_val, y_val_pred),
            })
        
        print(f"\n✅ Training complete!")
        print(f"   Train AUC: {metrics['train_auc']:.4f}")
        if "val_auc" in metrics:
            print(f"   Val AUC: {metrics['val_auc']:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels (0 or 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of shape (n_samples, 2) with probabilities
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self.model.predict_proba(X)
    
    def evaluate(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluate model on test data.
        
        Args:
            X: Test features
            y: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        cm = confusion_matrix(y, y_pred)
        
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred),
            "recall": recall_score(y, y_pred),
            "f1": f1_score(y, y_pred),
            "auc": roc_auc_score(y, y_proba),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(y, y_pred, output_dict=True),
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        
        importance = self.model.feature_importances_
        
        if self.feature_names:
            return dict(zip(self.feature_names, importance))
        else:
            return {f"feature_{i}": v for i, v in enumerate(importance)}
    
    def get_top_features(self, n: int = 20) -> List[Tuple[str, float]]:
        """
        Get top N most important features.
        
        Args:
            n: Number of features to return
            
        Returns:
            List of (feature_name, importance) tuples sorted by importance
        """
        importance = self.get_feature_importance()
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        return sorted_features[:n]
    
    def save(self, path: Union[str, Path]):
        """
        Save model to disk.
        
        Args:
            path: Directory path to save model
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = path / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        
        # Save config
        config_path = path / "config.json"
        with open(config_path, "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        # Save feature names
        if self.feature_names:
            features_path = path / "feature_names.json"
            with open(features_path, "w") as f:
                json.dump(self.feature_names, f)
        
        print(f"✅ Model saved to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "MalwareClassifier":
        """
        Load model from disk.
        
        Args:
            path: Directory path containing saved model
            
        Returns:
            Loaded MalwareClassifier instance
        """
        path = Path(path)
        
        # Load config
        config_path = path / "config.json"
        with open(config_path, "r") as f:
            config_data = json.load(f)
        config = ModelConfig.from_dict(config_data)
        
        # Create classifier
        classifier = cls(config)
        
        # Load model
        model_path = path / "model.pkl"
        with open(model_path, "rb") as f:
            classifier.model = pickle.load(f)
        
        classifier.is_fitted = True
        
        # Load feature names
        features_path = path / "feature_names.json"
        if features_path.exists():
            with open(features_path, "r") as f:
                classifier.feature_names = json.load(f)
        
        print(f"✅ Model loaded from {path}")
        return classifier
    
    def get_booster(self):
        """Get the underlying booster object for SHAP."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        
        if self.config.model_type == ModelType.XGBOOST:
            return self.model.get_booster()
        else:
            return self.model.booster_
