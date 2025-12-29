"""
Model Configuration

Configuration settings for XGBoost/LightGBM malware classifier.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class ModelType(Enum):
    """Supported model types."""
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"


@dataclass
class ModelConfig:
    """
    Configuration for the malware classifier model.
    
    Attributes:
        model_type: Type of model (xgboost or lightgbm)
        use_gpu: Whether to use GPU acceleration
        n_estimators: Number of boosting rounds
        max_depth: Maximum tree depth
        learning_rate: Learning rate / eta
        early_stopping_rounds: Early stopping patience
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 for all cores)
    """
    
    model_type: ModelType = ModelType.XGBOOST
    use_gpu: bool = True
    n_estimators: int = 1000
    max_depth: int = 8
    learning_rate: float = 0.1
    min_child_weight: int = 1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    random_state: int = 42
    n_jobs: int = -1
    verbose: bool = True
    
    def get_xgboost_params(self) -> Dict[str, Any]:
        """Get XGBoost-specific parameters."""
        params = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbosity": 1 if self.verbose else 0,
            "objective": "binary:logistic",
            "eval_metric": "auc",
        }
        
        # GPU acceleration - only set tree_method, let XGBoost handle device
        if self.use_gpu:
            params["tree_method"] = "hist"
            params["device"] = "cuda"
        else:
            params["tree_method"] = "hist"
            # Don't set device for CPU - let XGBoost use default
        
        return params
    
    def get_lightgbm_params(self) -> Dict[str, Any]:
        """Get LightGBM-specific parameters."""
        params = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": 1 if self.verbose else -1,
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
        }
        
        # GPU acceleration
        if self.use_gpu:
            params["device"] = "gpu"
        
        return params
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "model_type": self.model_type.value,
            "use_gpu": self.use_gpu,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "early_stopping_rounds": self.early_stopping_rounds,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """Create config from dictionary."""
        if "model_type" in data:
            data["model_type"] = ModelType(data["model_type"])
        return cls(**data)
    
    @classmethod
    def default_xgboost(cls, use_gpu: bool = True) -> "ModelConfig":
        """Create default XGBoost configuration."""
        return cls(model_type=ModelType.XGBOOST, use_gpu=use_gpu)
    
    @classmethod
    def default_lightgbm(cls, use_gpu: bool = True) -> "ModelConfig":
        """Create default LightGBM configuration."""
        return cls(model_type=ModelType.LIGHTGBM, use_gpu=use_gpu)
    
    @classmethod
    def demo_config(cls) -> "ModelConfig":
        """Create lightweight config for demo/testing."""
        return cls(
            model_type=ModelType.XGBOOST,
            use_gpu=False,
            n_estimators=100,
            max_depth=6,
            early_stopping_rounds=10,
            verbose=False,
        )
