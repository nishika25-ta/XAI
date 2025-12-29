"""Tests for model training module."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from xai_pe.model.trainer import MalwareClassifier
from xai_pe.model.config import ModelConfig, ModelType
from xai_pe.data.sample_generator import SampleDataGenerator


class TestModelConfig:
    """Tests for ModelConfig class."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = ModelConfig()
        
        assert config.model_type == ModelType.XGBOOST
        assert config.n_estimators > 0
        assert config.max_depth > 0
    
    def test_xgboost_params(self):
        """Test XGBoost parameter generation."""
        config = ModelConfig.default_xgboost(use_gpu=False)
        params = config.get_xgboost_params()
        
        assert "n_estimators" in params
        assert "max_depth" in params
        assert "objective" in params
        assert params["tree_method"] == "hist"
    
    def test_lightgbm_params(self):
        """Test LightGBM parameter generation."""
        config = ModelConfig.default_lightgbm(use_gpu=False)
        params = config.get_lightgbm_params()
        
        assert "n_estimators" in params
        assert "boosting_type" in params
    
    def test_demo_config(self):
        """Test demo configuration."""
        config = ModelConfig.demo_config()
        
        assert config.n_estimators < 200  # Smaller for demo
        assert config.use_gpu == False
    
    def test_to_from_dict(self):
        """Test serialization and deserialization."""
        config = ModelConfig(n_estimators=500, max_depth=10)
        
        data = config.to_dict()
        restored = ModelConfig.from_dict(data)
        
        assert restored.n_estimators == 500
        assert restored.max_depth == 10


class TestMalwareClassifier:
    """Tests for MalwareClassifier class."""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample training data."""
        generator = SampleDataGenerator(random_state=42)
        X_train, X_test, y_train, y_test = generator.generate_train_test(
            n_samples=500,
            test_size=0.2
        )
        return X_train, X_test, y_train, y_test
    
    @pytest.fixture
    def trained_classifier(self, sample_data):
        """Create and train a classifier."""
        X_train, X_test, y_train, y_test = sample_data
        
        config = ModelConfig.demo_config()
        classifier = MalwareClassifier(config)
        classifier.fit(X_train, y_train)
        
        return classifier
    
    def test_init(self):
        """Test classifier initialization."""
        config = ModelConfig.demo_config()
        classifier = MalwareClassifier(config)
        
        assert classifier is not None
        assert classifier.is_fitted == False
    
    def test_fit(self, sample_data):
        """Test model training."""
        X_train, X_test, y_train, y_test = sample_data
        
        config = ModelConfig.demo_config()
        classifier = MalwareClassifier(config)
        
        metrics = classifier.fit(X_train, y_train)
        
        assert classifier.is_fitted == True
        assert "train_accuracy" in metrics
        assert "train_auc" in metrics
        assert metrics["train_accuracy"] > 0.5
    
    def test_fit_with_validation(self, sample_data):
        """Test training with validation set."""
        X_train, X_test, y_train, y_test = sample_data
        
        config = ModelConfig.demo_config()
        classifier = MalwareClassifier(config)
        
        metrics = classifier.fit(X_train, y_train, X_test, y_test)
        
        assert "val_accuracy" in metrics
        assert "val_auc" in metrics
    
    def test_predict(self, trained_classifier, sample_data):
        """Test prediction."""
        X_train, X_test, y_train, y_test = sample_data
        
        predictions = trained_classifier.predict(X_test)
        
        assert len(predictions) == len(y_test)
        assert set(predictions).issubset({0, 1})
    
    def test_predict_proba(self, trained_classifier, sample_data):
        """Test probability prediction."""
        X_train, X_test, y_train, y_test = sample_data
        
        probas = trained_classifier.predict_proba(X_test)
        
        assert probas.shape == (len(y_test), 2)
        assert np.allclose(probas.sum(axis=1), 1.0)
    
    def test_evaluate(self, trained_classifier, sample_data):
        """Test evaluation."""
        X_train, X_test, y_train, y_test = sample_data
        
        metrics = trained_classifier.evaluate(X_test, y_test)
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "auc" in metrics
        assert "confusion_matrix" in metrics
    
    def test_feature_importance(self, trained_classifier):
        """Test feature importance."""
        importance = trained_classifier.get_feature_importance()
        
        assert len(importance) > 0
        assert all(v >= 0 for v in importance.values())
    
    def test_top_features(self, trained_classifier):
        """Test getting top features."""
        top = trained_classifier.get_top_features(n=10)
        
        assert len(top) == 10
        # Check sorted by importance
        importances = [v for _, v in top]
        assert importances == sorted(importances, reverse=True)
    
    def test_save_load(self, trained_classifier):
        """Test model persistence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "model")
            
            # Save
            trained_classifier.save(save_path)
            
            assert os.path.exists(os.path.join(save_path, "model.pkl"))
            assert os.path.exists(os.path.join(save_path, "config.json"))
            
            # Load
            loaded = MalwareClassifier.load(save_path)
            
            assert loaded.is_fitted == True
    
    def test_predict_not_fitted(self):
        """Test error when predicting without training."""
        classifier = MalwareClassifier(ModelConfig.demo_config())
        
        with pytest.raises(RuntimeError):
            classifier.predict(np.random.randn(10, 100))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
