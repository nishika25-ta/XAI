"""Tests for SHAP explainability module."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from xai_pe.model.trainer import MalwareClassifier
from xai_pe.model.config import ModelConfig
from xai_pe.features.vectorizer import FeatureVectorizer
from xai_pe.explainer.shap_explainer import MalwareExplainer, FEATURE_DESCRIPTIONS
from xai_pe.data.sample_generator import SampleDataGenerator


class TestMalwareExplainer:
    """Tests for MalwareExplainer class."""
    
    @pytest.fixture
    def trained_system(self):
        """Create trained classifier and explainer."""
        # Generate data
        generator = SampleDataGenerator(random_state=42)
        X_train, X_test, y_train, y_test = generator.generate_train_test(
            n_samples=500,
            test_size=0.2
        )
        
        # Train classifier
        config = ModelConfig.demo_config()
        classifier = MalwareClassifier(config)
        classifier.fit(X_train, y_train, feature_names=generator.get_feature_names())
        
        # Create explainer
        vectorizer = FeatureVectorizer()
        explainer = MalwareExplainer(classifier, vectorizer)
        
        return classifier, explainer, X_test, y_test
    
    def test_feature_descriptions_defined(self):
        """Test that feature descriptions are defined."""
        assert len(FEATURE_DESCRIPTIONS) > 0
        assert "general_file_size" in FEATURE_DESCRIPTIONS
    
    def test_init(self, trained_system):
        """Test explainer initialization."""
        classifier, explainer, X_test, y_test = trained_system
        
        assert explainer is not None
        assert explainer.classifier is not None
        assert explainer.vectorizer is not None
    
    def test_explain_single(self, trained_system):
        """Test explanation for single sample."""
        classifier, explainer, X_test, y_test = trained_system
        
        # Explain first sample
        explanation = explainer.explain(X_test[0])
        
        assert "prediction" in explanation
        assert "prediction_label" in explanation
        assert "confidence" in explanation
        assert "probability_malware" in explanation
        assert "probability_benign" in explanation
        assert "shap_values" in explanation
        assert "top_features" in explanation
        assert "explanation_text" in explanation
        
        # Check prediction label
        assert explanation["prediction_label"] in ["MALWARE", "BENIGN"]
        
        # Check probabilities sum to 1
        total_prob = explanation["probability_malware"] + explanation["probability_benign"]
        assert abs(total_prob - 1.0) < 0.01
        
        # Check top features structure
        assert len(explanation["top_features"]) > 0
        for feat in explanation["top_features"]:
            assert "name" in feat
            assert "shap_value" in feat
            assert "contribution" in feat
    
    def test_explain_2d_input(self, trained_system):
        """Test explanation with 2D input array."""
        classifier, explainer, X_test, y_test = trained_system
        
        # Explain with 2D array (1 sample)
        explanation = explainer.explain(X_test[0:1])
        
        assert "prediction" in explanation
        assert len(explanation["shap_values"]) > 0
    
    def test_explain_batch(self, trained_system):
        """Test batch explanations."""
        classifier, explainer, X_test, y_test = trained_system
        
        # Explain multiple samples
        explanations = explainer.explain_batch(X_test[:5])
        
        assert len(explanations) == 5
        for exp in explanations:
            assert "prediction" in exp
            assert "shap_values" in exp
    
    def test_explanation_text_format(self, trained_system):
        """Test that explanation text is properly formatted."""
        classifier, explainer, X_test, y_test = trained_system
        
        explanation = explainer.explain(X_test[0])
        text = explanation["explanation_text"]
        
        # Should contain verdict
        assert ("MALWARE" in text) or ("BENIGN" in text)
        
        # Should contain contributing factors
        assert "Contributing Factors" in text
    
    def test_global_importance(self, trained_system):
        """Test global feature importance."""
        classifier, explainer, X_test, y_test = trained_system
        
        importance = explainer.get_global_importance(X_test, n_samples=50)
        
        assert len(importance) > 0
        assert all(isinstance(k, str) for k in importance.keys())
        assert all(isinstance(v, (int, float)) for v in importance.values())
    
    def test_get_shap_values(self, trained_system):
        """Test raw SHAP value extraction."""
        classifier, explainer, X_test, y_test = trained_system
        
        shap_values = explainer.get_shap_values(X_test[:10])
        
        assert isinstance(shap_values, np.ndarray)
        assert shap_values.shape[0] == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
