"""Tests for feature extraction module."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from xai_pe.features.extractor import PEFeatureExtractor, SUSPICIOUS_APIS
from xai_pe.features.vectorizer import FeatureVectorizer


class TestPEFeatureExtractor:
    """Tests for PEFeatureExtractor class."""
    
    @pytest.fixture
    def extractor(self):
        """Create extractor instance."""
        return PEFeatureExtractor()
    
    def test_init(self, extractor):
        """Test extractor initialization."""
        assert extractor is not None
        assert len(extractor.feature_names) > 0
    
    def test_suspicious_apis_defined(self):
        """Test that suspicious APIs are defined."""
        assert len(SUSPICIOUS_APIS) > 0
        assert "VirtualAlloc" in SUSPICIOUS_APIS
        assert "CreateRemoteThread" in SUSPICIOUS_APIS
    
    def test_extract_features_nonexistent_file(self, extractor):
        """Test handling of nonexistent file."""
        with pytest.raises(FileNotFoundError):
            extractor.extract_features("nonexistent_file.exe")
    
    def test_extract_features_invalid_pe(self, extractor):
        """Test handling of non-PE file."""
        # Create a temporary non-PE file
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
            f.write(b"This is not a PE file")
            temp_path = f.name
        
        try:
            with pytest.raises(Exception):  # pefile.PEFormatError
                extractor.extract_features(temp_path)
        finally:
            os.unlink(temp_path)
    
    @pytest.mark.skipif(
        not Path("C:/Windows/System32/notepad.exe").exists(),
        reason="Windows notepad not available"
    )
    def test_extract_features_real_pe(self, extractor):
        """Test extraction from a real PE file (Windows notepad)."""
        features = extractor.extract_features("C:/Windows/System32/notepad.exe")
        
        # Check all feature categories exist
        assert "general" in features
        assert "header" in features
        assert "sections" in features
        assert "imports" in features
        assert "exports" in features
        assert "byte_histogram" in features
        assert "byte_entropy" in features
        assert "strings" in features
        assert "hashes" in features
        
        # Check general features
        assert features["general"]["file_size"] > 0
        assert features["general"]["num_sections"] > 0
        
        # Check header features
        assert "machine" in features["header"]
        assert "timestamp" in features["header"]
        
        # Check sections
        assert len(features["sections"]) > 0
        for section in features["sections"]:
            assert "name" in section
            assert "entropy" in section
        
        # Check imports
        assert features["imports"]["num_imports"] > 0
        assert features["imports"]["num_dlls"] > 0
        
        # Check histogram
        assert len(features["byte_histogram"]) == 256
        
        # Check hashes
        assert len(features["hashes"]["md5"]) == 32
        assert len(features["hashes"]["sha256"]) == 64


class TestFeatureVectorizer:
    """Tests for FeatureVectorizer class."""
    
    @pytest.fixture
    def vectorizer(self):
        """Create vectorizer instance."""
        return FeatureVectorizer()
    
    def test_init(self, vectorizer):
        """Test vectorizer initialization."""
        assert vectorizer is not None
        assert vectorizer.num_features > 0
        assert len(vectorizer.feature_names) == vectorizer.num_features
    
    def test_feature_names_unique(self, vectorizer):
        """Test that all feature names are unique."""
        assert len(vectorizer.feature_names) == len(set(vectorizer.feature_names))
    
    def test_vectorize_empty_features(self, vectorizer):
        """Test vectorization of empty features."""
        vector = vectorizer.vectorize({})
        
        assert isinstance(vector, np.ndarray)
        assert vector.dtype == np.float32
        assert len(vector) == vectorizer.num_features
    
    def test_vectorize_partial_features(self, vectorizer):
        """Test vectorization with partial features."""
        features = {
            "general": {
                "file_size": 1024,
                "virtual_size": 2048,
            },
            "imports": {
                "num_imports": 50,
                "num_dlls": 10,
            }
        }
        
        vector = vectorizer.vectorize(features)
        
        assert len(vector) == vectorizer.num_features
        assert vector[0] == 1024  # file_size
        assert vector[1] == 2048  # virtual_size
    
    def test_get_feature_name(self, vectorizer):
        """Test getting feature name by index."""
        name = vectorizer.get_feature_name(0)
        assert name == "general_file_size"
        
        name = vectorizer.get_feature_name(-1)
        assert name.startswith("unknown")
    
    def test_get_feature_category(self, vectorizer):
        """Test getting feature category."""
        assert vectorizer.get_feature_category("general_file_size") == "General"
        assert vectorizer.get_feature_category("header_machine") == "Header"
        assert vectorizer.get_feature_category("section_0_entropy") == "Section"
        assert vectorizer.get_feature_category("imports_num_imports") == "Imports"
        assert vectorizer.get_feature_category("histogram_128") == "Byte Histogram"
        assert vectorizer.get_feature_category("entropy_mean") == "Entropy"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
