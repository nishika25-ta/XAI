"""
Feature Vectorizer

Converts extracted PE features into fixed-size numeric vectors for ML models.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class FeatureVectorizer:
    """
    Converts raw PE features to fixed-size numeric vectors.
    
    The vectorizer produces a consistent feature order aligned with EMBER dataset
    for model compatibility and SHAP interpretability.
    """
    
    # Maximum number of sections to include
    MAX_SECTIONS = 10
    
    # Feature dimensions
    GENERAL_FEATURES = 9
    HEADER_FEATURES = 34
    SECTION_FEATURES_PER_SECTION = 10
    IMPORT_FEATURES = 3
    EXPORT_FEATURES = 1
    HISTOGRAM_FEATURES = 256
    ENTROPY_FEATURES = 4
    STRING_FEATURES = 4
    
    def __init__(self):
        """Initialize the vectorizer with feature names."""
        self.feature_names = self._generate_feature_names()
        self.num_features = len(self.feature_names)
    
    def vectorize(self, features: Dict[str, Any]) -> np.ndarray:
        """
        Convert feature dictionary to numpy array.
        
        Args:
            features: Dictionary from PEFeatureExtractor.extract_features()
            
        Returns:
            1D numpy array of features
        """
        vector = []
        
        # General features
        vector.extend(self._vectorize_general(features.get("general", {})))
        
        # Header features
        vector.extend(self._vectorize_header(features.get("header", {})))
        
        # Section features (padded to MAX_SECTIONS)
        vector.extend(self._vectorize_sections(features.get("sections", [])))
        
        # Import features
        vector.extend(self._vectorize_imports(features.get("imports", {})))
        
        # Export features
        vector.extend(self._vectorize_exports(features.get("exports", {})))
        
        # Byte histogram
        vector.extend(self._vectorize_histogram(features.get("byte_histogram", [])))
        
        # Byte entropy
        vector.extend(self._vectorize_entropy(features.get("byte_entropy", {})))
        
        # String features
        vector.extend(self._vectorize_strings(features.get("strings", {})))
        
        return np.array(vector, dtype=np.float32)
    
    def _vectorize_general(self, general: Dict[str, Any]) -> List[float]:
        """Vectorize general file information."""
        keys = [
            "file_size", "virtual_size", "has_debug", "has_relocations",
            "has_resources", "has_signature", "has_tls", "num_sections", "num_symbols"
        ]
        return [float(general.get(k, 0)) for k in keys]
    
    def _vectorize_header(self, header: Dict[str, Any]) -> List[float]:
        """Vectorize PE header information."""
        keys = [
            "machine", "timestamp", "num_sections", "pointer_to_symbol_table",
            "characteristics", "is_dll", "is_executable", "magic",
            "major_linker_version", "minor_linker_version", "size_of_code",
            "size_of_initialized_data", "size_of_uninitialized_data",
            "address_of_entry_point", "base_of_code", "image_base",
            "section_alignment", "file_alignment", "major_os_version",
            "minor_os_version", "major_image_version", "minor_image_version",
            "major_subsystem_version", "minor_subsystem_version", "size_of_image",
            "size_of_headers", "checksum", "subsystem", "dll_characteristics",
            "size_of_stack_reserve", "size_of_stack_commit", "size_of_heap_reserve",
            "size_of_heap_commit", "loader_flags", "number_of_rva_and_sizes"
        ]
        return [float(header.get(k, 0)) for k in keys]
    
    def _vectorize_sections(self, sections: List[Dict[str, Any]]) -> List[float]:
        """Vectorize section information, padded to MAX_SECTIONS."""
        vector = []
        keys = [
            "virtual_size", "virtual_address", "raw_size", "pointer_to_raw_data",
            "characteristics", "entropy", "size_ratio", "is_executable",
            "is_writable", "is_readable"
        ]
        
        for i in range(self.MAX_SECTIONS):
            if i < len(sections):
                section = sections[i]
                vector.extend([float(section.get(k, 0)) for k in keys])
            else:
                # Pad with zeros
                vector.extend([0.0] * len(keys))
        
        return vector
    
    def _vectorize_imports(self, imports: Dict[str, Any]) -> List[float]:
        """Vectorize import information."""
        return [
            float(imports.get("num_imports", 0)),
            float(imports.get("num_dlls", 0)),
            float(imports.get("suspicious_import_count", 0)),
        ]
    
    def _vectorize_exports(self, exports: Dict[str, Any]) -> List[float]:
        """Vectorize export information."""
        return [float(exports.get("num_exports", 0))]
    
    def _vectorize_histogram(self, histogram: List[float]) -> List[float]:
        """Vectorize byte histogram (normalize to 256 bins)."""
        if len(histogram) == 256:
            return histogram
        elif len(histogram) > 256:
            return histogram[:256]
        else:
            return histogram + [0.0] * (256 - len(histogram))
    
    def _vectorize_entropy(self, entropy: Dict[str, float]) -> List[float]:
        """Vectorize entropy statistics."""
        keys = ["mean", "min", "max", "std"]
        return [float(entropy.get(k, 0)) for k in keys]
    
    def _vectorize_strings(self, strings: Dict[str, Any]) -> List[float]:
        """Vectorize string features."""
        return [
            float(strings.get("num_strings", 0)),
            float(strings.get("avg_string_length", 0)),
            float(strings.get("has_urls", 0)),
            float(strings.get("has_ips", 0)),
        ]
    
    def _generate_feature_names(self) -> List[str]:
        """Generate ordered list of feature names."""
        names = []
        
        # General features
        general_keys = [
            "file_size", "virtual_size", "has_debug", "has_relocations",
            "has_resources", "has_signature", "has_tls", "num_sections", "num_symbols"
        ]
        names.extend([f"general_{k}" for k in general_keys])
        
        # Header features
        header_keys = [
            "machine", "timestamp", "num_sections", "pointer_to_symbol_table",
            "characteristics", "is_dll", "is_executable", "magic",
            "major_linker_version", "minor_linker_version", "size_of_code",
            "size_of_initialized_data", "size_of_uninitialized_data",
            "address_of_entry_point", "base_of_code", "image_base",
            "section_alignment", "file_alignment", "major_os_version",
            "minor_os_version", "major_image_version", "minor_image_version",
            "major_subsystem_version", "minor_subsystem_version", "size_of_image",
            "size_of_headers", "checksum", "subsystem", "dll_characteristics",
            "size_of_stack_reserve", "size_of_stack_commit", "size_of_heap_reserve",
            "size_of_heap_commit", "loader_flags", "number_of_rva_and_sizes"
        ]
        names.extend([f"header_{k}" for k in header_keys])
        
        # Section features
        section_keys = [
            "virtual_size", "virtual_address", "raw_size", "pointer_to_raw_data",
            "characteristics", "entropy", "size_ratio", "is_executable",
            "is_writable", "is_readable"
        ]
        for i in range(self.MAX_SECTIONS):
            names.extend([f"section_{i}_{k}" for k in section_keys])
        
        # Import features
        names.extend(["imports_num_imports", "imports_num_dlls", "imports_suspicious_count"])
        
        # Export features
        names.append("exports_num_exports")
        
        # Histogram features
        names.extend([f"histogram_{i}" for i in range(256)])
        
        # Entropy features
        names.extend(["entropy_mean", "entropy_min", "entropy_max", "entropy_std"])
        
        # String features
        names.extend(["strings_num", "strings_avg_length", "strings_has_urls", "strings_has_ips"])
        
        return names
    
    def get_feature_name(self, index: int) -> str:
        """Get the name of a feature by its index."""
        if 0 <= index < len(self.feature_names):
            return self.feature_names[index]
        return f"unknown_{index}"
    
    def get_feature_index(self, name: str) -> int:
        """Get the index of a feature by its name."""
        try:
            return self.feature_names.index(name)
        except ValueError:
            return -1
    
    def get_feature_category(self, name: str) -> str:
        """Get the category of a feature by its name."""
        if name.startswith("general_"):
            return "General"
        elif name.startswith("header_"):
            return "Header"
        elif name.startswith("section_"):
            return "Section"
        elif name.startswith("imports_"):
            return "Imports"
        elif name.startswith("exports_"):
            return "Exports"
        elif name.startswith("histogram_"):
            return "Byte Histogram"
        elif name.startswith("entropy_"):
            return "Entropy"
        elif name.startswith("strings_"):
            return "Strings"
        return "Unknown"
