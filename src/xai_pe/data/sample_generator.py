"""
Sample Data Generator

Generates synthetic data for demo/testing purposes.
"""

from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split


class SampleDataGenerator:
    """
    Generates synthetic PE feature data for demo and testing.
    
    Creates data with realistic distributions mimicking malware and benign
    PE file characteristics.
    """
    
    # Feature dimensions matching our vectorizer
    N_GENERAL = 9
    N_HEADER = 35  # Matches vectorizer header keys count
    N_SECTIONS = 10 * 10  # 10 sections * 10 features each
    N_IMPORTS = 3
    N_EXPORTS = 1
    N_HISTOGRAM = 256
    N_ENTROPY = 4
    N_STRINGS = 4
    
    TOTAL_FEATURES = (
        N_GENERAL + N_HEADER + N_SECTIONS + N_IMPORTS + 
        N_EXPORTS + N_HISTOGRAM + N_ENTROPY + N_STRINGS
    )
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the generator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate(
        self,
        n_samples: int = 10000,
        malware_ratio: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic PE features.
        
        Args:
            n_samples: Total number of samples to generate
            malware_ratio: Proportion of malware samples
            
        Returns:
            Tuple of (features, labels) as numpy arrays
        """
        n_malware = int(n_samples * malware_ratio)
        n_benign = n_samples - n_malware
        
        print(f"🔧 Generating synthetic data...")
        print(f"   Malware samples: {n_malware}")
        print(f"   Benign samples: {n_benign}")
        
        # Generate features
        malware_features = self._generate_malware_features(n_malware)
        benign_features = self._generate_benign_features(n_benign)
        
        # Combine and create labels
        X = np.vstack([malware_features, benign_features])
        y = np.hstack([
            np.ones(n_malware, dtype=np.int32),
            np.zeros(n_benign, dtype=np.int32)
        ])
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        print(f"✅ Generated {len(X)} samples with {self.TOTAL_FEATURES} features")
        
        return X, y
    
    def generate_train_test(
        self,
        n_samples: int = 10000,
        malware_ratio: float = 0.5,
        test_size: float = 0.2,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic data with train/test split.
        
        Args:
            n_samples: Total samples
            malware_ratio: Proportion of malware
            test_size: Proportion for test set
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X, y = self.generate(n_samples, malware_ratio)
        
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y
        )
    
    def _generate_malware_features(self, n: int) -> np.ndarray:
        """Generate features typical of malware samples."""
        features = np.zeros((n, self.TOTAL_FEATURES), dtype=np.float32)
        idx = 0
        
        # General features - malware characteristics
        # Larger virtual size, has TLS, fewer sections sometimes
        features[:, idx:idx + self.N_GENERAL] = self._general_malware(n)
        idx += self.N_GENERAL
        
        # Header features
        features[:, idx:idx + self.N_HEADER] = self._header_malware(n)
        idx += self.N_HEADER
        
        # Section features - higher entropy, unusual characteristics
        features[:, idx:idx + self.N_SECTIONS] = self._sections_malware(n)
        idx += self.N_SECTIONS
        
        # Import features - more suspicious imports
        features[:, idx:idx + self.N_IMPORTS] = self._imports_malware(n)
        idx += self.N_IMPORTS
        
        # Export features
        features[:, idx:idx + self.N_EXPORTS] = self._exports_malware(n)
        idx += self.N_EXPORTS
        
        # Byte histogram - flatter distribution for packed files
        features[:, idx:idx + self.N_HISTOGRAM] = self._histogram_malware(n)
        idx += self.N_HISTOGRAM
        
        # Entropy - higher for packed/encrypted
        features[:, idx:idx + self.N_ENTROPY] = self._entropy_malware(n)
        idx += self.N_ENTROPY
        
        # String features - URLs, IPs present
        features[:, idx:idx + self.N_STRINGS] = self._strings_malware(n)
        
        return features
    
    def _generate_benign_features(self, n: int) -> np.ndarray:
        """Generate features typical of benign samples."""
        features = np.zeros((n, self.TOTAL_FEATURES), dtype=np.float32)
        idx = 0
        
        # General features
        features[:, idx:idx + self.N_GENERAL] = self._general_benign(n)
        idx += self.N_GENERAL
        
        # Header features
        features[:, idx:idx + self.N_HEADER] = self._header_benign(n)
        idx += self.N_HEADER
        
        # Section features
        features[:, idx:idx + self.N_SECTIONS] = self._sections_benign(n)
        idx += self.N_SECTIONS
        
        # Import features
        features[:, idx:idx + self.N_IMPORTS] = self._imports_benign(n)
        idx += self.N_IMPORTS
        
        # Export features
        features[:, idx:idx + self.N_EXPORTS] = self._exports_benign(n)
        idx += self.N_EXPORTS
        
        # Byte histogram
        features[:, idx:idx + self.N_HISTOGRAM] = self._histogram_benign(n)
        idx += self.N_HISTOGRAM
        
        # Entropy
        features[:, idx:idx + self.N_ENTROPY] = self._entropy_benign(n)
        idx += self.N_ENTROPY
        
        # String features
        features[:, idx:idx + self.N_STRINGS] = self._strings_benign(n)
        
        return features
    
    # --- Malware feature generators ---
    
    def _general_malware(self, n: int) -> np.ndarray:
        """General features for malware."""
        return np.column_stack([
            np.random.lognormal(12, 1, n),  # file_size
            np.random.lognormal(14, 2, n),  # virtual_size
            np.random.binomial(1, 0.2, n),  # has_debug (less common)
            np.random.binomial(1, 0.3, n),  # has_relocations
            np.random.binomial(1, 0.4, n),  # has_resources
            np.random.binomial(1, 0.1, n),  # has_signature (rare)
            np.random.binomial(1, 0.15, n), # has_tls
            np.random.randint(2, 8, n),     # num_sections
            np.random.randint(0, 10, n),    # num_symbols
        ])
    
    def _header_malware(self, n: int) -> np.ndarray:
        """Header features for malware."""
        base = np.random.randn(n, self.N_HEADER) * 0.5
        # Modify specific features
        base[:, 5] = np.random.binomial(1, 0.15, n)  # is_dll
        base[:, 6] = np.random.binomial(1, 0.95, n)  # is_executable
        return base
    
    def _sections_malware(self, n: int) -> np.ndarray:
        """Section features for malware (high entropy)."""
        features = np.random.randn(n, self.N_SECTIONS) * 0.5
        
        # Set high entropy for first few sections
        for i in range(3):
            entropy_idx = i * 10 + 5
            features[:, entropy_idx] = np.random.uniform(6.5, 8.0, n)  # High entropy
        
        return features
    
    def _imports_malware(self, n: int) -> np.ndarray:
        """Import features for malware."""
        return np.column_stack([
            np.random.lognormal(5, 1, n),      # num_imports (higher)
            np.random.randint(5, 30, n),        # num_dlls
            np.random.randint(3, 20, n),        # suspicious_import_count (higher)
        ])
    
    def _exports_malware(self, n: int) -> np.ndarray:
        """Export features for malware."""
        return np.random.randint(0, 5, (n, 1))
    
    def _histogram_malware(self, n: int) -> np.ndarray:
        """Byte histogram for malware (flatter for packed)."""
        # More uniform distribution for packed files
        base = np.random.dirichlet(np.ones(256) * 2, n)
        # Add some noise
        noise = np.random.uniform(0, 0.001, (n, 256))
        return base + noise
    
    def _entropy_malware(self, n: int) -> np.ndarray:
        """Entropy features for malware (high)."""
        return np.column_stack([
            np.random.uniform(6.0, 7.8, n),    # mean entropy
            np.random.uniform(3.0, 5.0, n),    # min entropy
            np.random.uniform(7.5, 8.0, n),    # max entropy
            np.random.uniform(0.5, 2.0, n),    # std entropy
        ])
    
    def _strings_malware(self, n: int) -> np.ndarray:
        """String features for malware."""
        return np.column_stack([
            np.random.lognormal(4, 1, n),      # num_strings
            np.random.uniform(5, 20, n),        # avg_string_length
            np.random.binomial(1, 0.4, n),      # has_urls (more common)
            np.random.binomial(1, 0.3, n),      # has_ips (more common)
        ])
    
    # --- Benign feature generators ---
    
    def _general_benign(self, n: int) -> np.ndarray:
        """General features for benign files."""
        return np.column_stack([
            np.random.lognormal(13, 1.5, n),  # file_size (larger, varies more)
            np.random.lognormal(15, 1, n),    # virtual_size
            np.random.binomial(1, 0.6, n),    # has_debug (more common)
            np.random.binomial(1, 0.7, n),    # has_relocations
            np.random.binomial(1, 0.8, n),    # has_resources
            np.random.binomial(1, 0.5, n),    # has_signature (more common)
            np.random.binomial(1, 0.05, n),   # has_tls
            np.random.randint(3, 12, n),      # num_sections (more)
            np.random.randint(0, 100, n),     # num_symbols
        ])
    
    def _header_benign(self, n: int) -> np.ndarray:
        """Header features for benign files."""
        base = np.random.randn(n, self.N_HEADER) * 0.3
        base[:, 5] = np.random.binomial(1, 0.3, n)  # is_dll
        base[:, 6] = np.random.binomial(1, 0.9, n)  # is_executable
        return base
    
    def _sections_benign(self, n: int) -> np.ndarray:
        """Section features for benign (normal entropy)."""
        features = np.random.randn(n, self.N_SECTIONS) * 0.3
        
        # Normal entropy for sections
        for i in range(3):
            entropy_idx = i * 10 + 5
            features[:, entropy_idx] = np.random.uniform(4.0, 6.5, n)  # Normal entropy
        
        return features
    
    def _imports_benign(self, n: int) -> np.ndarray:
        """Import features for benign files."""
        return np.column_stack([
            np.random.lognormal(4, 0.8, n),    # num_imports (moderate)
            np.random.randint(3, 20, n),        # num_dlls
            np.random.randint(0, 3, n),         # suspicious_import_count (low)
        ])
    
    def _exports_benign(self, n: int) -> np.ndarray:
        """Export features for benign files."""
        return np.random.randint(0, 50, (n, 1))  # More exports in DLLs
    
    def _histogram_benign(self, n: int) -> np.ndarray:
        """Byte histogram for benign (more peaked)."""
        # Non-uniform distribution typical of code
        alpha = np.ones(256)
        alpha[0] = 10  # More zeros
        alpha[32:127] = 3  # More printable chars
        base = np.random.dirichlet(alpha, n)
        return base
    
    def _entropy_benign(self, n: int) -> np.ndarray:
        """Entropy features for benign (moderate)."""
        return np.column_stack([
            np.random.uniform(4.0, 6.0, n),    # mean entropy
            np.random.uniform(1.0, 3.0, n),    # min entropy
            np.random.uniform(6.0, 7.2, n),    # max entropy
            np.random.uniform(0.3, 1.5, n),    # std entropy
        ])
    
    def _strings_benign(self, n: int) -> np.ndarray:
        """String features for benign files."""
        return np.column_stack([
            np.random.lognormal(5, 1.2, n),    # num_strings (more)
            np.random.uniform(8, 30, n),        # avg_string_length
            np.random.binomial(1, 0.1, n),      # has_urls (rare)
            np.random.binomial(1, 0.05, n),     # has_ips (rare)
        ])
    
    def get_feature_names(self) -> list:
        """Get list of feature names matching generated features."""
        names = []
        
        # General
        general = ["file_size", "virtual_size", "has_debug", "has_relocations",
                   "has_resources", "has_signature", "has_tls", "num_sections", "num_symbols"]
        names.extend([f"general_{f}" for f in general])
        
        # Header
        names.extend([f"header_{i}" for i in range(self.N_HEADER)])
        
        # Sections
        section_attrs = ["virtual_size", "virtual_address", "raw_size", "pointer_to_raw_data",
                        "characteristics", "entropy", "size_ratio", "is_executable",
                        "is_writable", "is_readable"]
        for i in range(10):
            names.extend([f"section_{i}_{a}" for a in section_attrs])
        
        # Imports
        names.extend(["imports_num_imports", "imports_num_dlls", "imports_suspicious_count"])
        
        # Exports
        names.append("exports_num_exports")
        
        # Histogram
        names.extend([f"histogram_{i}" for i in range(256)])
        
        # Entropy
        names.extend(["entropy_mean", "entropy_min", "entropy_max", "entropy_std"])
        
        # Strings
        names.extend(["strings_num", "strings_avg_length", "strings_has_urls", "strings_has_ips"])
        
        return names
