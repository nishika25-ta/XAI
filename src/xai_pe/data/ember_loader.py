"""
EMBER Dataset Loader

Utilities for loading and processing the EMBER malware dataset.
"""

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import ember
    EMBER_AVAILABLE = True
except ImportError:
    EMBER_AVAILABLE = False


class EmberDataLoader:
    """
    Loader for the EMBER (Endgame Malware Benchmark for Research) dataset.
    
    The EMBER dataset contains features extracted from PE files for
    malware classification research.
    """
    
    def __init__(self, data_dir: str):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to the EMBER dataset directory
        """
        self.data_dir = Path(data_dir)
        self._validate_data_dir()
    
    def _validate_data_dir(self):
        """Validate that the data directory exists and contains EMBER files."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Check for vectorized data files
        self.has_vectorized = (
            (self.data_dir / "X_train.dat").exists() or
            (self.data_dir / "X_train.npy").exists()
        )
        
        # Check for raw features
        self.has_raw = any(self.data_dir.glob("train_features_*.jsonl*"))
    
    def load_vectorized(
        self, train: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load pre-vectorized features.
        
        Args:
            train: If True, load training set; otherwise test set
            
        Returns:
            Tuple of (features, labels) as numpy arrays
        """
        prefix = "train" if train else "test"
        
        # Try memory-mapped format first
        X_path = self.data_dir / f"X_{prefix}.dat"
        y_path = self.data_dir / f"y_{prefix}.dat"
        
        if X_path.exists() and y_path.exists():
            print(f"📁 Loading memory-mapped data from {X_path}")
            X = np.memmap(str(X_path), dtype=np.float32, mode="r")
            y = np.memmap(str(y_path), dtype=np.float32, mode="r").astype(int)
            
            # Reshape X if needed (EMBER uses 2381 features)
            n_features = 2381
            n_samples = len(X) // n_features
            X = X.reshape(n_samples, n_features)
            
            return X, y
        
        # Try numpy format
        X_path = self.data_dir / f"X_{prefix}.npy"
        y_path = self.data_dir / f"y_{prefix}.npy"
        
        if X_path.exists() and y_path.exists():
            print(f"📁 Loading numpy data from {X_path}")
            X = np.load(str(X_path))
            y = np.load(str(y_path)).astype(int)
            return X, y
        
        raise FileNotFoundError(
            f"No vectorized data found. Run ember.create_vectorized_features() first."
        )
    
    def load_raw_features(
        self, train: bool = True, max_samples: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Load raw JSON features.
        
        Args:
            train: If True, load training set; otherwise test set
            max_samples: Maximum number of samples to load
            
        Returns:
            List of feature dictionaries
        """
        prefix = "train" if train else "test"
        pattern = f"{prefix}_features_*.jsonl*"
        
        feature_files = sorted(self.data_dir.glob(pattern))
        if not feature_files:
            raise FileNotFoundError(f"No raw feature files found matching {pattern}")
        
        features = []
        count = 0
        
        for filepath in feature_files:
            print(f"📁 Loading {filepath.name}...")
            
            # Handle gzipped files
            if filepath.suffix == ".gz":
                open_func = gzip.open
            else:
                open_func = open
            
            with open_func(filepath, "rt", encoding="utf-8") as f:
                for line in f:
                    if max_samples and count >= max_samples:
                        return features
                    
                    try:
                        feature = json.loads(line.strip())
                        features.append(feature)
                        count += 1
                    except json.JSONDecodeError:
                        continue
        
        return features
    
    def load_labels(self, train: bool = True) -> np.ndarray:
        """
        Load labels separately.
        
        Args:
            train: If True, load training labels; otherwise test labels
            
        Returns:
            Numpy array of labels
        """
        prefix = "train" if train else "test"
        y_path = self.data_dir / f"y_{prefix}.dat"
        
        if y_path.exists():
            return np.memmap(str(y_path), dtype=np.float32, mode="r").astype(int)
        
        y_path = self.data_dir / f"y_{prefix}.npy"
        if y_path.exists():
            return np.load(str(y_path)).astype(int)
        
        raise FileNotFoundError(f"Labels file not found for {prefix} set")
    
    @staticmethod
    def create_vectorized_features(data_dir: str) -> None:
        """
        Create vectorized features from raw EMBER data.
        
        Requires the ember package to be installed.
        
        Args:
            data_dir: Path to EMBER data directory
        """
        if not EMBER_AVAILABLE:
            raise ImportError(
                "ember package is required. Install with: pip install ember"
            )
        
        print("🔧 Creating vectorized features...")
        ember.create_vectorized_features(data_dir)
        print("✅ Vectorized features created successfully!")
    
    @staticmethod
    def download_ember(version: str = "2018", output_dir: str = "./ember_data") -> None:
        """
        Download EMBER dataset.
        
        Note: This requires manual download from the EMBER website.
        
        Args:
            version: EMBER version (2017 or 2018)
            output_dir: Output directory
        """
        print("📥 EMBER Dataset Download Instructions:")
        print("=" * 50)
        print(f"1. Visit: https://github.com/elastic/ember")
        print(f"2. Download EMBER {version} dataset")
        print(f"3. Extract to: {output_dir}")
        print(f"4. Run: ember.create_vectorized_features('{output_dir}')")
        print("=" * 50)
    
    def get_data_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded dataset.
        
        Returns:
            Dictionary with dataset information
        """
        info = {
            "data_dir": str(self.data_dir),
            "has_vectorized": self.has_vectorized,
            "has_raw": self.has_raw,
        }
        
        if self.has_vectorized:
            try:
                X_train, y_train = self.load_vectorized(train=True)
                info["train_samples"] = len(y_train)
                info["n_features"] = X_train.shape[1]
                info["train_malware"] = int(np.sum(y_train == 1))
                info["train_benign"] = int(np.sum(y_train == 0))
            except Exception as e:
                info["train_error"] = str(e)
            
            try:
                X_test, y_test = self.load_vectorized(train=False)
                info["test_samples"] = len(y_test)
                info["test_malware"] = int(np.sum(y_test == 1))
                info["test_benign"] = int(np.sum(y_test == 0))
            except Exception:
                pass
        
        return info
