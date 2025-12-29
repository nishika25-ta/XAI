"""Model training and inference module."""

from .trainer import MalwareClassifier
from .config import ModelConfig

__all__ = ["MalwareClassifier", "ModelConfig"]
