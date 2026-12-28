"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Model Package Initialization (Using pathlib)
"""

import sys
from pathlib import Path

# Ensure root directory and model directory are in sys.path using pathlib
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent

for _p in [ROOT_DIR, PACKAGE_DIR]:
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)

from .architecture import CLASSES_6, build_mobilenetv3_small_model
from .classifier import classifier, ConcreteDefectClassifier

__all__ = [
    "CLASSES_6",
    "build_mobilenetv3_small_model",
    "classifier",
    "ConcreteDefectClassifier"
]
