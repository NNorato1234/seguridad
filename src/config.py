# Configuration module for fraud detection system
# Feature 1: Configuration management

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

# Model configuration
MODEL_CONFIG = {
    "input_size": 30,
    "hidden_layers": [128, 64, 32],
    "output_size": 1,
    "activation": "relu",
    "dropout": 0.3,
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.001,
    "validation_split": 0.2,
}

# Data configuration
DATA_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "scaling": "StandardScaler",
}

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
