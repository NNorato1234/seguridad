# Model manager and persistence module
# Feature 4: Model persistence and versioning

import pickle
import json
from pathlib import Path
from datetime import datetime
from src.logger import setup_logger

logger = setup_logger(__name__)

class ModelManager:
    """Manage model saving, loading, and versioning."""
    
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
    
    def save_model(self, model, model_name="fraud_detector"):
        """Save model with timestamp versioning."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = self.model_dir / f"{model_name}_{timestamp}.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"Model saved to {model_path}")
        return model_path
    
    def load_model(self, model_path):
        """Load model from file."""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def save_metadata(self, metadata, model_name="fraud_detector"):
        """Save model metadata."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        metadata_path = self.model_dir / f"{model_name}_{timestamp}_metadata.json"
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        logger.info(f"Metadata saved to {metadata_path}")
        return metadata_path
    
    def get_latest_model(self, model_name="fraud_detector"):
        """Get the latest saved model."""
        models = list(self.model_dir.glob(f"{model_name}_*.pkl"))
        if not models:
            raise FileNotFoundError(f"No models found for {model_name}")
        
        latest_model = max(models, key=lambda p: p.stat().st_mtime)
        return self.load_model(latest_model)
