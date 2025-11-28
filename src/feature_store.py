# Feature Store for managing feature engineering and storage
# Feature 8: Feature store and engineering pipeline

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from src.logger import setup_logger

logger = setup_logger(__name__)

class FeatureStore:
    """Manage feature engineering and storage."""
    
    def __init__(self, store_dir="features"):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.features_registry = {}
    
    def create_feature(self, feature_name, feature_func, data):
        """Create and store a new feature."""
        feature_data = feature_func(data)
        timestamp = datetime.now().isoformat()
        
        self.features_registry[feature_name] = {
            'created_at': timestamp,
            'shape': feature_data.shape if hasattr(feature_data, 'shape') else len(feature_data),
            'type': str(type(feature_data))
        }
        
        logger.info(f"Feature '{feature_name}' created with shape: {self.features_registry[feature_name]['shape']}")
        return feature_data
    
    def save_features(self, df, feature_set_name):
        """Save feature set to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.store_dir / f"{feature_set_name}_{timestamp}.parquet"
        
        df.to_parquet(filepath)
        logger.info(f"Feature set '{feature_set_name}' saved to {filepath}")
        return filepath
    
    def load_features(self, feature_set_name):
        """Load feature set from disk."""
        files = list(self.store_dir.glob(f"{feature_set_name}_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No feature sets found for {feature_set_name}")
        
        latest_file = max(files, key=lambda p: p.stat().st_mtime)
        df = pd.read_parquet(latest_file)
        logger.info(f"Feature set loaded from {latest_file}")
        return df
    
    def get_feature_statistics(self, df):
        """Get statistics for feature set."""
        stats = {
            'num_features': df.shape[1],
            'num_samples': df.shape[0],
            'feature_names': df.columns.tolist(),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict()
        }
        return stats
    
    def list_features(self):
        """List all registered features."""
        return self.features_registry
