# API/Service layer for fraud detection predictions
# Feature 7: API prediction service

from flask import Flask, request, jsonify
from src.model_manager import ModelManager
from src.logger import setup_logger
import numpy as np
from datetime import datetime

logger = setup_logger(__name__)

class PredictionService:
    """Provide predictions through a service interface."""
    
    def __init__(self, model_path=None):
        self.model_manager = ModelManager()
        if model_path:
            self.model = self.model_manager.load_model(model_path)
        else:
            self.model = None
        
        self.prediction_history = []
    
    def load_model(self, model_path):
        """Load a trained model."""
        self.model = self.model_manager.load_model(model_path)
        logger.info(f"Model loaded for predictions")
    
    def predict(self, X):
        """Make predictions on input data."""
        if self.model is None:
            raise ValueError("Model not loaded. Load a model first.")
        
        predictions = self.model.predict(X)
        
        # Store prediction in history
        self.prediction_history.append({
            'timestamp': datetime.now().isoformat(),
            'num_samples': len(X),
            'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else list(predictions)
        })
        
        return predictions
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if self.model is None:
            raise ValueError("Model not loaded. Load a model first.")
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X)
            return probabilities
        else:
            logger.warning("Model does not support predict_proba method")
            return None
    
    def get_prediction_history(self):
        """Get prediction history."""
        return self.prediction_history
    
    def clear_history(self):
        """Clear prediction history."""
        self.prediction_history = []
        logger.info("Prediction history cleared")
