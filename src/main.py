# Main entry point for fraud detection system
import sys
from pathlib import Path
from src.logger import setup_logger
from src.model_manager import ModelManager
from src.prediction_service import PredictionService

logger = setup_logger(__name__)

def main():
    """Main entry point for the fraud detection application."""
    logger.info("Starting Fraud Detection System")
    
    try:
        # Initialize components
        model_manager = ModelManager()
        prediction_service = PredictionService()
        
        logger.info("Fraud Detection System ready")
        
    except Exception as e:
        logger.error(f"Error starting application: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
