# Logger configuration module
# Feature 3: Logging and monitoring

import logging
import logging.handlers
from pathlib import Path
from src.config import LOG_LEVEL, LOG_FORMAT

def setup_logger(name, log_file=None, level=LOG_LEVEL):
    """Configure logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    formatter = logging.Formatter(LOG_FORMAT)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Create module logger
logger = setup_logger(__name__)
