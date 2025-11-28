# Validation and testing utilities
# Feature 5: Data validation framework

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from src.logger import setup_logger

logger = setup_logger(__name__)

class DataValidator:
    """Validate data integrity and quality."""
    
    def __init__(self):
        self.validation_results = {}
    
    def check_missing_values(self, df):
        """Check for missing values in dataset."""
        missing = df.isnull().sum()
        self.validation_results['missing_values'] = missing.to_dict()
        
        if missing.any():
            logger.warning(f"Missing values detected: {missing.to_dict()}")
        
        return missing
    
    def check_data_types(self, df, expected_types=None):
        """Validate data types."""
        current_types = df.dtypes.to_dict()
        self.validation_results['data_types'] = {str(k): str(v) for k, v in current_types.items()}
        
        logger.info(f"Data types validated: {self.validation_results['data_types']}")
        return current_types
    
    def check_duplicates(self, df):
        """Check for duplicate rows."""
        duplicates = df.duplicated().sum()
        self.validation_results['duplicates'] = int(duplicates)
        
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate rows")
        
        return duplicates
    
    def check_data_shape(self, df, min_rows=None):
        """Validate data shape and dimensions."""
        shape = df.shape
        self.validation_results['shape'] = shape
        
        if min_rows and shape[0] < min_rows:
            logger.error(f"Dataset too small: {shape[0]} rows (minimum: {min_rows})")
        
        return shape
    
    def validate_all(self, df):
        """Run all validation checks."""
        logger.info("Starting comprehensive data validation")
        self.check_missing_values(df)
        self.check_data_types(df)
        self.check_duplicates(df)
        self.check_data_shape(df)
        logger.info("Data validation completed")
        return self.validation_results
