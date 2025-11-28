# Advanced visualization module for fraud detection results
# Feature 6: Enhanced visualization capabilities

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from src.logger import setup_logger

logger = setup_logger(__name__)

class ModelVisualizer:
    """Generate visualizations for model analysis and results."""
    
    def __init__(self, output_dir="results/visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
    
    def plot_confusion_matrix(self, cm, labels=['No Fraud', 'Fraud'], filename='confusion_matrix.png'):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confusion matrix saved to {filepath}")
        return filepath
    
    def plot_roc_curve(self, fpr, tpr, auc_score, filename='roc_curve.png'):
        """Plot ROC curve."""
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"ROC curve saved to {filepath}")
        return filepath
    
    def plot_training_history(self, history, filename='training_history.png'):
        """Plot training history."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(history.get('train_loss', []), label='Training Loss')
        axes[0].plot(history.get('val_loss', []), label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_ylabel('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(history.get('train_acc', []), label='Training Accuracy')
        axes[1].plot(history.get('val_acc', []), label='Validation Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training history saved to {filepath}")
        return filepath
