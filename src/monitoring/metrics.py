# src/monitoring/metrics.py
import numpy as np
from typing import Dict, List
import logging
from datetime import datetime

class ModelMonitor:
    def __init__(self, model_version: str):
        self.model_version = model_version
        self.predictions_log = []
        self.accuracy_threshold = 0.85
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/model_monitoring.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def log_prediction(self, image_id: str, prediction: str, confidence: float,
                      ground_truth: str = None, processing_time: float = None):
        """Log individual prediction for monitoring"""
        prediction_data = {
            'timestamp': datetime.now().isoformat(),
            'image_id': image_id,
            'prediction': prediction,
            'confidence': confidence,
            'ground_truth': ground_truth,
            'processing_time': processing_time,
            'model_version': self.model_version
        }
        
        self.predictions_log.append(prediction_data)
        
        # Check for accuracy drift
        if ground_truth and len(self.predictions_log) % 100 == 0:
            self._check_model_drift()
    
    def _check_model_drift(self):
        """Check for model performance drift"""
        recent_predictions = self.predictions_log[-100:]
        
        # Calculate accuracy for recent predictions
        correct = sum(1 for p in recent_predictions 
                     if p['ground_truth'] and p['prediction'] == p['ground_truth'])
        accuracy = correct / len([p for p in recent_predictions if p['ground_truth']])
        
        if accuracy < self.accuracy_threshold:
            self.logger.warning(f"Model accuracy drift detected: {accuracy:.3f}")
            # Trigger retraining alert
            self._trigger_retraining_alert(accuracy)
    
    def _trigger_retraining_alert(self, current_accuracy: float):
        """Trigger alert for model retraining"""
        alert_message = f"""
        Model Performance Alert:
        - Current accuracy: {current_accuracy:.3f}
        - Threshold: {self.accuracy_threshold}
        - Model version: {self.model_version}
        - Recommendation: Consider retraining
        """
        
        self.logger.critical(alert_message)
        # Send to alerting system (Slack, email, etc.)
