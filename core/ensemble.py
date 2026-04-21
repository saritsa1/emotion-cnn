"""
Ensemble learning methods for improved emotion detection
"""
import numpy as np
import tensorflow as tf
from typing import List, Dict, Any, Tuple
from collections import Counter
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import EmotionPredictor
from configs.settings import get_model_config

class EnsemblePredictor:
    """Ensemble of multiple emotion detection models"""
    
    def __init__(self, model_paths: List[str], config: Dict[str, Any]):
        """
        Initialize ensemble predictor
        
        Args:
            model_paths: List of trained model paths
            config: Configuration dictionary
        """
        self.model_paths = model_paths
        self.config = config
        self.emotion_labels = config.get('emotion_labels', 
                                      ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])
        self.models = []
        self.model_types = []
        
        # Load all models
        for model_path in model_paths:
            if os.path.exists(model_path):
                try:
                    predictor = EmotionPredictor(model_path, config)
                    self.models.append(predictor)
                    self.model_types.append(predictor.model_type)
                    print(f"✅ Loaded model: {os.path.basename(model_path)} ({predictor.model_type})")
                except Exception as e:
                    print(f"❌ Failed to load {model_path}: {str(e)}")
            else:
                print(f"⚠️  Model not found: {model_path}")
        
        if not self.models:
            raise ValueError("No valid models loaded for ensemble")
        
        print(f"🎯 Ensemble initialized with {len(self.models)} models")
    
    def predict_ensemble(self, image_path: str, 
                       method: str = 'weighted_voting') -> Dict[str, Any]:
        """
        Make ensemble prediction
        
        Args:
            image_path: Path to image
            method: Ensemble method ('voting', 'weighted_voting', 'averaging', 'stacking')
            
        Returns:
            Ensemble prediction result
        """
        if not self.models:
            raise ValueError("No models available for prediction")
        
        # Get predictions from all models
        individual_predictions = []
        confidences = []
        
        for model in self.models:
            try:
                pred = model.predict(image_path)
                individual_predictions.append(pred)
                confidences.append(pred['confidence'])
            except Exception as e:
                print(f"❌ Model prediction failed: {str(e)}")
                continue
        
        if not individual_predictions:
            raise ValueError("All model predictions failed")
        
        # Apply ensemble method
        if method == 'voting':
            return self._voting_ensemble(individual_predictions)
        elif method == 'weighted_voting':
            return self._weighted_voting_ensemble(individual_predictions, confidences)
        elif method == 'averaging':
            return self._averaging_ensemble(individual_predictions)
        elif method == 'stacking':
            return self._stacking_ensemble(individual_predictions)
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
    
    def predict_ensemble_batch(self, image_paths: List[str], 
                             method: str = 'weighted_voting') -> List[Dict[str, Any]]:
        """
        Make ensemble predictions for multiple images
        
        Args:
            image_paths: List of image paths
            method: Ensemble method
            
        Returns:
            List of ensemble prediction results
        """
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_ensemble(image_path, method)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"❌ Error processing {image_path}: {str(e)}")
                continue
        
        return results
    
    def _voting_ensemble(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Majority voting ensemble"""
        # Get predicted classes
        predicted_classes = [pred['predicted_class'] for pred in predictions]
        
        # Count votes
        vote_counts = Counter(predicted_classes)
        winning_class = vote_counts.most_common(1)[0][0]
        
        # Get average confidence for winning class
        winning_confidences = []
        for pred in predictions:
            if pred['predicted_class'] == winning_class:
                winning_confidences.append(pred['confidence'])
        
        avg_confidence = np.mean(winning_confidences)
        
        # Average all emotion probabilities
        all_emotions_avg = {}
        for emotion in self.emotion_labels:
            emotion_probs = [pred['all_emotions'][emotion] for pred in predictions]
            all_emotions_avg[emotion] = np.mean(emotion_probs)
        
        return {
            'predicted_emotion': self.emotion_labels[winning_class],
            'predicted_class': winning_class,
            'confidence': avg_confidence,
            'all_emotions': all_emotions_avg,
            'ensemble_method': 'voting',
            'num_models': len(predictions),
            'vote_distribution': dict(vote_counts)
        }
    
    def _weighted_voting_ensemble(self, predictions: List[Dict[str, Any]], 
                                 confidences: List[float]) -> Dict[str, Any]:
        """Confidence-weighted voting ensemble"""
        # Calculate weights based on confidence
        weights = np.array(confidences)
        weights = weights / np.sum(weights)  # Normalize weights
        
        # Get weighted vote counts
        vote_weights = {}
        for pred, weight in zip(predictions, weights):
            pred_class = pred['predicted_class']
            if pred_class not in vote_weights:
                vote_weights[pred_class] = 0
            vote_weights[pred_class] += weight
        
        # Find winning class
        winning_class = max(vote_weights.keys(), key=lambda k: vote_weights[k])
        
        # Calculate weighted confidence
        weighted_confidence = vote_weights[winning_class] * 100
        
        # Weighted average of emotion probabilities
        all_emotions_weighted = {}
        for emotion in self.emotion_labels:
            weighted_probs = []
            for pred, weight in zip(predictions, weights):
                weighted_probs.append(pred['all_emotions'][emotion] * weight)
            all_emotions_weighted[emotion] = np.sum(weighted_probs)
        
        return {
            'predicted_emotion': self.emotion_labels[winning_class],
            'predicted_class': winning_class,
            'confidence': weighted_confidence,
            'all_emotions': all_emotions_weighted,
            'ensemble_method': 'weighted_voting',
            'num_models': len(predictions),
            'vote_weights': vote_weights
        }
    
    def _averaging_ensemble(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Probability averaging ensemble"""
        # Average all emotion probabilities
        all_emotions_avg = {}
        for emotion in self.emotion_labels:
            emotion_probs = [pred['all_emotions'][emotion] for pred in predictions]
            all_emotions_avg[emotion] = np.mean(emotion_probs)
        
        # Find winning emotion
        winning_emotion = max(all_emotions_avg.keys(), 
                            key=lambda k: all_emotions_avg[k])
        winning_class = self.emotion_labels.index(winning_emotion)
        
        return {
            'predicted_emotion': winning_emotion,
            'predicted_class': winning_class,
            'confidence': all_emotions_avg[winning_emotion],
            'all_emotions': all_emotions_avg,
            'ensemble_method': 'averaging',
            'num_models': len(predictions)
        }
    
    def _stacking_ensemble(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Simple stacking ensemble (meta-learner)"""
        # For now, use weighted averaging as simple stacking
        # In a full implementation, this would train a meta-learner
        
        # Use confidence as weights
        confidences = [pred['confidence'] for pred in predictions]
        weights = np.array(confidences) / np.sum(confidences)
        
        # Weighted average of probabilities
        all_emotions_stacked = {}
        for emotion in self.emotion_labels:
            weighted_probs = []
            for pred, weight in zip(predictions, weights):
                weighted_probs.append(pred['all_emotions'][emotion] * weight)
            all_emotions_stacked[emotion] = np.sum(weighted_probs)
        
        # Find winning emotion
        winning_emotion = max(all_emotions_stacked.keys(), 
                            key=lambda k: all_emotions_stacked[k])
        winning_class = self.emotion_labels.index(winning_emotion)
        
        # Calculate stacked confidence
        stacked_confidence = all_emotions_stacked[winning_emotion]
        
        return {
            'predicted_emotion': winning_emotion,
            'predicted_class': winning_class,
            'confidence': stacked_confidence,
            'all_emotions': all_emotions_stacked,
            'ensemble_method': 'stacking',
            'num_models': len(predictions)
        }

class ConfidenceCalibrator:
    """Calibrate prediction confidence scores"""
    
    def __init__(self, calibration_data: List[Tuple[str, int, float]]):
        """
        Initialize calibrator
        
        Args:
            calibration_data: List of (image_path, true_class, predicted_confidence)
        """
        self.calibration_data = calibration_data
        self.calibration_curves = {}
        self._fit_calibration_curves()
    
    def _fit_calibration_curves(self):
        """Fit calibration curves for each emotion"""
        from sklearn.isotonic import IsotonicRegression
        
        # Group by emotion class
        emotion_data = {}
        for img_path, true_class, conf in self.calibration_data:
            if true_class not in emotion_data:
                emotion_data[true_class] = {'confidences': [], 'correct': []}
            emotion_data[true_class]['confidences'].append(conf)
            emotion_data[true_class]['correct'].append(1.0)  # All correct for calibration
        
        # Fit isotonic regression for each emotion
        for emotion_class, data in emotion_data.items():
            if len(data['confidences']) > 1:
                ir = IsotonicRegression(out_of_bounds='clip')
                ir.fit(data['confidences'], data['correct'])
                self.calibration_curves[emotion_class] = ir
                print(f"✅ Fitted calibration curve for class {emotion_class}")
    
    def calibrate_confidence(self, predicted_class: int, 
                          confidence: float) -> float:
        """
        Calibrate confidence score
        
        Args:
            predicted_class: Predicted class index
            confidence: Raw confidence score
            
        Returns:
            Calibrated confidence score
        """
        if predicted_class in self.calibration_curves:
            calibrated = self.calibration_curves[predicted_class].predict([[confidence]])[0]
            return np.clip(calibrated, 0.0, 1.0) * 100
        else:
            return confidence

class UncertaintyQuantifier:
    """Quantify prediction uncertainty"""
    
    def __init__(self):
        """Initialize uncertainty quantifier"""
        pass
    
    def calculate_entropy_uncertainty(self, probabilities: Dict[str, float]) -> float:
        """
        Calculate entropy-based uncertainty
        
        Args:
            probabilities: Emotion probability dictionary
            
        Returns:
            Entropy uncertainty score
        """
        probs = np.array(list(probabilities.values())) / 100.0
        entropy = -np.sum(probs * np.log2(probs + 1e-8))
        max_entropy = np.log2(len(probabilities))
        normalized_entropy = entropy / max_entropy
        
        return normalized_entropy
    
    def calculate_variance_uncertainty(self, predictions: List[Dict[str, Any]]) -> float:
        """
        Calculate variance-based uncertainty from ensemble
        
        Args:
            predictions: List of individual model predictions
            
        Returns:
            Variance uncertainty score
        """
        if len(predictions) < 2:
            return 0.0
        
        # Calculate variance for each emotion
        emotion_variances = []
        for emotion in predictions[0]['all_emotions'].keys():
            emotion_probs = [pred['all_emotions'][emotion] for pred in predictions]
            variance = np.var(emotion_probs)
            emotion_variances.append(variance)
        
        # Average variance as uncertainty measure
        avg_variance = np.mean(emotion_variances)
        
        # Normalize to [0, 1]
        max_possible_variance = 2500  # Maximum possible variance (100^2)
        normalized_variance = min(avg_variance / max_possible_variance, 1.0)
        
        return normalized_variance
    
    def calculate_disagreement_uncertainty(self, predictions: List[Dict[str, Any]]) -> float:
        """
        Calculate disagreement-based uncertainty
        
        Args:
            predictions: List of individual model predictions
            
        Returns:
            Disagreement uncertainty score
        """
        if len(predictions) < 2:
            return 0.0
        
        # Get predicted classes
        predicted_classes = [pred['predicted_class'] for pred in predictions]
        
        # Calculate disagreement (1 - agreement)
        most_common_class, count = Counter(predicted_classes).most_common(1)[0]
        agreement = count / len(predicted_classes)
        disagreement = 1.0 - agreement
        
        return disagreement

def create_ensemble_predictor(model_dir: str = None, 
                           config: Dict[str, Any] = None) -> EnsemblePredictor:
    """
    Create ensemble predictor from available models
    
    Args:
        model_dir: Directory containing models
        config: Configuration dictionary
        
    Returns:
        Configured ensemble predictor
    """
    if config is None:
        config = get_model_config().__dict__
    
    if model_dir is None:
        model_dir = config.get('model_dir', 'model')
    
    # Find available models
    model_files = []
    for file in os.listdir(model_dir):
        if file.endswith('.h5'):
            model_path = os.path.join(model_dir, file)
            model_files.append(model_path)
    
    if not model_files:
        raise ValueError(f"No models found in {model_dir}")
    
    # Prioritize diverse models
    cnn_models = [f for f in model_files if 'cnn' in f.lower()]
    transfer_models = [f for f in model_files if 'transfer' in f.lower()]
    other_models = [f for f in model_files if f not in cnn_models + transfer_models]
    
    # Select diverse set (up to 5 models)
    selected_models = []
    
    # Add best CNN model
    if cnn_models:
        selected_models.append(cnn_models[0])
    
    # Add best transfer model
    if transfer_models:
        selected_models.append(transfer_models[0])
    
    # Add other models if available
    selected_models.extend(other_models[:3])
    
    # Limit to 5 models
    selected_models = selected_models[:5]
    
    print(f"🎯 Selected {len(selected_models)} models for ensemble:")
    for model in selected_models:
        print(f"   - {os.path.basename(model)}")
    
    return EnsemblePredictor(selected_models, config)
