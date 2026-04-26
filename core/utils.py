"""
Utility functions for Emotion Detection CNN Project
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional, Dict, Any
from sklearn.metrics import confusion_matrix, classification_report
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import pandas as pd

class EmotionPredictor:
    """Emotion prediction utility"""
    
    def __init__(self, model_path: str, config: Dict[str, Any]):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
            config: Configuration dictionary
        """
        self.model_path = model_path
        self.config = config
        self.emotion_labels = config.get('emotion_labels', 
                                      ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])
        self.model = None
        self.model_type = self._determine_model_type()
        
    def _determine_model_type(self) -> str:
        """Determine model type from file name"""
        if "transfer" in self.model_path.lower():
            return "transfer"
        elif "cnn" in self.model_path.lower():
            return "cnn"
        else:
            return "unknown"
    
    def load_model(self) -> None:
        """Load trained model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"✅ Model loaded: {self.model_path}")
        except Exception as e:
            raise ValueError(f"Failed to load model: {str(e)}")
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        if self.model_type == "transfer":
            target_size = self.config.get('img_size_transfer', (96, 96))
            color_mode = 'rgb'
        else:
            target_size = self.config.get('img_size_cnn', (48, 48))
            color_mode = 'grayscale'
        
        try:
            # Determine expected channels from model input shape if model is loaded
            expected_channels = 3
            if self.model is not None and len(self.model.input_shape) >= 4:
                expected_channels = self.model.input_shape[-1]
            elif color_mode == 'grayscale':
                expected_channels = 1
                
            img = load_img(image_path, target_size=target_size, 
                           color_mode='grayscale' if expected_channels == 1 else 'rgb')
            img_array = img_to_array(img)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            return img_array
        except Exception as e:
            raise ValueError(f"Error preprocessing image {image_path}: {str(e)}")
    
    def predict_from_pil_image(self, image) -> Dict[str, Any]:
        """
        Predict emotion from PIL Image
        
        Args:
            image: PIL Image object
            
        Returns:
            Prediction results dictionary
        """
        if self.model is None:
            self.load_model()
        
        # Preprocess based on model type
        if self.model_type == "transfer":
            target_size = self.config.get('img_size_transfer', (96, 96))
            color_mode = 'rgb'
        else:
            target_size = self.config.get('img_size_cnn', (48, 48))
            color_mode = 'grayscale'
        
        # Convert PIL to array and preprocess
        img_array = np.array(image)
        
        # Determine expected channels from model input shape
        expected_channels = 3
        if len(self.model.input_shape) >= 4:
            expected_channels = self.model.input_shape[-1]
            
        if expected_channels == 1 and len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        elif expected_channels == 3 and len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        
        # Resize and normalize
        img_resized = cv2.resize(img_array, target_size)
        if expected_channels == 1 and len(img_resized.shape) == 2:
            img_resized = np.expand_dims(img_resized, axis=-1)
        
        img_normalized = img_resized.astype('float32') / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Make prediction
        predictions = self.model.predict(img_batch, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class] * 100
        predicted_emotion = self.emotion_labels[predicted_class]
        
        return {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'predicted_class': predicted_class,
            'all_emotions': dict(zip(self.emotion_labels, predictions * 100)),
            'model_type': self.model_type
        }
        
    def predict_from_array(self, image_array: np.ndarray) -> Dict[str, Any]:
        """
        Predict emotion directly from a NumPy array (e.g. OpenCV cropped face).
        Bypasses disk I/O entirely for real-time performance.
        
        Args:
            image_array: OpenCV image array (BGR format by default)
            
        Returns:
            Prediction results dictionary
        """
        if self.model is None:
            self.load_model()
            
        if self.model_type == "transfer":
            target_size = self.config.get('img_size_transfer', (96, 96))
            color_mode = 'rgb'
        else:
            target_size = self.config.get('img_size_cnn', (48, 48))
            color_mode = 'grayscale'
            
        # Determine expected channels from model input shape
        expected_channels = 3
        if len(self.model.input_shape) >= 4:
            expected_channels = self.model.input_shape[-1]
        
        # Convert BGR to Grayscale or RGB
        if expected_channels == 1:
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                img = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
            else:
                img = image_array
            img = cv2.resize(img, target_size)
            img = np.expand_dims(img, axis=-1)
        else:
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                img = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            elif len(image_array.shape) == 2 or (len(image_array.shape) == 3 and image_array.shape[2] == 1):
                # If input is grayscale but model expects RGB
                if len(image_array.shape) == 3:
                    img = image_array[:,:,0]
                else:
                    img = image_array
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = image_array
            img = cv2.resize(img, target_size)
            
        # Normalize and batch
        img_normalized = img.astype('float32') / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class] * 100
        predicted_emotion = self.emotion_labels[predicted_class]
        
        return {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'predicted_class': predicted_class,
            'all_emotions': dict(zip(self.emotion_labels, predictions * 100)),
            'model_type': self.model_type
        }
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        Predict emotion from image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Prediction results dictionary
        """
        if self.model is None:
            self.load_model()
        
        # Preprocess image
        image_array = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(image_array, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class] * 100
        predicted_emotion = self.emotion_labels[predicted_class]
        
        return {
            'predicted_emotion': predicted_emotion,
            'confidence': confidence,
            'predicted_class': predicted_class,
            'all_emotions': dict(zip(self.emotion_labels, predictions * 100)),
            'model_type': self.model_type
        }
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Predict emotions for multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"❌ Error processing {image_path}: {str(e)}")
                continue
        
        return results

class ModelUtils:
    """Model utility functions"""
    
    @staticmethod
    def get_model_info(model_path: str) -> Dict[str, Any]:
        """
        Get information about a model
        
        Args:
            model_path: Path to model file
            
        Returns:
            Model information dictionary
        """
        if not os.path.exists(model_path):
            return {'error': f'Model file not found: {model_path}'}
        
        try:
            model = tf.keras.models.load_model(model_path)
            
            # Determine model type
            if "transfer" in model_path.lower():
                model_type = "transfer"
                input_shape = (96, 96, 3)
            elif "cnn" in self.model_path.lower():
                model_type = "cnn"
                input_shape = (48, 48, 1)
            else:
                model_type = "unknown"
                input_shape = model.input_shape[1:]
            
            # Count parameters
            total_params = model.count_params()
            trainable_params = sum([tf.keras.backend.count_params(w) 
                                  for w in model.trainable_weights])
            
            # Get file size
            file_size = os.path.getsize(model_path)
            file_size_mb = file_size / (1024 * 1024)
            
            return {
                'model_path': model_path,
                'model_type': model_type,
                'input_shape': input_shape,
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'file_size_mb': round(file_size_mb, 2),
                'num_layers': len(model.layers)
            }
            
        except Exception as e:
            return {'error': f'Error loading model: {str(e)}'}
    
    @staticmethod
    def compare_models(model_paths: List[str]) -> pd.DataFrame:
        """
        Compare multiple models
        
        Args:
            model_paths: List of model file paths
            
        Returns:
            Comparison DataFrame
        """
        model_info_list = []
        
        for model_path in model_paths:
            info = ModelUtils.get_model_info(model_path)
            if 'error' not in info:
                model_info_list.append(info)
        
        if not model_info_list:
            return pd.DataFrame()
        
        df = pd.DataFrame(model_info_list)
        
        # Reorder columns
        columns = ['model_path', 'model_type', 'input_shape', 'total_parameters', 
                  'trainable_parameters', 'file_size_mb', 'num_layers']
        df = df[columns]
        
        return df.sort_values('file_size_mb')

def get_model_type(model_path: str) -> str:
    """Determine model type based on file name"""
    if "transfer" in model_path.lower():
        return "transfer"
    elif "cnn" in model_path.lower():
        return "cnn"
    else:
        return "unknown"

def validate_model_config(model_path: str, config) -> Tuple[bool, str]:
    """Validate model configuration"""
    if not os.path.exists(model_path):
        return False, f"Model file not found: {model_path}"
    
    model_type = get_model_type(model_path)
    
    if model_type == "transfer":
        expected_shape = config.img_size_transfer + (3,)
    elif model_type == "cnn":
        expected_shape = config.img_size_cnn + (1,)
    else:
        return False, "Unknown model type"
    
    return True, f"Valid {model_type} model with input shape {expected_shape}"

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         labels: List[str], save_path: Optional[str] = None) -> None:
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_training_history(history: Dict[str, List[float]], 
                         model_type: str = "CNN",
                         save_path: Optional[str] = None) -> None:
    """Plot comprehensive training history"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot Accuracy
    axes[0, 0].plot(history['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    axes[0, 0].plot(history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 0].set_title(f'Model Accuracy - {model_type}', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Accuracy', fontsize=12)
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim([0, 1])
    
    # Plot Loss
    axes[0, 1].plot(history['loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 1].plot(history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 1].set_title(f'Model Loss - {model_type}', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Loss', fontsize=12)
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot train-val accuracy difference
    axes[1, 0].plot(np.array(history['accuracy']) - np.array(history['val_accuracy']), 
                    'g-', linewidth=2)
    axes[1, 0].set_title('Train - Validation Accuracy Difference', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Difference', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=0, color='r', linestyle='--')
    
    # Plot learning rate if available
    if 'lr' in history:
        axes[1, 1].plot(history['lr'], 'purple', linewidth=2)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                       ha='center', va='center', transform=axes[1, 1].transAxes,
                       fontsize=14)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def preprocess_image(image_path: str, target_size: Tuple[int, int], 
                   color_mode: str = 'rgb') -> np.ndarray:
    """Preprocess image for model prediction"""
    try:
        img = load_img(image_path, target_size=target_size, color_mode=color_mode)
        img_array = img_to_array(img)
        img_array = img_array / 255.0  # Normalize to [0,1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    except Exception as e:
        raise ValueError(f"Error preprocessing image {image_path}: {str(e)}")

def draw_emotion_box(frame: np.ndarray, x: int, y: int, w: int, h: int, 
                   emotion: str, confidence: float, color: Tuple[int, int, int]) -> np.ndarray:
    """Draw emotion detection box on frame"""
    # Draw face rectangle
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    # Background text
    text = f"{emotion.upper()} ({confidence:.1f}%)"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y-35), (x+text_w+10, y-5), color, -1)
    
    # Text
    cv2.putText(frame, text, (x+5, y-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Confidence bar
    bar_width = int(w * (confidence / 100))
    cv2.rectangle(frame, (x, y+h+5), (x+bar_width, y+h+15), color, -1)
    cv2.rectangle(frame, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1)
    
    return frame

def get_emotion_color(emotion: str) -> Tuple[int, int, int]:
    """Get color for emotion visualization"""
    color_map = {
        'angry': (0, 0, 255),      # Red
        'disgust': (0, 255, 255),  # Yellow
        'fear': (255, 0, 255),     # Magenta
        'happy': (0, 255, 0),      # Green
        'neutral': (255, 255, 0),  # Cyan
        'sad': (255, 0, 0),        # Blue
        'surprise': (255, 165, 0)  # Orange
    }
    return color_map.get(emotion, (0, 255, 0))

def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, 
                              labels: List[str]) -> None:
    """Print detailed classification report"""
    print("\n" + "="*60)
    print("📊 CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=labels))
    print("="*60)