"""
Robust emotion detection with multi-pose and lighting handling
"""
import cv2
import numpy as np
import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import time
import mediapipe as mp

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.ensemble import EnsemblePredictor, create_ensemble_predictor
from core.utils import EmotionPredictor
from configs.settings import get_model_config, get_webcam_config

class RobustEmotionDetector:
    """Robust emotion detection with multi-pose and lighting handling"""
    
    def __init__(self, model_paths: List[str] = None, config: Dict[str, Any] = None):
        """
        Initialize robust detector
        
        Args:
            model_paths: List of model paths for ensemble
            config: Configuration dictionary
        """
        self.config = config or get_model_config().__dict__
        self.webcam_config = get_webcam_config()
        
        # Initialize ensemble predictor
        if model_paths:
            self.ensemble = EnsemblePredictor(model_paths, self.config)
        else:
            self.ensemble = create_ensemble_predictor()
        
        # Initialize face detectors for different poses
        self.face_detectors = self._initialize_face_detectors()
        
        # Lighting compensation
        self.lighting_compensator = LightingCompensator()
        
        # Pose estimator
        self.pose_estimator = PoseEstimator()
        
        # Prediction history
        self.prediction_history = []
        self.confidence_history = []
        
        print("🎭 Robust Emotion Detector initialized")
        print(f"   🤖 Models: {len(self.ensemble.models)}")
        print(f"   👥 Face detectors: {len(self.face_detectors)}")
    
    def _initialize_face_detectors(self) -> Any:
        """Initialize MediaPipe face detection for highly robust detection"""
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            base_options = python.BaseOptions(model_asset_path='model/blaze_face_short_range.tflite')
            options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=self.webcam_config.confidence_threshold)
            detector = vision.FaceDetector.create_from_options(options)
            print("✅ MediaPipe face detector initialized")
            return detector
        except Exception as e:
            print(f"❌ Failed to initialize MediaPipe: {str(e)}")
            return None
    
    def detect_faces_robust(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, str]]:
        """
        Detect faces using MediaPipe
        
        Args:
            frame: Input frame
            
        Returns:
            List of (x, y, w, h, detector_type) tuples
        """
        faces = []
        if self.face_detectors is None:
            return faces
            
        # Apply lighting compensation
        compensated_frame = self.lighting_compensator.compensate(frame)
        
        # MediaPipe requires RGB images
        rgb_frame = cv2.cvtColor(compensated_frame, cv2.COLOR_BGR2RGB)
        
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.face_detectors.detect(mp_image)
            
            if results.detections:
                ih, iw, _ = frame.shape
                for detection in results.detections:
                    bbox = detection.bounding_box
                    x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
                    
                    # Ensure coordinates are within image bounds
                    x, y = max(0, x), max(0, y)
                    w, h = min(w, iw - x), min(h, ih - y)
                    
                    if w > 0 and h > 0:
                        faces.append((x, y, w, h, 'mediapipe'))
        except Exception as e:
            print(f"❌ MediaPipe detection failed: {str(e)}")
            
        return faces
    
    def predict_emotion_robust(self, face_roi: np.ndarray, 
                             pose_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict emotion with robust handling
        
        Args:
            face_roi: Face region of interest
            pose_info: Pose information
            
        Returns:
            Robust emotion prediction
        """
        try:
            # Preprocess face ROI
            processed_roi = self._preprocess_face_roi(face_roi, pose_info)
            
            # Save temporarily for prediction
            temp_path = f"temp_face_{int(time.time())}.jpg"
            cv2.imwrite(temp_path, processed_roi)
            
            # Make ensemble prediction
            prediction = self.ensemble.predict_ensemble(temp_path, 'weighted_voting')
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            # Add pose and lighting info
            prediction['pose_info'] = pose_info
            prediction['lighting_info'] = self.lighting_compensator.analyze_lighting(face_roi)
            
            return prediction
            
        except Exception as e:
            print(f"❌ Emotion prediction failed: {str(e)}")
            return {
                'predicted_emotion': 'unknown',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _preprocess_face_roi(self, face_roi: np.ndarray, 
                           pose_info: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess face ROI based on pose and lighting
        
        Args:
            face_roi: Face region
            pose_info: Pose information
            
        Returns:
            Preprocessed face ROI
        """
        # Apply histogram equalization for lighting normalization
        if len(face_roi.shape) == 3:
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YUV)
            face_roi[:,:,0] = cv2.equalizeHist(face_roi[:,:,0])
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_YUV2BGR)
        else:
            face_roi = cv2.equalizeHist(face_roi)
        
        # Apply pose-specific preprocessing
        if pose_info.get('is_profile', False):
            # For profile faces, apply additional processing
            face_roi = cv2.GaussianBlur(face_roi, (3, 3), 0)
        
        # Denoising
        face_roi = cv2.fastNlMeansDenoisingColored(face_roi, None, 10, 10, 7, 21)
        
        return face_roi
    
    def smooth_predictions(self, prediction: Dict[str, Any], 
                       window_size: int = 5) -> Dict[str, Any]:
        """
        Smooth predictions over time
        
        Args:
            prediction: Current prediction
            window_size: Smoothing window size
            
        Returns:
            Smoothed prediction
        """
        # Add to history
        self.prediction_history.append(prediction)
        self.confidence_history.append(prediction['confidence'])
        
        # Keep only recent predictions
        if len(self.prediction_history) > window_size:
            self.prediction_history.pop(0)
            self.confidence_history.pop(0)
        
        if len(self.prediction_history) < window_size:
            return prediction
        
        # Find most common emotion in window
        emotions = [p['predicted_emotion'] for p in self.prediction_history]
        emotion_counts = {}
        for emotion in emotions:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # Get most common emotion
        if emotion_counts:
            most_common_emotion = max(emotion_counts.keys(), 
                                    key=lambda k: emotion_counts[k])
            
            # Get average confidence for most common emotion
            confidences = [p['confidence'] for p in self.prediction_history 
                          if p['predicted_emotion'] == most_common_emotion]
            
            if confidences:
                avg_confidence = np.mean(confidences)
                
                # Create smoothed prediction
                smoothed_prediction = prediction.copy()
                smoothed_prediction['predicted_emotion'] = most_common_emotion
                smoothed_prediction['confidence'] = avg_confidence
                smoothed_prediction['is_smoothed'] = True
                smoothed_prediction['window_size'] = len(self.prediction_history)
                
                return smoothed_prediction
        
        return prediction
    
    def process_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Process single frame for emotion detection
        
        Args:
            frame: Input frame
            
        Returns:
            List of face emotion predictions
        """
        # Detect faces
        faces = self.detect_faces_robust(frame)
        
        results = []
        
        for (x, y, w, h, detector_type) in faces:
            try:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                # Estimate pose
                pose_info = self.pose_estimator.estimate_pose(face_roi, detector_type)
                
                # Predict emotion
                prediction = self.predict_emotion_robust(face_roi, pose_info)
                
                # Add bounding box info
                prediction['bbox'] = (x, y, w, h)
                prediction['detector_type'] = detector_type
                prediction['pose_info'] = pose_info
                
                # Smooth prediction
                smoothed_prediction = self.smooth_predictions(prediction)
                
                results.append(smoothed_prediction)
                
            except Exception as e:
                print(f"❌ Error processing face: {str(e)}")
                continue
        
        return results

class LightingCompensator:
    """Lighting condition compensation"""
    
    def __init__(self):
        """Initialize lighting compensator"""
        self.brightness_history = []
    
    def compensate(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply lighting compensation
        
        Args:
            frame: Input frame
            
        Returns:
            Compensated frame
        """
        # Analyze current lighting
        brightness = self._analyze_brightness(frame)
        self.brightness_history.append(brightness)
        
        # Keep only recent history
        if len(self.brightness_history) > 10:
            self.brightness_history.pop(0)
        
        # Apply compensation based on lighting conditions
        if brightness < 50:  # Dark conditions
            frame = self._compensate_dark(frame)
        elif brightness > 200:  # Bright conditions
            frame = self._compensate_bright(frame)
        
        return frame
    
    def _analyze_brightness(self, frame: np.ndarray) -> float:
        """Analyze frame brightness"""
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        return np.mean(gray)
    
    def _compensate_dark(self, frame: np.ndarray) -> np.ndarray:
        """Compensate dark conditions"""
        # Increase brightness and contrast
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)
        
        # Apply gamma correction
        gamma = 0.8
        frame = np.power(frame / 255.0, gamma) * 255.0
        frame = np.uint8(frame)
        
        return frame
    
    def _compensate_bright(self, frame: np.ndarray) -> np.ndarray:
        """Compensate bright conditions"""
        # Decrease brightness
        frame = cv2.convertScaleAbs(frame, alpha=0.8, beta=-20)
        
        return frame
    
    def analyze_lighting(self, face_roi: np.ndarray) -> Dict[str, Any]:
        """Analyze lighting conditions of face ROI"""
        if len(face_roi.shape) == 3:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi
        
        brightness = np.mean(gray)
        contrast = np.std(gray)
        
        # Classify lighting conditions
        if brightness < 50:
            condition = "dark"
        elif brightness > 200:
            condition = "bright"
        else:
            condition = "normal"
        
        if contrast < 20:
            contrast_level = "low"
        elif contrast > 80:
            contrast_level = "high"
        else:
            contrast_level = "normal"
        
        return {
            'brightness': brightness,
            'contrast': contrast,
            'condition': condition,
            'contrast_level': contrast_level
        }

class PoseEstimator:
    """Pose estimation for face detection"""
    
    def __init__(self):
        """Initialize pose estimator"""
        pass
    
    def estimate_pose(self, face_roi: np.ndarray, detector_type: str) -> Dict[str, Any]:
        """
        Estimate face pose
        
        Args:
            face_roi: Face region of interest
            detector_type: Type of detector used
            
        Returns:
            Pose information
        """
        # Simple pose estimation based on detector type
        if detector_type == 'profile':
            return {
                'is_profile': True,
                'is_frontal': False,
                'yaw_angle': 45 if face_roi.shape[1] > face_roi.shape[0] else -45,
                'confidence': 0.7
            }
        elif detector_type == 'frontal':
            return {
                'is_profile': False,
                'is_frontal': True,
                'yaw_angle': 0,
                'confidence': 0.9
            }
        else:
            # For alternative detector, estimate based on face proportions
            h, w = face_roi.shape[:2]
            aspect_ratio = w / h
            
            if aspect_ratio > 1.2:
                return {
                    'is_profile': True,
                    'is_frontal': False,
                    'yaw_angle': 30,
                    'confidence': 0.6
                }
            else:
                return {
                    'is_profile': False,
                    'is_frontal': True,
                    'yaw_angle': 0,
                    'confidence': 0.8
                }

def create_robust_detector(model_paths: List[str] = None) -> RobustEmotionDetector:
    """
    Create robust emotion detector
    
    Args:
        model_paths: List of model paths
        
    Returns:
        Configured robust detector
    """
    return RobustEmotionDetector(model_paths)
