#!/usr/bin/env python3
"""
Real-time emotion detection using webcam
"""
import cv2
import numpy as np
import sys
import os
from pathlib import Path
from collections import deque
import time

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.models import EmotionCNN, TransferLearningModel
from core.utils import EmotionPredictor
from configs.settings import get_model_config, get_webcam_config

def main():
    """Main webcam emotion detection"""
    print("🎭 Real-time Emotion Detection")
    print("="*50)
    
    # Get configurations
    model_config = get_model_config()
    webcam_config = get_webcam_config()
    
    # Try to load model
    model_paths = [
        os.path.join(model_config.model_dir, "model_transfer.h5"),
        os.path.join(model_config.model_dir, "model.h5"),
        os.path.join(model_config.model_dir, "best_model_transfer.h5")
    ]
    
    model = None
    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                predictor = EmotionPredictor(model_path, model_config.__dict__)
                print(f"✅ Model loaded: {model_path}")
                model = predictor
                break
            except Exception as e:
                print(f"❌ Error loading {model_path}: {str(e)}")
                continue
    
    if model is None:
        print("❌ No valid model found!")
        print("Available models:")
        for model_path in model_paths:
            if os.path.exists(model_path):
                print(f"   ✅ {model_path}")
            else:
                print(f"   ❌ {model_path}")
        return
    
    # Initialize face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + webcam_config.cascade_path
    )
    
    # Initialize webcam
    cap = cv2.VideoCapture(webcam_config.camera_id)
    
    if not cap.isOpened():
        print(f"❌ Cannot open camera {webcam_config.camera_id}")
        return
    
    print(f"📹 Starting webcam detection...")
    print(f"   Camera: {webcam_config.camera_id}")
    print(f"   Resolution: {webcam_config.display_size}")
    print(f"   Press 'q' to quit")
    
    # Prediction buffer for smoothing
    predictions_buffer = deque(maxlen=webcam_config.buffer_size)
    confidence_buffer = deque(maxlen=webcam_config.buffer_size)
    
    # FPS calculation
    fps_start_time = time.time()
    fps_frame_count = 0
    fps_display = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to capture frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=webcam_config.scale_factor,
            minNeighbors=webcam_config.min_neighbors,
            minSize=webcam_config.min_face_size
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            try:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                # Make prediction
                result = model.predict_from_pil_image(
                    Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
                )
                
                # Add to buffer for smoothing
                predictions_buffer.append(result['predicted_class'])
                confidence_buffer.append(result['confidence'])
                
                # Get smoothed prediction
                if len(predictions_buffer) == webcam_config.buffer_size:
                    # Most common emotion in buffer
                    smoothed_class = max(set(predictions_buffer), 
                                      key=predictions_buffer.count)
                    avg_confidence = np.mean(confidence_buffer)
                    
                    emotion_name = model_config.emotion_labels[smoothed_class]
                    
                    # Check confidence threshold
                    if avg_confidence >= webcam_config.confidence_threshold * 100:
                        color = (0, 255, 0)  # Green for high confidence
                    else:
                        color = (0, 0, 255)  # Red for low confidence
                    
                    # Draw emotion box
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Background text
                    text = f"{emotion_name.upper()} ({avg_confidence:.1f}%)"
                    (text_w, text_h), _ = cv2.getTextSize(
                        text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(frame, (x, y-35), (x+text_w+10, y-5), color, -1)
                    cv2.putText(frame, text, (x+5, y-12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Confidence bar
                    bar_width = int(w * (avg_confidence / 100))
                    cv2.rectangle(frame, (x, y+h+5), (x+bar_width, y+h+15), color, -1)
                    cv2.rectangle(frame, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1)
                else:
                    # Default box for no prediction
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
            except Exception as e:
                print(f"❌ Error processing face: {str(e)}")
                continue
        
        # Calculate and display FPS
        fps_frame_count += 1
        if fps_frame_count >= 30:  # Update FPS every 30 frames
            fps_end_time = time.time()
            fps = 30 / (fps_end_time - fps_start_time)
            fps_display = fps
            fps_frame_count = 0
            fps_start_time = fps_end_time
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps_display:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Emotion Detection', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("👋 Webcam detection stopped")

if __name__ == "__main__":
    main()
