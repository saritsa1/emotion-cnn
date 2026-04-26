#!/usr/bin/env python3
"""
Fast and smooth real-time emotion detection
"""
import cv2
import numpy as np
import sys
import os
import time
from pathlib import Path
from collections import deque
import mediapipe as mp

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import EmotionPredictor
from configs.settings import get_model_config

class FastWebcamDetector:
    """Optimized fast webcam detector"""
    
    def __init__(self, model_path: str = "model/model.h5"):
        """Initialize fast detector"""
        self.config = get_model_config()
        self.predictor = EmotionPredictor(model_path, self.config.__dict__)
        self.emotion_labels = self.config.emotion_labels
        
        # Fast face detection using MediaPipe
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            base_options = python.BaseOptions(model_asset_path='model/blaze_face_short_range.tflite')
            options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.5)
            self.face_detector = vision.FaceDetector.create_from_options(options)
        except Exception as e:
            print(f"❌ Failed to initialize MediaPipe: {str(e)}")
            self.face_detector = None
        
        # Performance settings
        self.process_every_n_frames = 3  # Process every 3rd frame
        self.frame_count = 0
        self.last_prediction = None
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.fps_display = 0
        
        print("Fast Webcam Detector Initialized")
        print(f"Model: {model_path}")
        print(f"Processing every {self.process_every_n_frames} frames")
    
    def detect_faces_fast(self, frame):
        """Fast face detection using MediaPipe Tasks API"""
        faces = []
        if not self.face_detector:
            return faces
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.face_detector.detect(mp_image)
        
        if results.detections:
            ih, iw, _ = frame.shape
            for detection in results.detections:
                bbox = detection.bounding_box
                x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
                
                x, y = max(0, x), max(0, y)
                w, h = min(w, iw - x), min(h, ih - y)
                
                if w > 0 and h > 0:
                    faces.append((x, y, w, h))
                    
        return faces
    
    def process_frame_fast(self, frame):
        """Process frame with optimization and detailed display"""
        self.frame_count += 1
        self.fps_frame_count += 1
        
        # Update FPS display
        if self.fps_frame_count >= 30:
            self.fps_display = 30 / (time.time() - self.fps_start_time)
            self.fps_start_time = time.time()
            self.fps_frame_count = 0
        
        # Mirror frame for natural webcam feel (like mirror)
        frame = cv2.flip(frame, 1)
        
        # Detect faces
        faces = self.detect_faces_fast(frame)
        
        # Process prediction only every N frames
        if self.frame_count % self.process_every_n_frames == 0 and len(faces) > 0:
            try:
                # Use first face for prediction (fast)
                x, y, w, h = faces[0]
                face_roi = frame[y:y+h, x:x+w]
                
                # Predict directly from memory (RAM) instead of saving to disk
                result = self.predictor.predict_from_array(face_roi)
                self.last_prediction = result
                    
            except Exception as e:
                print(f"Error: {str(e)}")
                self.last_prediction = None
        
        # Draw detailed results
        for (x, y, w, h) in faces:
            # Use last prediction
            if self.last_prediction:
                emotion = self.last_prediction['predicted_emotion']
                confidence = self.last_prediction['confidence']
                all_emotions = self.last_prediction.get('all_emotions', {})
                
                # Color based on confidence
                if confidence > 60:
                    color = (0, 255, 0)  # Green
                    color_text = (0, 200, 0)
                elif confidence > 40:
                    color = (0, 255, 255)  # Yellow
                    color_text = (0, 200, 200)
                else:
                    color = (0, 0, 255)  # Red
                    color_text = (0, 0, 200)
                
                # Draw face rectangle (thicker for visibility)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Draw main emotion text with background
                text = f"{emotion.upper()} ({confidence:.1f}%)"
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                cv2.rectangle(frame, (x, y-35), (x+text_size[0]+10, y-5), (0, 0, 0), -1)
                cv2.putText(frame, text, (x+5, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_text, 2)
                
                # Draw all emotions percentages (like robust version)
                y_offset = y + h + 25
                for i, (emo, conf) in enumerate(all_emotions.items()):
                    if conf > 5:  # Only show emotions with >5% confidence
                        emo_text = f"{emo}: {conf:.1f}%"
                        cv2.putText(frame, emo_text, (x, y_offset + i*20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Draw processing indicator
                if self.frame_count % self.process_every_n_frames == 0:
                    cv2.putText(frame, "PROCESSING...", (x, y-55), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw FPS and system info (top left)
        cv2.putText(frame, f"FPS: {self.fps_display:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Process Every: {self.process_every_n_frames} frames", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw face count (top right)
        cv2.putText(frame, f"Faces: {len(faces)}", (frame.shape[1]-120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw instructions (bottom)
        cv2.putText(frame, "Press 'q' to quit | 's' to snapshot | 'c' to clear", 
                   (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self, camera_id=0):
        """Run fast webcam detection"""
        # Initialize webcam with lower resolution for speed
        cap = cv2.VideoCapture(camera_id)
        
        # Set lower resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print(f"Cannot open camera {camera_id}")
            return
        
        print("Fast Webcam Started!")
        print("Press 'q' to quit")
        print("Press 's' to save snapshot")
        print("Press 'c' to clear last prediction")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Failed to capture frame")
                break
            
            # Process frame
            processed_frame = self.process_frame_fast(frame)
            
            # Show frame
            cv2.imshow('Fast Emotion Detection', processed_frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # ESC
                break
            elif key == ord('s'):  # Save snapshot
                timestamp = int(time.time())
                cv2.imwrite(f"snapshot_{timestamp}.jpg", processed_frame)
                print(f"Snapshot saved: snapshot_{timestamp}.jpg")
            elif key == ord('c'):  # Clear prediction
                self.last_prediction = None
                print("Prediction cleared")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Fast webcam stopped")

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Fast real-time emotion detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Camera device ID'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='model/model.h5',
        help='Model path'
    )
    
    parser.add_argument(
        '--process-every',
        type=int,
        default=3,
        help='Process every N frames'
    )
    
    args = parser.parse_args()
    
    # Create detector
    detector = FastWebcamDetector(args.model)
    detector.process_every_n_frames = args.process_every
    
    # Run detection
    detector.run(args.camera_id)

if __name__ == "__main__":
    main()
