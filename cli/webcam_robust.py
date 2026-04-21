#!/usr/bin/env python3
"""
Robust real-time emotion detection with ensemble and multi-pose handling
"""
import cv2
import numpy as np
import sys
import os
from pathlib import Path
from collections import deque
import time
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.robust_detection import create_robust_detector
from configs.settings import get_model_config, get_webcam_config

def main():
    """Main robust webcam emotion detection"""
    parser = argparse.ArgumentParser(
        description="Robust real-time emotion detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--model-dir', type=str, default='model',
                    help='Directory containing trained models')
    parser.add_argument('--ensemble-method', 
                    choices=['voting', 'weighted_voting', 'averaging', 'stacking'],
                    default='weighted_voting',
                    help='Ensemble method for prediction')
    parser.add_argument('--uncertainty', action='store_true',
                    help='Show prediction uncertainty')
    parser.add_argument('--smoothing-window', type=int, default=5,
                    help='Prediction smoothing window size')
    parser.add_argument('--confidence-threshold', type=float, default=0.5,
                    help='Minimum confidence threshold')
    parser.add_argument('--camera-id', type=int, default=0,
                    help='Camera device ID')
    
    args = parser.parse_args()
    
    print("🎭 Robust Real-time Emotion Detection")
    print("="*60)
    
    # Get configurations
    model_config = get_model_config()
    webcam_config = get_webcam_config()
    
    # Override config with CLI arguments
    webcam_config.camera_id = args.camera_id
    webcam_config.confidence_threshold = args.confidence_threshold
    
    # Create robust detector
    try:
        detector = create_robust_detector()
        print("✅ Robust detector initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize detector: {str(e)}")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(webcam_config.camera_id)
    
    if not cap.isOpened():
        print(f"❌ Cannot open camera {webcam_config.camera_id}")
        return
    
    # Set webcam properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, webcam_config.display_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, webcam_config.display_size[1])
    cap.set(cv2.CAP_PROP_FPS, webcam_config.fps_target)
    
    print(f"📹 Starting robust webcam detection...")
    print(f"   Camera: {webcam_config.camera_id}")
    print(f"   Resolution: {webcam_config.display_size}")
    print(f"   FPS Target: {webcam_config.fps_target}")
    print(f"   Ensemble Method: {args.ensemble_method}")
    print(f"   Confidence Threshold: {webcam_config.confidence_threshold}")
    print(f"   Smoothing Window: {args.smoothing_window}")
    print(f"   Press 'q' to quit")
    
    # Performance metrics
    fps_start_time = time.time()
    fps_frame_count = 0
    fps_display = 0
    
    # Statistics
    total_faces = 0
    confident_predictions = 0
    emotion_counts = {}
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to capture frame")
            break
        
        # Process frame with robust detection
        results = detector.process_frame(frame)
        
        # Draw results on frame
        for result in results:
            try:
                x, y, w, h = result['bbox']
                
                # Get color based on confidence
                confidence = result['confidence']
                if confidence >= webcam_config.confidence_threshold * 100:
                    color = (0, 255, 0)  # Green for high confidence
                    confident_predictions += 1
                else:
                    color = (0, 0, 255)  # Red for low confidence
                
                # Draw face rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Prepare text
                emotion = result['predicted_emotion']
                is_smoothed = result.get('is_smoothed', False)
                
                if is_smoothed:
                    text = f"{emotion.upper()} ({confidence:.1f}%) [S]"
                    text_color = (255, 255, 255)  # White for smoothed
                else:
                    text = f"{emotion.upper()} ({confidence:.1f}%)"
                    text_color = (0, 0, 0)  # Black for new
                
                # Background text
                (text_w, text_h), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x, y-35), (x+text_w+10, y-5), color, -1)
                cv2.putText(frame, text, (x+5, y-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
                
                # Confidence bar
                bar_width = int(w * (confidence / 100))
                cv2.rectangle(frame, (x, y+h+5), (x+bar_width, y+h+15), color, -1)
                cv2.rectangle(frame, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1)
                
                # Show uncertainty if requested
                if args.uncertainty and 'all_emotions' in result:
                    # Calculate entropy uncertainty
                    probs = np.array(list(result['all_emotions'].values())) / 100.0
                    entropy = -np.sum(probs * np.log2(probs + 1e-8))
                    max_entropy = np.log2(len(result['all_emotions']))
                    normalized_entropy = entropy / max_entropy
                    
                    # Show uncertainty indicator
                    if normalized_entropy > 0.5:
                        uncertainty_text = "HIGH UNCERTAINTY"
                        uncertainty_color = (0, 0, 255)  # Red
                    elif normalized_entropy > 0.3:
                        uncertainty_text = "MED UNCERTAINTY"
                        uncertainty_color = (0, 165, 255)  # Orange
                    else:
                        uncertainty_text = "LOW UNCERTAINTY"
                        uncertainty_color = (0, 255, 0)  # Green
                    
                    cv2.putText(frame, uncertainty_text, (x, y-50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, uncertainty_color, 1)
                
                # Show pose info if available
                if 'pose_info' in result:
                    pose_info = result['pose_info']
                    pose_text = f"Pose: {pose_info.get('is_frontal', False) and 'Frontal' or 'Profile'}"
                    cv2.putText(frame, pose_text, (x, y+h+25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Show lighting info if available
                if 'lighting_info' in result:
                    lighting_info = result['lighting_info']
                    lighting_text = f"Light: {lighting_info.get('condition', 'unknown')}"
                    cv2.putText(frame, lighting_text, (x, y+h+40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Update statistics
                total_faces += 1
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
                
            except Exception as e:
                print(f"❌ Error drawing result: {str(e)}")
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
        
        # Display statistics
        cv2.putText(frame, f"Faces: {len(results)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if total_faces > 0:
            confidence_rate = (confident_predictions / total_faces) * 100
            cv2.putText(frame, f"Confident: {confidence_rate:.1f}%", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Robust Emotion Detection', frame)
        
        # Check for quit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # ESC key
            break
    
    # Print final statistics
    print(f"\n📊 Session Statistics:")
    print(f"   Total faces detected: {total_faces}")
    print(f"   Confident predictions: {confident_predictions}")
    print(f"   Confidence rate: {(confident_predictions/max(total_faces,1)*100):.1f}%")
    
    if emotion_counts:
        print(f"\n📈 Emotion Distribution:")
        sorted_emotions = sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)
        for emotion, count in sorted_emotions:
            percentage = (count / total_faces) * 100
            print(f"   {emotion:10s}: {count:4d} ({percentage:5.1f}%)")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Robust webcam detection stopped")

if __name__ == "__main__":
    main()
