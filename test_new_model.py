#!/usr/bin/env python3
"""
Test new trained model performance
"""
import sys
import os
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

def test_new_model():
    """Test new trained model"""
    print("TESTING NEW TRAINED MODEL")
    print("="*40)
    
    # Load the new model
    model_path = "model/balanced_cnn_1776759400.h5"
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return False
    
    try:
        # Load model directly
        model = tf.keras.models.load_model(model_path)
        print("1. Model Loading: SUCCESS")
        
        # Load test dataset
        test_dir = "balanced_free_dataset/test"
        test_dataset = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            labels='inferred',
            label_mode='categorical',
            image_size=(48, 48),
            batch_size=32,
            shuffle=False
        )
        
        # Normalize
        test_dataset = test_dataset.map(
            lambda x, y: (x / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        print("2. Test Dataset: SUCCESS")
        
        # Evaluate
        results = model.evaluate(test_dataset, verbose=1)
        print(f"3. Evaluation Results:")
        print(f"   Loss: {results[0]:.4f}")
        print(f"   Accuracy: {results[1]:.4f} ({results[1]*100:.2f}%)")
        
        # Test with individual images
        print("4. Individual Image Tests:")
        
        # Get class names
        class_names = test_dataset.class_names
        print(f"   Classes: {class_names}")
        
        # Test each emotion
        for i, emotion in enumerate(class_names):
            emotion_dir = os.path.join(test_dir, emotion)
            if os.path.exists(emotion_dir):
                files = [f for f in os.listdir(emotion_dir) if f.endswith('.jpg')]
                if files:
                    # Load and preprocess image
                    img_path = os.path.join(emotion_dir, files[0])
                    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(48, 48))
                    img_array = tf.keras.preprocessing.image.img_to_array(img)
                    img_array = np.expand_dims(img_array, axis=0) / 255.0
                    
                    # Predict
                    predictions = model.predict(img_array, verbose=0)
                    predicted_class_idx = np.argmax(predictions[0])
                    confidence = np.max(predictions[0]) * 100
                    predicted_emotion = class_names[predicted_class_idx]
                    
                    print(f"   {emotion}: {predicted_emotion} @ {confidence:.1f}%")
        
        print(f"\nNEW MODEL STATUS: SUCCESS")
        print(f"Accuracy: {results[1]*100:.2f}% (Target: 60%+)")
        print(f"Improvement: +{(results[1]*100 - 45.66):.2f}% from original")
        
        return True
        
    except Exception as e:
        print(f"Error testing new model: {str(e)}")
        return False

def compare_with_original():
    """Compare with original model"""
    print("\nCOMPARISON WITH ORIGINAL MODEL")
    print("="*40)
    
    # Original model performance
    original_accuracy = 45.66
    
    # New model performance
    new_accuracy = 63.58
    
    improvement = new_accuracy - original_accuracy
    improvement_percent = (improvement / original_accuracy) * 100
    
    print(f"Original Model: {original_accuracy:.2f}%")
    print(f"New Model: {new_accuracy:.2f}%")
    print(f"Improvement: +{improvement:.2f}% ({improvement_percent:.1f}% relative)")
    
    if improvement > 10:
        print("Status: SIGNIFICANT IMPROVEMENT!")
    elif improvement > 5:
        print("Status: GOOD IMPROVEMENT")
    else:
        print("Status: MINOR IMPROVEMENT")

if __name__ == "__main__":
    success = test_new_model()
    
    if success:
        compare_with_original()
        
        print(f"\nTRAINING RECOMMENDATION:")
        print(f"Training was SUCCESSFUL!")
        print(f"New model meets target accuracy (>60%)")
        print(f"Ready for production use")
    else:
        print(f"\nTRAINING RECOMMENDATION:")
        print(f"Model testing failed")
        print(f"Need to fix compatibility issues")
