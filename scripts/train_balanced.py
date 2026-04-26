#!/usr/bin/env python3
"""
Simple training script for balanced dataset
"""
import sys
import os
import numpy as np
import tensorflow as tf
from pathlib import Path
import time

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import EmotionPredictor
from configs.settings import get_model_config

class BalancedDatasetTrainer:
    """Trainer for balanced dataset"""
    
    def __init__(self, dataset_dir: str = r"C:\Users\niluh\dataset_merged"):
        """Initialize trainer"""
        self.dataset_dir = dataset_dir
        self.config = get_model_config()
        self.emotion_labels = self.config.emotion_labels
        self.img_size = self.config.img_size_cnn
        
        print("Balanced Dataset Trainer Initialized")
        print(f"Dataset: {dataset_dir}")
        print(f"Emotions: {self.emotion_labels}")
        print(f"Image Size: {self.img_size}")
    
    def load_balanced_dataset(self):
        """Load balanced dataset"""
        print("Loading balanced dataset...")
        
        train_dir = os.path.join(self.dataset_dir, "train")
        
        if not os.path.exists(train_dir):
            print(f"Training directory not found: {train_dir}")
            return None, None
        
        # Load data using TensorFlow data pipeline
        train_dataset = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels='inferred',
            label_mode='categorical',
            image_size=self.img_size,
            batch_size=32,
            shuffle=True,
            seed=42
        )
        
        # Normalize pixel values
        train_dataset = train_dataset.map(
            lambda x, y: (x / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Configure for performance
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
        
        print(f"Dataset loaded successfully")
        return train_dataset, None
    
    def create_cnn_model(self):
        """Create CNN model for emotion detection"""
        print("Creating CNN model...")
        
        model = tf.keras.Sequential([
            # Input layer
            tf.keras.layers.Input(shape=(*self.img_size, 3)),
            
            # First convolutional block
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Second convolutional block
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Third convolutional block
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Fourth convolutional block
            tf.keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Flatten and dense layers
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            
            # Output layer
            tf.keras.layers.Dense(len(self.emotion_labels), activation='softmax')
        ])
        
        return model
    
    def train_model(self, epochs: int = 50):
        """Train the model"""
        print(f"Starting training for {epochs} epochs...")
        
        # Load dataset
        train_dataset, val_dataset = self.load_balanced_dataset()
        if train_dataset is None:
            print("Failed to load dataset")
            return None
        
        # Create model
        model = self.create_cnn_model()
        
        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        model.summary()
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='loss',
                patience=10,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        start_time = time.time()
        
        history = model.fit(
            train_dataset,
            epochs=epochs,
            validation_data=val_dataset,
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        print(f"Training completed in {training_time:.2f} seconds")
        
        # Save model
        model_path = f"model/balanced_cnn_{int(time.time())}.h5"
        model.save(model_path)
        print(f"Model saved to: {model_path}")
        
        return model, history, model_path
    
    def evaluate_model(self, model, model_path: str):
        """Evaluate trained model"""
        print("Evaluating model...")
        
        # Load test dataset
        test_dir = os.path.join(self.dataset_dir, "test")
        
        if not os.path.exists(test_dir):
            print("Test directory not found")
            return
        
        # Load test data
        test_dataset = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            labels='inferred',
            label_mode='categorical',
            image_size=self.img_size,
            batch_size=32,
            shuffle=False
        )
        
        # Normalize
        test_dataset = test_dataset.map(
            lambda x, y: (x / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Evaluate
        results = model.evaluate(test_dataset, verbose=1)
        
        print(f"Test Results:")
        print(f"  Loss: {results[0]:.4f}")
        print(f"  Accuracy: {results[1]:.4f} ({results[1]*100:.2f}%)")
        
        # Create predictor for testing
        predictor = EmotionPredictor(model_path, self.config.__dict__)
        
        # Test with sample images
        print("\nTesting with sample images:")
        for emotion in self.emotion_labels:
            emotion_dir = os.path.join(test_dir, emotion)
            if os.path.exists(emotion_dir):
                files = [f for f in os.listdir(emotion_dir) if f.endswith('.jpg')]
                if files:
                    test_image = os.path.join(emotion_dir, files[0])
                    try:
                        result = predictor.predict(test_image)
                        print(f"  {emotion}: {result['predicted_emotion']} @ {result['confidence']:.1f}%")
                    except Exception as e:
                        print(f"  {emotion}: Error - {str(e)}")
        
        return results

def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train model on balanced dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default=r'C:\Users\niluh\dataset_merged',
        help='Balanced dataset directory'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = BalancedDatasetTrainer(args.dataset_dir)
    
    # Train model
    model, history, model_path = trainer.train_model(args.epochs)
    
    if model is not None:
        # Evaluate model
        results = trainer.evaluate_model(model, model_path)
        
        print(f"\nTraining Summary:")
        print(f"  Model: {model_path}")
        print(f"  Test Accuracy: {results[1]*100:.2f}%")
        print(f"  Target: 60%+")
        print(f"  Status: {'SUCCESS' if results[1] > 0.6 else 'NEEDS_IMPROVEMENT'}")
    else:
        print("Training failed")

if __name__ == "__main__":
    main()
