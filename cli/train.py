#!/usr/bin/env python3
"""
Command-line interface for training emotion detection models
"""
import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import DataProcessor, VisualizationUtils, EmotionPredictor
from configs.settings import get_model_config
import tensorflow as tf

def train_cnn(args):
    """Train custom CNN model"""
    print("🚀 Training Custom CNN Model")
    print("="*50)
    
    # Get configuration
    config = get_model_config()
    
    # Update config with CLI arguments
    if args.epochs:
        config.epochs_cnn = args.epochs
    if args.batch_size:
        config.batch_size_cnn = args.batch_size
    if args.learning_rate:
        config.learning_rate_cnn = args.learning_rate
    
    print(f"📊 Configuration:")
    print(f"   Input shape: {config.img_size_cnn + (1,)}")
    print(f"   Batch size: {config.batch_size_cnn}")
    print(f"   Epochs: {config.epochs_cnn}")
    print(f"   Learning rate: {config.learning_rate_cnn}")
    print(f"   Train dir: {config.train_dir}")
    print(f"   Test dir: {config.test_dir}")
    
    # Create model
    cnn = EmotionCNN(
        input_shape=config.img_size_cnn + (1,),
        num_classes=len(config.emotion_labels)
    )
    cnn.build_model()
    cnn.compile_model(learning_rate=config.learning_rate_cnn)
    
    print("\n🏗️ Model Architecture:")
    cnn.model.summary()
    
    # Create data generators
    processor = DataProcessor(config.__dict__)
    processor.config['img_size'] = config.img_size_cnn
    processor.config['color_mode'] = 'grayscale'
    processor.config['batch_size'] = config.batch_size_cnn
    
    train_data = processor.create_train_generator(config.train_dir)
    test_data = processor.create_test_generator(config.test_dir)
    
    print(f"\n📁 Data:")
    print(f"   Train samples: {train_data.samples}")
    print(f"   Test samples: {test_data.samples}")
    print(f"   Classes: {len(config.emotion_labels)}")
    
    # Train model
    print(f"\n🎯 Starting training...")
    history = cnn.model.fit(
        train_data,
        validation_data=test_data,
        epochs=config.epochs_cnn,
        callbacks=cnn.get_callbacks(
            os.path.join(config.model_dir, "cnn_best.h5"),
            patience=args.patience or 15
        ),
        verbose=1
    )
    
    # Save final model
    final_model_path = os.path.join(config.model_dir, "cnn_final.h5")
    cnn.model.save(final_model_path)
    print(f"✅ Final model saved: {final_model_path}")
    
    # Visualize results
    if args.visualize:
        VisualizationUtils.plot_training_history(
            history.history,
            model_type="CNN",
            save_path=os.path.join(config.results_dir, "cnn_training_history.png")
        )
    
    # Evaluate model
    print(f"\n📊 Evaluating model...")
    test_loss, test_acc = cnn.model.evaluate(test_data, verbose=0)
    print(f"   Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Test Loss: {test_loss:.4f}")
    
    return history

def train_transfer_learning(args):
    """Train transfer learning model"""
    print("🚀 Training Transfer Learning Model")
    print("="*50)
    
    # Get configuration
    config = get_model_config()
    
    # Update config with CLI arguments
    if args.epochs:
        config.epochs_transfer = args.epochs
    if args.batch_size:
        config.batch_size_transfer = args.batch_size
    if args.learning_rate:
        config.learning_rate_transfer = args.learning_rate
    
    print(f"📊 Configuration:")
    print(f"   Input shape: {config.img_size_transfer + (3,)}")
    print(f"   Batch size: {config.batch_size_transfer}")
    print(f"   Epochs: {config.epochs_transfer}")
    print(f"   Learning rate: {config.learning_rate_transfer}")
    print(f"   Train dir: {config.train_dir}")
    print(f"   Test dir: {config.test_dir}")
    
    # Create model
    transfer_model = TransferLearningModel(
        input_shape=config.img_size_transfer + (3,),
        num_classes=len(config.emotion_labels)
    )
    transfer_model.build_model()
    transfer_model.compile_model(learning_rate=config.learning_rate_transfer)
    
    print("\n🏗️ Model Architecture:")
    transfer_model.model.summary()
    
    # Create data generators
    processor = DataProcessor(config.__dict__)
    processor.config['img_size'] = config.img_size_transfer
    processor.config['color_mode'] = 'rgb'
    processor.config['batch_size'] = config.batch_size_transfer
    
    train_data = processor.create_train_generator(config.train_dir)
    test_data = processor.create_test_generator(config.test_dir)
    
    print(f"\n📁 Data:")
    print(f"   Train samples: {train_data.samples}")
    print(f"   Test samples: {test_data.samples}")
    print(f"   Classes: {len(config.emotion_labels)}")
    
    # Train model
    print(f"\n🎯 Starting training...")
    history = transfer_model.model.fit(
        train_data,
        validation_data=test_data,
        epochs=config.epochs_transfer,
        callbacks=transfer_model.get_callbacks(
            os.path.join(config.model_dir, "transfer_best.h5"),
            patience=args.patience or 10
        ),
        verbose=1
    )
    
    # Save final model
    final_model_path = os.path.join(config.model_dir, "transfer_final.h5")
    transfer_model.model.save(final_model_path)
    print(f"✅ Final model saved: {final_model_path}")
    
    # Fine-tuning if requested
    if args.fine_tune:
        print(f"\n🔧 Fine-tuning model...")
        transfer_model.fine_tune(
            trainable_layers=args.fine_tune_layers or 10,
            learning_rate=config.fine_tune_lr
        )
        
        fine_tune_history = transfer_model.model.fit(
            train_data,
            validation_data=test_data,
            epochs=args.fine_tune_epochs or 10,
            callbacks=transfer_model.get_callbacks(
                os.path.join(config.model_dir, "transfer_finetuned.h5"),
                patience=5
            ),
            verbose=1
        )
        
        # Save fine-tuned model
        finetuned_path = os.path.join(config.model_dir, "transfer_finetuned.h5")
        transfer_model.model.save(finetuned_path)
        print(f"✅ Fine-tuned model saved: {finetuned_path}")
        
        # Combine histories
        for key in fine_tune_history.history:
            history.history[key].extend(fine_tune_history.history[key])
    
    # Visualize results
    if args.visualize:
        VisualizationUtils.plot_training_history(
            history.history,
            model_type="Transfer Learning",
            save_path=os.path.join(config.results_dir, "transfer_training_history.png")
        )
    
    # Evaluate model
    print(f"\n📊 Evaluating model...")
    test_loss, test_acc = transfer_model.model.evaluate(test_data, verbose=0)
    print(f"   Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Test Loss: {test_loss:.4f}")
    
    return history

def main():
    """Main training CLI"""
    parser = argparse.ArgumentParser(
        description="Train emotion detection models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model type
    parser.add_argument(
        '--model-type',
        choices=['cnn', 'transfer'],
        required=True,
        help='Type of model to train'
    )
    
    # Training parameters
    parser.add_argument(
        '--epochs',
        type=int,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        help='Learning rate'
    )
    parser.add_argument(
        '--patience',
        type=int,
        help='Early stopping patience'
    )
    
    # Transfer learning specific
    parser.add_argument(
        '--fine-tune',
        action='store_true',
        help='Enable fine-tuning after initial training'
    )
    parser.add_argument(
        '--fine-tune-layers',
        type=int,
        default=10,
        help='Number of layers to unfreeze for fine-tuning'
    )
    parser.add_argument(
        '--fine-tune-epochs',
        type=int,
        default=10,
        help='Number of fine-tuning epochs'
    )
    
    # Output options
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate training visualizations'
    )
    parser.add_argument(
        '--save-history',
        action='store_true',
        help='Save training history to file'
    )
    
    # GPU settings
    parser.add_argument(
        '--gpu',
        type=int,
        help='GPU device to use (if multiple GPUs available)'
    )
    parser.add_argument(
        '--mixed-precision',
        action='store_true',
        help='Enable mixed precision training'
    )
    
    args = parser.parse_args()
    
    # Set GPU if specified
    if args.gpu is not None:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                tf.config.experimental.set_visible_devices(gpus[args.gpu], 'GPU')
                print(f"🎮 Using GPU {args.gpu}: {gpus[args.gpu]}")
            except RuntimeError as e:
                print(f"❌ Error setting GPU: {e}")
        else:
            print("⚠️ No GPUs available, using CPU")
    
    # Enable mixed precision if requested
    if args.mixed_precision:
        from tensorflow.keras.mixed_precision import experimental as mixed_precision
        policy = mixed_precision.Policy('mixed_float16')
        mixed_precision.set_policy(policy)
        print("🔧 Mixed precision training enabled")
    
    # Train model
    try:
        if args.model_type == 'cnn':
            history = train_cnn(args)
        else:
            history = train_transfer_learning(args)
        
        # Save history if requested
        if args.save_history:
            import json
            history_path = os.path.join(get_model_config().results_dir, 
                                     f"{args.model_type}_history.json")
            with open(history_path, 'w') as f:
                json.dump(history.history, f, indent=2)
            print(f"📈 Training history saved: {history_path}")
        
        print(f"\n🎉 Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
