#!/usr/bin/env python3
"""
Enhanced CLI for emotion prediction with ensemble learning
"""
import argparse
import sys
import os
from pathlib import Path
import time
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.ensemble import EnsemblePredictor, ConfidenceCalibrator, UncertaintyQuantifier, create_ensemble_predictor
from core.utils import VisualizationUtils
from configs.settings import get_model_config

def predict_single_image(args):
    """Predict emotion for single image with ensemble"""
    print(f"🔮 Predicting emotion for: {args.image}")
    print("="*50)
    
    # Create ensemble predictor
    try:
        ensemble = create_ensemble_predictor(args.model_dir)
    except Exception as e:
        print(f"❌ Failed to create ensemble: {str(e)}")
        return
    
    # Make prediction
    start_time = time.time()
    result = ensemble.predict_ensemble(args.image, args.method)
    processing_time = time.time() - start_time
    
    # Display results
    print(f"\n🎯 Prediction Results:")
    print(f"   📸 Image: {os.path.basename(args.image)}")
    print(f"   😊 Predicted Emotion: {result['predicted_emotion'].upper()}")
    print(f"   📊 Confidence: {result['confidence']:.2f}%")
    print(f"   🤖 Ensemble Method: {result['ensemble_method']}")
    print(f"   📈 Models Used: {result['num_models']}")
    print(f"   ⏱️  Processing Time: {processing_time:.3f}s")
    
    # Show vote distribution if available
    if 'vote_distribution' in result:
        print(f"\n📊 Vote Distribution:")
        for class_idx, votes in result['vote_distribution'].items():
            emotion = ensemble.emotion_labels[class_idx]
            print(f"   {emotion:10s}: {votes} votes")
    
    # Show all emotions with probabilities
    print(f"\n📈 All Emotions:")
    sorted_emotions = sorted(result['all_emotions'].items(), 
                         key=lambda x: x[1], reverse=True)
    
    for emotion, prob in sorted_emotions:
        bar_length = int(prob / 5)
        bar = "█" * bar_length
        print(f"   {emotion:10s}: {prob:6.2f}% {bar}")
    
    # Calculate uncertainty if requested
    if args.uncertainty:
        uncertainty = UncertaintyQuantifier()
        entropy_unc = uncertainty.calculate_entropy_uncertainty(result['all_emotions'])
        
        print(f"\n🔍 Uncertainty Analysis:")
        print(f"   📊 Entropy Uncertainty: {entropy_unc:.3f}")
        
        if entropy_unc > 0.5:
            print(f"   ⚠️  High uncertainty - prediction may be unreliable")
        elif entropy_unc > 0.3:
            print(f"   ⚠️  Medium uncertainty - use with caution")
        else:
            print(f"   ✅ Low uncertainty - prediction is reliable")
    
    # Save results if requested
    if args.output:
        output_data = {
            'image_path': args.image,
            'prediction': result,
            'processing_time': processing_time,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\n💾 Results saved to: {args.output}")

def predict_batch_images(args):
    """Predict emotions for multiple images with ensemble"""
    print(f"📁 Batch processing images in: {args.input_dir}")
    print("="*50)
    
    # Find images
    image_extensions = ('.jpg', '.jpeg', '.png', '.webp')
    image_files = []
    
    for root, dirs, files in os.walk(args.input_dir):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"❌ No images found in: {args.input_dir}")
        return
    
    print(f"📊 Found {len(image_files)} images")
    
    # Create ensemble predictor
    try:
        ensemble = create_ensemble_predictor(args.model_dir)
    except Exception as e:
        print(f"❌ Failed to create ensemble: {str(e)}")
        return
    
    # Process images
    results = []
    start_time = time.time()
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n📸 [{i}/{len(image_files)}] {os.path.basename(image_path)}")
        
        try:
            result = ensemble.predict_ensemble(image_path, args.method)
            result['image_path'] = image_path
            result['index'] = i
            results.append(result)
            
            # Display result
            print(f"   😊 {result['predicted_emotion']} ({result['confidence']:.1f}%)")
            
            # Show uncertainty if requested
            if args.uncertainty:
                uncertainty = UncertaintyQuantifier()
                entropy_unc = uncertainty.calculate_entropy_uncertainty(result['all_emotions'])
                print(f"   🔍 Uncertainty: {entropy_unc:.3f}")
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            continue
    
    processing_time = time.time() - start_time
    
    # Summary statistics
    if results:
        print(f"\n📊 Batch Processing Summary:")
        print(f"   📁 Total processed: {len(results)}/{len(image_files)}")
        print(f"   ⏱️  Total time: {processing_time:.2f}s")
        print(f"   📈 Avg time per image: {processing_time/len(results):.3f}s")
        
        # Emotion distribution
        emotion_counts = {}
        for result in results:
            emotion = result['predicted_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        print(f"\n📈 Emotion Distribution:")
        for emotion, count in sorted(emotion_counts.items(), 
                                   key=lambda x: x[1], reverse=True):
            percentage = (count / len(results)) * 100
            print(f"   {emotion:10s}: {count:3d} ({percentage:5.1f}%)")
        
        # Confidence statistics
        confidences = [r['confidence'] for r in results]
        avg_confidence = np.mean(confidences)
        std_confidence = np.std(confidences)
        
        print(f"\n📊 Confidence Statistics:")
        print(f"   📈 Average: {avg_confidence:.2f}%")
        print(f"   📊 Std Dev: {std_confidence:.2f}%")
        print(f"   📉 Min: {min(confidences):.2f}%")
        print(f"   📈 Max: {max(confidences):.2f}%")
        
        # Save results if requested
        if args.output:
            output_data = {
                'batch_info': {
                    'input_directory': args.input_dir,
                    'total_images': len(image_files),
                    'processed_images': len(results),
                    'processing_time': processing_time,
                    'ensemble_method': args.method
                },
                'results': results,
                'summary': {
                    'emotion_distribution': emotion_counts,
                    'confidence_stats': {
                        'average': avg_confidence,
                        'std_dev': std_confidence,
                        'min': min(confidences),
                        'max': max(confidences)
                    }
                },
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            with open(args.output, 'w') as f:
                json.dump(output_data, f, indent=2)
            
            print(f"\n💾 Results saved to: {args.output}")

def compare_models(args):
    """Compare performance of different ensemble methods"""
    print(f"🏆 Comparing ensemble methods on: {args.image}")
    print("="*50)
    
    # Create ensemble predictor
    try:
        ensemble = create_ensemble_predictor(args.model_dir)
    except Exception as e:
        print(f"❌ Failed to create ensemble: {str(e)}")
        return
    
    # Test different methods
    methods = ['voting', 'weighted_voting', 'averaging', 'stacking']
    results = {}
    
    for method in methods:
        print(f"\n🔬 Testing {method} method...")
        
        try:
            start_time = time.time()
            result = ensemble.predict_ensemble(args.image, method)
            processing_time = time.time() - start_time
            
            results[method] = {
                'emotion': result['predicted_emotion'],
                'confidence': result['confidence'],
                'processing_time': processing_time,
                'all_emotions': result['all_emotions']
            }
            
            print(f"   😊 {result['predicted_emotion']} ({result['confidence']:.1f}%)")
            print(f"   ⏱️  {processing_time:.3f}s")
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            continue
    
    # Comparison table
    if results:
        print(f"\n📊 Method Comparison:")
        print(f"{'Method':15s} {'Emotion':10s} {'Confidence':12s} {'Time':8s}")
        print("-" * 50)
        
        for method, result in results.items():
            print(f"{method:15s} {result['emotion']:10s} "
                  f"{result['confidence']:8.2f}% {result['processing_time']:8.3f}s")
        
        # Find consensus
        emotions = [r['emotion'] for r in results.values()]
        confidence_scores = [r['confidence'] for r in results.values()]
        
        if len(set(emotions)) == 1:
            print(f"\n✅ All methods agree: {emotions[0]}")
        else:
            print(f"\n⚠️  Methods disagree on prediction")
            print(f"   Most common: {max(set(emotions), key=emotions.count)}")
            print(f"   Average confidence: {np.mean(confidence_scores):.2f}%")

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Enhanced emotion prediction with ensemble learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Single image prediction
    single_parser = subparsers.add_parser('single', help='Predict single image')
    single_parser.add_argument('image', help='Path to image file')
    single_parser.add_argument('--method', 
                           choices=['voting', 'weighted_voting', 'averaging', 'stacking'],
                           default='weighted_voting',
                           help='Ensemble method')
    single_parser.add_argument('--uncertainty', action='store_true',
                           help='Calculate prediction uncertainty')
    single_parser.add_argument('--output', help='Output JSON file')
    
    # Batch prediction
    batch_parser = subparsers.add_parser('batch', help='Batch prediction')
    batch_parser.add_argument('input_dir', help='Directory with images')
    batch_parser.add_argument('--method',
                           choices=['voting', 'weighted_voting', 'averaging', 'stacking'],
                           default='weighted_voting',
                           help='Ensemble method')
    batch_parser.add_argument('--uncertainty', action='store_true',
                           help='Calculate prediction uncertainty')
    batch_parser.add_argument('--output', help='Output JSON file')
    
    # Model comparison
    compare_parser = subparsers.add_parser('compare', help='Compare ensemble methods')
    compare_parser.add_argument('image', help='Path to test image')
    compare_parser.add_argument('--model-dir', default='model',
                            help='Directory containing models')
    
    # Global arguments
    parser.add_argument('--model-dir', default='model',
                    help='Directory containing trained models')
    
    args = parser.parse_args()
    
    if args.command == 'single':
        predict_single_image(args)
    elif args.command == 'batch':
        predict_batch_images(args)
    elif args.command == 'compare':
        compare_models(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
