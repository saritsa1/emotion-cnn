#!/usr/bin/env python3
"""
Test ensemble model on new balanced dataset
"""
import os
import sys
from pathlib import Path
import json
import time
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from core.ensemble import create_ensemble_predictor
from configs.settings import get_model_config

class BalancedDatasetTester:
    """Test model performance on balanced dataset"""
    
    def __init__(self):
        """Initialize tester"""
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
    def test_on_balanced_dataset(self, dataset_dir: str = "balanced_free_dataset") -> dict:
        """
        Test ensemble model on balanced dataset
        
        Args:
            dataset_dir: Path to balanced dataset
            
        Returns:
            Test results
        """
        print("Testing Ensemble Model on Balanced Dataset")
        print("="*60)
        
        # Create ensemble predictor
        try:
            ensemble = create_ensemble_predictor()
            print(f"Ensemble created with {len(ensemble.models)} models")
        except Exception as e:
            print(f"Failed to create ensemble: {str(e)}")
            return {}
        
        # Test set directory
        test_dir = os.path.join(dataset_dir, "test")
        
        if not os.path.exists(test_dir):
            print(f"Test directory not found: {test_dir}")
            return {}
        
        # Collect test images
        test_images = []
        true_labels = []
        
        for emotion in self.emotions:
            emotion_dir = os.path.join(test_dir, emotion)
            
            if not os.path.exists(emotion_dir):
                continue
            
            for img_file in os.listdir(emotion_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(emotion_dir, img_file)
                    test_images.append(img_path)
                    true_labels.append(emotion)
        
        print(f"Found {len(test_images)} test images")
        
        if not test_images:
            print("No test images found!")
            return {}
        
        # Make predictions
        predictions = []
        confidences = []
        start_time = time.time()
        
        print("Making predictions...")
        for i, img_path in enumerate(test_images):
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(test_images)} images")
            
            try:
                result = ensemble.predict_ensemble(img_path, 'weighted_voting')
                predictions.append(result['predicted_emotion'])
                confidences.append(result['confidence'])
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                predictions.append('unknown')
                confidences.append(0.0)
        
        processing_time = time.time() - start_time
        
        # Calculate metrics
        results = self.calculate_metrics(true_labels, predictions, confidences, processing_time)
        
        # Display results
        self.display_results(results)
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            else:
                return obj
        
        serializable_results = convert_numpy_types(results)
        
        # Save results
        results_file = os.path.join(dataset_dir, "test_results.json")
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        return results
    
    def calculate_metrics(self, true_labels: list, predicted_labels: list, 
                         confidences: list, processing_time: float) -> dict:
        """Calculate performance metrics"""
        
        # Overall accuracy
        correct = sum(1 for t, p in zip(true_labels, predicted_labels) if t == p)
        total = len(true_labels)
        overall_accuracy = correct / total
        
        # Per-emotion metrics
        emotion_metrics = {}
        
        for emotion in self.emotions:
            # True positives, false positives, false negatives
            tp = sum(1 for t, p in zip(true_labels, predicted_labels) 
                     if t == emotion and p == emotion)
            fp = sum(1 for t, p in zip(true_labels, predicted_labels) 
                     if t != emotion and p == emotion)
            fn = sum(1 for t, p in zip(true_labels, predicted_labels) 
                     if t == emotion and p != emotion)
            
            # Precision, recall, F1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            emotion_metrics[emotion] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': sum(1 for t in true_labels if t == emotion)
            }
        
        # Confidence statistics
        avg_confidence = np.mean(confidences)
        std_confidence = np.std(confidences)
        
        # Per-emotion confidence
        emotion_confidences = {}
        for emotion in self.emotions:
            emotion_confs = [c for t, p, c in zip(true_labels, predicted_labels, confidences) 
                           if p == emotion]
            if emotion_confs:
                emotion_confidences[emotion] = {
                    'mean': np.mean(emotion_confs),
                    'std': np.std(emotion_confs),
                    'count': len(emotion_confs)
                }
            else:
                emotion_confidences[emotion] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'count': 0
                }
        
        return {
            'overall_accuracy': overall_accuracy,
            'emotion_metrics': emotion_metrics,
            'confidence_stats': {
                'overall_mean': avg_confidence,
                'overall_std': std_confidence,
                'per_emotion': emotion_confidences
            },
            'processing_stats': {
                'total_images': len(true_labels),
                'processing_time': processing_time,
                'avg_time_per_image': processing_time / len(true_labels)
            },
            'sample_size': len(true_labels)
        }
    
    def display_results(self, results: dict):
        """Display test results"""
        print("\n" + "="*60)
        print("BALANCED DATASET TEST RESULTS")
        print("="*60)
        
        # Overall accuracy
        print(f"\nOverall Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
        
        # Processing stats
        proc_stats = results['processing_stats']
        print(f"Processing: {proc_stats['total_images']} images in {proc_stats['processing_time']:.2f}s")
        print(f"Avg time per image: {proc_stats['avg_time_per_image']:.4f}s")
        
        # Per-emotion performance
        print(f"\nPer-Emotion Performance:")
        print(f"{'Emotion':10s} {'Precision':10s} {'Recall':10s} {'F1-Score':10s} {'Support':8s}")
        print("-" * 60)
        
        for emotion in self.emotions:
            metrics = results['emotion_metrics'][emotion]
            print(f"{emotion:10s} {metrics['precision']:10.4f} {metrics['recall']:10.4f} "
                  f"{metrics['f1_score']:10.4f} {metrics['support']:8d}")
        
        # Confidence statistics
        conf_stats = results['confidence_stats']
        print(f"\nConfidence Statistics:")
        print(f"Overall: {conf_stats['overall_mean']:.4f} ± {conf_stats['overall_std']:.4f}")
        
        print(f"\nPer-Emotion Confidence:")
        for emotion in self.emotions:
            emotion_conf = conf_stats['per_emotion'][emotion]
            if emotion_conf['count'] > 0:
                print(f"{emotion:10s}: {emotion_conf['mean']:.4f} ± {emotion_conf['std']:.4f} "
                      f"({emotion_conf['count']} samples)")
        
        # Key improvements
        print(f"\nKey Improvements from Balanced Dataset:")
        
        # Check if all emotions are now detected
        detected_emotions = set()
        for emotion, metrics in results['emotion_metrics'].items():
            if metrics['f1_score'] > 0.1:  # At least some detection
                detected_emotions.add(emotion)
        
        if len(detected_emotions) == len(self.emotions):
            print(f"  ALL 7 emotions now detected! (Previously only 3-4)")
        else:
            print(f"  Detected emotions: {len(detected_emotions)}/{len(self.emotions)}")
        
        # Check worst performing emotion
        worst_emotion = min(results['emotion_metrics'].items(), 
                          key=lambda x: x[1]['f1_score'])
        best_emotion = max(results['emotion_metrics'].items(), 
                          key=lambda x: x[1]['f1_score'])
        
        print(f"  Best performing: {best_emotion[0]} (F1: {best_emotion[1]['f1_score']:.4f})")
        print(f"  Worst performing: {worst_emotion[0]} (F1: {worst_emotion[1]['f1_score']:.4f})")
        
        # Check balance improvement
        f1_scores = [metrics['f1_score'] for metrics in results['emotion_metrics'].values()]
        f1_std = np.std(f1_scores)
        
        print(f"  F1-score standard deviation: {f1_std:.4f}")
        if f1_std < 0.1:
            print(f"  Excellent balance across emotions!")
        elif f1_std < 0.2:
            print(f"  Good balance across emotions")
        else:
            print(f"  Still some imbalance in performance")
    
    def compare_with_original(self, original_results: dict = None, 
                            balanced_results: dict = None) -> None:
        """Compare performance between original and balanced datasets"""
        if not original_results or not balanced_results:
            print("No comparison data available")
            return
        
        print("\n" + "="*60)
        print("COMPARISON: Original vs Balanced Dataset")
        print("="*60)
        
        # Overall accuracy comparison
        orig_acc = original_results.get('overall_accuracy', 0)
        bal_acc = balanced_results.get('overall_accuracy', 0)
        acc_improvement = bal_acc - orig_acc
        
        print(f"\nOverall Accuracy:")
        print(f"  Original:  {orig_acc:.4f} ({orig_acc*100:.2f}%)")
        print(f"  Balanced:  {bal_acc:.4f} ({bal_acc*100:.2f}%)")
        print(f"  Improvement: {acc_improvement:+.4f} ({acc_improvement*100:+.2f}%)")
        
        # Per-emotion comparison
        print(f"\nPer-Emotion F1-Score Comparison:")
        print(f"{'Emotion':10s} {'Original':10s} {'Balanced':10s} {'Improvement':12s}")
        print("-" * 50)
        
        for emotion in self.emotions:
            orig_metrics = original_results.get('emotion_metrics', {}).get(emotion, {})
            bal_metrics = balanced_results.get('emotion_metrics', {}).get(emotion, {})
            
            orig_f1 = orig_metrics.get('f1_score', 0)
            bal_f1 = bal_metrics.get('f1_score', 0)
            improvement = bal_f1 - orig_f1
            
            print(f"{emotion:10s} {orig_f1:10.4f} {bal_f1:10.4f} {improvement:+12.4f}")
        
        # Key improvements summary
        print(f"\nKey Improvements Summary:")
        
        # Count emotions with significant improvement
        significant_improvements = 0
        for emotion in self.emotions:
            orig_metrics = original_results.get('emotion_metrics', {}).get(emotion, {})
            bal_metrics = balanced_results.get('emotion_metrics', {}).get(emotion, {})
            
            orig_f1 = orig_metrics.get('f1_score', 0)
            bal_f1 = bal_metrics.get('f1_score', 0)
            
            if bal_f1 - orig_f1 > 0.1:  # 10% improvement
                significant_improvements += 1
        
        print(f"  Emotions with >10% F1 improvement: {significant_improvements}/{len(self.emotions)}")
        
        # Check previously undetected emotions
        orig_detected = set()
        bal_detected = set()
        
        for emotion in self.emotions:
            orig_f1 = original_results.get('emotion_metrics', {}).get(emotion, {}).get('f1_score', 0)
            bal_f1 = balanced_results.get('emotion_metrics', {}).get(emotion, {}).get('f1_score', 0)
            
            if orig_f1 > 0.05:
                orig_detected.add(emotion)
            if bal_f1 > 0.05:
                bal_detected.add(emotion)
        
        newly_detected = bal_detected - orig_detected
        if newly_detected:
            print(f"  Newly detected emotions: {', '.join(newly_detected)}")
        
        # Overall assessment
        if acc_improvement > 0.05:
            print(f"  Overall: SIGNIFICANT IMPROVEMENT!")
        elif acc_improvement > 0.02:
            print(f"  Overall: MODERATE IMPROVEMENT")
        elif acc_improvement > -0.02:
            print(f"  Overall: SIMILAR PERFORMANCE")
        else:
            print(f"  Overall: PERFORMANCE DECREASED")

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test model on balanced dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default='balanced_free_dataset',
        help='Balanced dataset directory'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare with original dataset results'
    )
    
    args = parser.parse_args()
    
    tester = BalancedDatasetTester()
    
    # Test on balanced dataset
    results = tester.test_on_balanced_dataset(args.dataset_dir)
    
    # Comparison if requested
    if args.compare:
        # Try to load original results
        original_results_file = 'dataset/test_results.json'
        if os.path.exists(original_results_file):
            with open(original_results_file, 'r') as f:
                original_results = json.load(f)
            
            tester.compare_with_original(original_results, results)
        else:
            print("Original dataset results not found for comparison")

if __name__ == "__main__":
    main()
