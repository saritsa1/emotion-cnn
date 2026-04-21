#!/usr/bin/env python3
"""
Dataset quality analysis tool for emotion detection
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from collections import defaultdict, Counter
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from configs.settings import get_model_config

class DatasetAnalyzer:
    """Analyze dataset quality and class distribution"""
    
    def __init__(self, dataset_path: str):
        """
        Initialize analyzer
        
        Args:
            dataset_path: Path to dataset directory
        """
        self.dataset_path = dataset_path
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
    def analyze_class_distribution(self):
        """Analyze class distribution in dataset"""
        print("📊 Analyzing Class Distribution")
        print("="*50)
        
        class_counts = {}
        total_images = 0
        
        # Analyze train and test directories
        for split in ['train', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            if not os.path.exists(split_path):
                print(f"⚠️  {split.capitalize()} directory not found: {split_path}")
                continue
            
            print(f"\n📁 {split.capitalize()} Set:")
            
            for emotion in self.emotions:
                emotion_path = os.path.join(split_path, emotion)
                if os.path.exists(emotion_path):
                    images = [f for f in os.listdir(emotion_path) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    count = len(images)
                    class_counts[f"{split}_{emotion}"] = count
                    total_images += count
                    
                    print(f"   {emotion:10s}: {count:4d} images")
                else:
                    class_counts[f"{split}_{emotion}"] = 0
                    print(f"   {emotion:10s}: 0 images")
        
        # Create visualization
        self._plot_class_distribution(class_counts, total_images)
        
        # Calculate imbalance metrics
        self._calculate_imbalance_metrics(class_counts, total_images)
        
        return class_counts, total_images
    
    def analyze_image_quality(self, sample_size: int = 100):
        """Analyze image quality metrics"""
        print(f"\n🔍 Analyzing Image Quality (Sample: {sample_size} images)")
        print("="*50)
        
        quality_metrics = {
            'resolution': [],
            'aspect_ratio': [],
            'brightness': [],
            'contrast': [],
            'blur_score': [],
            'file_size': []
        }
        
        sample_count = 0
        
        # Sample images from each class
        for split in ['train', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            if not os.path.exists(split_path):
                continue
            
            for emotion in self.emotions:
                emotion_path = os.path.join(split_path, emotion)
                if not os.path.exists(emotion_path):
                    continue
                
                images = [f for f in os.listdir(emotion_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                # Sample images
                for img_file in images[:sample_size // len(self.emotions)]:
                    if sample_count >= sample_size:
                        break
                    
                    img_path = os.path.join(emotion_path, img_file)
                    try:
                        metrics = self._analyze_single_image(img_path)
                        for key, value in metrics.items():
                            quality_metrics[key].append(value)
                        
                        sample_count += 1
                        
                    except Exception as e:
                        print(f"❌ Error analyzing {img_path}: {str(e)}")
        
        # Create quality visualizations
        self._plot_image_quality(quality_metrics)
        
        return quality_metrics
    
    def _analyze_single_image(self, img_path: str) -> dict:
        """Analyze quality metrics for a single image"""
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            return {}
        
        # Basic metrics
        height, width = img.shape[:2]
        aspect_ratio = width / height if height > 0 else 1.0
        
        # Brightness (mean intensity)
        if len(img.shape) == 3:
            brightness = np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        else:
            brightness = np.mean(img)
        
        # Contrast (standard deviation)
        if len(img.shape) == 3:
            contrast = np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        else:
            contrast = np.std(img)
        
        # Blur score (Laplacian variance)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # File size
        file_size = os.path.getsize(img_path)
        
        return {
            'resolution': (width, height),
            'aspect_ratio': aspect_ratio,
            'brightness': brightness,
            'contrast': contrast,
            'blur_score': blur_score,
            'file_size': file_size
        }
    
    def _plot_class_distribution(self, class_counts: dict, total_images: int):
        """Plot class distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Prepare data
        train_counts = [class_counts.get(f"train_{emotion}", 0) for emotion in self.emotions]
        test_counts = [class_counts.get(f"test_{emotion}", 0) for emotion in self.emotions]
        
        # Plot 1: Bar chart
        x = np.arange(len(self.emotions))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, train_counts, width, label='Train', alpha=0.8)
        axes[0, 0].bar(x + width/2, test_counts, width, label='Test', alpha=0.8)
        
        axes[0, 0].set_xlabel('Emotions')
        axes[0, 0].set_ylabel('Number of Images')
        axes[0, 0].set_title('Class Distribution - Bar Chart')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(self.emotions, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Pie chart
        total_train = sum(train_counts)
        total_test = sum(test_counts)
        
        axes[0, 1].pie(train_counts, labels=self.emotions, autopct='%1.1f%%')
        axes[0, 1].set_title('Training Set Distribution')
        
        axes[1, 0].pie(test_counts, labels=self.emotions, autopct='%1.1f%%')
        axes[1, 0].set_title('Test Set Distribution')
        
        plt.tight_layout()
        plt.savefig('dataset_class_distribution.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def _plot_image_quality(self, quality_metrics: dict):
        """Plot image quality metrics"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Resolution distribution
        resolutions = [f"{w}x{h}" for w, h in quality_metrics['resolution']]
        resolution_counts = Counter(resolutions)
        
        axes[0, 0].bar(range(len(resolution_counts)), list(resolution_counts.values()))
        axes[0, 0].set_title('Image Resolution Distribution')
        axes[0, 0].set_xlabel('Resolution')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Aspect ratio distribution
        axes[0, 1].hist(quality_metrics['aspect_ratio'], bins=20, alpha=0.7)
        axes[0, 1].set_title('Aspect Ratio Distribution')
        axes[0, 1].set_xlabel('Aspect Ratio')
        axes[0, 1].set_ylabel('Count')
        
        # Brightness distribution
        axes[1, 0].hist(quality_metrics['brightness'], bins=30, alpha=0.7, color='orange')
        axes[1, 0].set_title('Brightness Distribution')
        axes[1, 0].set_xlabel('Brightness (Mean Intensity)')
        axes[1, 0].set_ylabel('Count')
        
        # Contrast distribution
        axes[1, 1].hist(quality_metrics['contrast'], bins=30, alpha=0.7, color='green')
        axes[1, 1].set_title('Contrast Distribution')
        axes[1, 1].set_xlabel('Contrast (Std Deviation)')
        axes[1, 1].set_ylabel('Count')
        
        # Blur score distribution
        axes[1, 2].hist(quality_metrics['blur_score'], bins=30, alpha=0.7, color='red')
        axes[1, 2].set_title('Blur Score Distribution')
        axes[1, 2].set_xlabel('Blur Score (Lower is Better)')
        axes[1, 2].set_ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('dataset_quality_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def _calculate_imbalance_metrics(self, class_counts: dict, total_images: int):
        """Calculate class imbalance metrics"""
        print(f"\n📈 Class Imbalance Analysis")
        print("="*30)
        
        # Calculate for train set
        train_counts = [class_counts.get(f"train_{emotion}", 0) for emotion in self.emotions]
        test_counts = [class_counts.get(f"test_{emotion}", 0) for emotion in self.emotions]
        
        total_train = sum(train_counts)
        total_test = sum(test_counts)
        
        if total_train > 0:
            # Calculate imbalance ratio
            train_max = max(train_counts)
            train_min = min(train_counts)
            train_imbalance_ratio = train_max / train_min if train_min > 0 else float('inf')
            
            # Calculate entropy-based imbalance
            train_probs = [count / total_train for count in train_counts]
            train_entropy = -sum(p * np.log2(p) for p in train_probs if p > 0)
            
            print(f"Training Set:")
            print(f"   Total images: {total_train}")
            print(f"   Max class: {max(train_counts)} ({self.emotions[train_counts.index(train_max)]})")
            print(f"   Min class: {train_min} ({self.emotions[train_counts.index(train_min)]})")
            print(f"   Imbalance ratio: {train_imbalance_ratio:.2f}")
            print(f"   Entropy: {train_entropy:.4f}")
            print(f"   Ideal entropy: {np.log2(len(self.emotions)):.4f}")
            
            # Identify problematic classes
            for i, (emotion, count) in enumerate(zip(self.emotions, train_counts)):
                percentage = (count / total_train) * 100
                if percentage < 5:  # Less than 5%
                    print(f"   ⚠️  {emotion}: {count} ({percentage:.1f}%) - SEVERELY UNDERREPRESENTED")
                elif percentage < 10:
                    print(f"   ⚠️  {emotion}: {count} ({percentage:.1f}%) - Underrepresented")
        
        if total_test > 0:
            print(f"\nTest Set:")
            print(f"   Total images: {total_test}")
            
            for i, (emotion, count) in enumerate(zip(self.emotions, test_counts)):
                percentage = (count / total_test) * 100
                if percentage < 5:
                    print(f"   ⚠️  {emotion}: {count} ({percentage:.1f}%) - SEVERELY UNDERREPRESENTED")
                elif percentage < 10:
                    print(f"   ⚠️  {emotion}: {count} ({percentage:.1f}%) - Underrepresented")
    
    def generate_report(self):
        """Generate comprehensive dataset analysis report"""
        print("\n📋 Generating Dataset Analysis Report")
        print("="*50)
        
        # Analyze class distribution
        class_counts, total_images = self.analyze_class_distribution()
        
        # Analyze image quality
        quality_metrics = self.analyze_image_quality()
        
        # Save detailed report
        report_data = {
            'dataset_path': self.dataset_path,
            'total_images': total_images,
            'class_distribution': class_counts,
            'quality_metrics': quality_metrics,
            'recommendations': self._generate_recommendations(class_counts, quality_metrics)
        }
        
        # Save to CSV
        df = pd.DataFrame([report_data])
        df.to_csv('dataset_analysis_report.csv', index=False)
        
        print(f"\n📄 Detailed report saved to: dataset_analysis_report.csv")
        
        # Print recommendations
        print(f"\n💡 Recommendations:")
        for recommendation in report_data['recommendations']:
            print(f"   • {recommendation}")
        
        return report_data
    
    def _generate_recommendations(self, class_counts: dict, quality_metrics: dict) -> list:
        """Generate improvement recommendations"""
        recommendations = []
        
        # Check for class imbalance
        train_counts = [class_counts.get(f"train_{emotion}", 0) for emotion in self.emotions]
        total_train = sum(train_counts)
        
        if total_train > 0:
            for i, count in enumerate(train_counts):
                percentage = (count / total_train) * 100
                if percentage < 5:
                    recommendations.append(f"CRITICAL: {self.emotions[i]} class severely underrepresented ({percentage:.1f}%) - Consider data augmentation or collection")
                elif percentage < 10:
                    recommendations.append(f"WARNING: {self.emotions[i]} class underrepresented ({percentage:.1f}%) - Apply targeted data augmentation")
        
        # Check image quality issues
        if quality_metrics['brightness']:
            avg_brightness = np.mean(quality_metrics['brightness'])
            if avg_brightness < 50:
                recommendations.append("Images appear too dark - Consider brightness normalization")
            elif avg_brightness > 200:
                recommendations.append("Images appear too bright - Consider brightness normalization")
        
        if quality_metrics['contrast']:
            avg_contrast = np.mean(quality_metrics['contrast'])
            if avg_contrast < 20:
                recommendations.append("Low contrast detected - Consider contrast enhancement")
        
        if quality_metrics['blur_score']:
            avg_blur = np.mean(quality_metrics['blur_score'])
            if avg_blur > 100:
                recommendations.append("High blur detected - Consider image quality improvement")
        
        # Check resolution consistency
        if quality_metrics['resolution']:
            resolutions = [f"{w}x{h}" for w, h in quality_metrics['resolution']]
            resolution_counts = Counter(resolutions)
            if len(resolution_counts) > 3:
                recommendations.append("Inconsistent image resolutions - Standardize image preprocessing")
        
        return recommendations

def main():
    """Main function for dataset analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Analyze emotion detection dataset quality",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--dataset-path',
        type=str,
        default='dataset',
        help='Path to dataset directory'
    )
    
    parser.add_argument(
        '--sample-size',
        type=int,
        default=100,
        help='Number of images to sample for quality analysis'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='.',
        help='Output directory for analysis results'
    )
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = DatasetAnalyzer(args.dataset_path)
    
    # Generate comprehensive report
    report = analyzer.generate_report()
    
    print(f"\n✅ Dataset analysis completed!")
    print(f"📊 Check generated visualizations:")
    print(f"   - dataset_class_distribution.png")
    print(f"   - dataset_quality_analysis.png")
    print(f"   - dataset_analysis_report.csv")

if __name__ == "__main__":
    main()
