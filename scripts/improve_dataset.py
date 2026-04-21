#!/usr/bin/env python3
"""
Dataset improvement and augmentation tool for emotion detection
"""
import os
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageEnhance
import random
import shutil
from collections import defaultdict

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from configs.settings import get_model_config

class DatasetImprover:
    """Improve dataset quality and balance classes"""
    
    def __init__(self, dataset_path: str):
        """
        Initialize dataset improver
        
        Args:
            dataset_path: Path to dataset directory
        """
        self.dataset_path = dataset_path
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
    def balance_classes(self, target_samples: int = None, method: str = 'oversample'):
        """
        Balance dataset classes using specified method
        
        Args:
            target_samples: Target samples per class
            method: 'oversample', 'undersample', or 'smote'
        """
        print(f"🔧 Balancing classes using {method} method")
        print("="*50)
        
        # Analyze current distribution
        class_counts = self._analyze_class_distribution()
        
        if target_samples is None:
            target_samples = max(class_counts.values())
        
        print(f"📊 Target samples per class: {target_samples}")
        
        # Create balanced dataset directory
        balanced_path = os.path.join(self.dataset_path, 'balanced')
        os.makedirs(balanced_path, exist_ok=True)
        
        for split in ['train', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            balanced_split_path = os.path.join(balanced_path, split)
            os.makedirs(balanced_split_path, exist_ok=True)
            
            print(f"\n📁 Processing {split} set...")
            
            for emotion in self.emotions:
                emotion_path = os.path.join(split_path, emotion)
                balanced_emotion_path = os.path.join(balanced_split_path, emotion)
                
                if not os.path.exists(emotion_path):
                    print(f"⚠️  {emotion} not found in {split}")
                    continue
                
                current_count = class_counts.get(f"{split}_{emotion}", 0)
                
                if method == 'oversample':
                    self._oversample_class(
                        emotion_path, balanced_emotion_path, 
                        target_samples, current_count
                    )
                elif method == 'undersample':
                    self._undersample_class(
                        emotion_path, balanced_emotion_path,
                        target_samples, current_count
                    )
                else:
                    print(f"⚠️  Method {method} not implemented yet")
                    continue
        
        print(f"\n✅ Class balancing completed!")
        print(f"📁 Balanced dataset saved to: {balanced_path}")
    
    def _oversample_class(self, source_path: str, target_path: str, 
                       target_samples: int, current_count: int):
        """Oversample a class to reach target samples"""
        # Create target directory if it doesn't exist
        os.makedirs(target_path, exist_ok=True)
        
        images = [f for f in os.listdir(source_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if current_count >= target_samples:
            # Copy existing images
            for img_file in images[:target_samples]:
                src = os.path.join(source_path, img_file)
                dst = os.path.join(target_path, img_file)
                shutil.copy2(src, dst)
        else:
            # Oversample with augmentation
            needed = target_samples - current_count
            emotion_name = os.path.basename(target_path)
            print(f"   📈 Oversampling {emotion_name} by {needed} images")
            
            for i in range(needed):
                img_file = random.choice(images)
                src = os.path.join(source_path, img_file)
                
                # Apply augmentation
                augmented_img = self._apply_augmentation(src)
                
                # Save augmented image
                dst = os.path.join(target_path, f"aug_{i:04d}_{img_file}")
                augmented_img.save(dst)
    
    def _undersample_class(self, source_path: str, target_path: str,
                        target_samples: int, current_count: int):
        """Undersample a class to reach target samples"""
        images = [f for f in os.listdir(source_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if current_count > target_samples:
            # Randomly select subset
            selected = random.sample(images, target_samples)
            for img_file in selected:
                src = os.path.join(source_path, img_file)
                dst = os.path.join(target_path, img_file)
                shutil.copy2(src, dst)
        else:
            # Copy all images
            for img_file in images:
                src = os.path.join(source_path, img_file)
                dst = os.path.join(target_path, img_file)
                shutil.copy2(src, dst)
    
    def _apply_augmentation(self, img_path: str) -> Image:
        """Apply data augmentation to an image"""
        img = Image.open(img_path)
        
        # Random augmentation
        aug_type = random.choice(['rotate', 'flip', 'brightness', 'contrast', 'noise'])
        
        if aug_type == 'rotate':
            angle = random.uniform(-30, 30)
            img = img.rotate(angle, expand=True, fillcolor='white')
        
        elif aug_type == 'flip':
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        elif aug_type == 'brightness':
            enhancer = ImageEnhance.Brightness(img)
            factor = random.uniform(0.7, 1.3)
            img = enhancer.enhance(factor)
        
        elif aug_type == 'contrast':
            enhancer = ImageEnhance.Contrast(img)
            factor = random.uniform(0.7, 1.3)
            img = enhancer.enhance(factor)
        
        elif aug_type == 'noise':
            img_array = np.array(img)
            noise = np.random.normal(0, 25, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255)
            img = Image.fromarray(img_array.astype(np.uint8))
        
        return img
    
    def _analyze_class_distribution(self) -> dict:
        """Analyze current class distribution"""
        class_counts = {}
        
        for split in ['train', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            if not os.path.exists(split_path):
                continue
            
            for emotion in self.emotions:
                emotion_path = os.path.join(split_path, emotion)
                if os.path.exists(emotion_path):
                    count = len([f for f in os.listdir(emotion_path) 
                                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    class_counts[f"{split}_{emotion}"] = count
        
        return class_counts
    
    def improve_image_quality(self, output_dir: str = 'improved'):
        """Improve image quality across dataset"""
        print(f"🔧 Improving image quality...")
        print("="*50)
        
        improved_path = os.path.join(self.dataset_path, output_dir)
        os.makedirs(improved_path, exist_ok=True)
        
        for split in ['train', 'test']:
            split_path = os.path.join(self.dataset_path, split)
            improved_split_path = os.path.join(improved_path, split)
            os.makedirs(improved_split_path, exist_ok=True)
            
            print(f"\n📁 Processing {split} set...")
            
            for emotion in self.emotions:
                emotion_path = os.path.join(split_path, emotion)
                improved_emotion_path = os.path.join(improved_split_path, emotion)
                os.makedirs(improved_emotion_path, exist_ok=True)
                
                if not os.path.exists(emotion_path):
                    print(f"⚠️  {emotion} not found in {split}")
                    continue
                
                images = [f for f in os.listdir(emotion_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                print(f"   🖼️ Improving {len(images)} {emotion} images...")
                
                for img_file in images:
                    src_path = os.path.join(emotion_path, img_file)
                    dst_path = os.path.join(improved_emotion_path, img_file)
                    
                    try:
                        # Apply quality improvements
                        improved_img = self._improve_single_image(src_path)
                        improved_img.save(dst_path)
                    except Exception as e:
                        print(f"❌ Error processing {img_file}: {str(e)}")
                        continue
        
        print(f"\n✅ Image quality improvement completed!")
        print(f"📁 Improved dataset saved to: {improved_path}")
    
    def _improve_single_image(self, img_path: str) -> Image:
        """Improve quality of a single image"""
        img = cv2.imread(img_path)
        
        if img is None:
            return None
        
        # Apply histogram equalization
        if len(img.shape) == 3:
            img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
            img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        else:
            img = cv2.equalizeHist(img)
        
        # Apply denoising
        img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        
        # Convert to PIL
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    def create_validation_split(self, validation_ratio: float = 0.2):
        """Create validation split from training data"""
        print(f"🔧 Creating validation split ({validation_ratio*100:.1f}%)")
        print("="*50)
        
        train_path = os.path.join(self.dataset_path, 'train')
        val_path = os.path.join(self.dataset_path, 'validation')
        os.makedirs(val_path, exist_ok=True)
        
        for emotion in self.emotions:
            emotion_train_path = os.path.join(train_path, emotion)
            emotion_val_path = os.path.join(val_path, emotion)
            os.makedirs(emotion_val_path, exist_ok=True)
            
            if not os.path.exists(emotion_train_path):
                continue
            
            images = [f for f in os.listdir(emotion_train_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if not images:
                continue
            
            # Shuffle and split
            random.shuffle(images)
            split_idx = int(len(images) * (1 - validation_ratio))
            
            train_images = images[:split_idx]
            val_images = images[split_idx:]
            
            # Copy training images
            for img_file in train_images:
                src = os.path.join(emotion_train_path, img_file)
                dst = os.path.join(emotion_train_path, img_file)
                shutil.copy2(src, dst)
            
            # Copy validation images
            for img_file in val_images:
                src = os.path.join(emotion_train_path, img_file)
                dst = os.path.join(emotion_val_path, img_file)
                shutil.copy2(src, dst)
            
            print(f"   {emotion}: {len(train_images)} train, {len(val_images)} val")
        
        print(f"\n✅ Validation split created!")
        print(f"📁 Validation set: {val_path}")

def main():
    """Main function for dataset improvement"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Improve emotion detection dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--dataset-path',
        type=str,
        default='dataset',
        help='Path to dataset directory'
    )
    
    parser.add_argument(
        '--action',
        choices=['balance', 'improve-quality', 'create-val'],
        required=True,
        help='Action to perform'
    )
    
    parser.add_argument(
        '--target-samples',
        type=int,
        help='Target samples per class for balancing'
    )
    
    parser.add_argument(
        '--method',
        choices=['oversample', 'undersample'],
        default='oversample',
        help='Balancing method'
    )
    
    parser.add_argument(
        '--validation-ratio',
        type=float,
        default=0.2,
        help='Validation split ratio'
    )
    
    args = parser.parse_args()
    
    # Initialize improver
    improver = DatasetImprover(args.dataset_path)
    
    # Perform action
    if args.action == 'balance':
        improver.balance_classes(args.target_samples, args.method)
    elif args.action == 'improve-quality':
        improver.improve_image_quality()
    elif args.action == 'create-val':
        improver.create_validation_split(args.validation_ratio)
    
    print(f"\n🎉 Dataset improvement completed!")

if __name__ == "__main__":
    main()
