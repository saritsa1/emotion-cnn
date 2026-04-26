import os
import shutil
import zipfile
import json
from collections import defaultdict
from pathlib import Path
import random

def main():
    root_dir = Path(__file__).parent.parent
    old_ds = root_dir / 'balanced_free_dataset'
    
    # OUTPUT OUTSIDE ONEDRIVE TO PREVENT EXTREME I/O THROTTLING
    new_ds = Path(r"C:\Users\niluh\dataset_merged")
    zip_path = root_dir / 'archive.zip'
    
    splits = ['train', 'test', 'val']
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    # 1. Setup new directory structure
    if new_ds.exists():
        print("Clearing existing dataset_merged...")
        shutil.rmtree(new_ds)
        
    for split in splits:
        for emotion in emotions:
            (new_ds / split / emotion).mkdir(parents=True, exist_ok=True)
            
    # Track statistics
    stats = defaultdict(lambda: defaultdict(int))
    
    # 2. Copy old dataset over
    print("Migrating existing balanced_free_dataset images...")
    for split in splits:
        split_dir = old_ds / split
        if split_dir.exists():
            for emotion in emotions:
                emo_dir = split_dir / emotion
                if emo_dir.exists():
                    files = list(emo_dir.glob('*.jpg')) + list(emo_dir.glob('*.png'))
                    for f in files:
                        shutil.copy2(f, new_ds / split / emotion / f.name)
                        stats[split][emotion] += 1
                        
    # Print old stats
    print("Old Dataset Stats:")
    for split in splits:
        total = sum(stats[split].values())
        print(f"  {split.upper()}: {total} images")
    
    # 3. Stream and extract from archive.zip based on limits
    print("\nExtracting & Enforcing Limits on archive.zip (MMAFEDB)...")
    
    # Limits for ONLY the extra images being extracted
    limits = {
        'train': 5000,
        'test': 1000,
        'val': 1000
    }
    
    # Maps MMAFEDB directories to our splits
    split_map = {
        'train': 'train',
        'valid': 'val',
        'test': 'test'
    }
    
    extracted_counts = defaultdict(lambda: defaultdict(int))
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Shuffle order so we get a dynamic sample if we hit limits
        file_list = z.infolist()
        random.shuffle(file_list)
        
        for f in file_list:
            if f.is_dir() or not f.filename.lower().endswith(('.jpg', '.png')):
                continue
                
            parts = f.filename.split('/')
            if len(parts) >= 3:
                # Expected: MMAFEDB/train/angry/....
                z_split_name = parts[-3]
                emotion = parts[-2].lower()
                
                our_split = split_map.get(z_split_name)
                if not our_split or emotion not in emotions:
                    continue
                    
                # Check limits
                if extracted_counts[our_split][emotion] >= limits[our_split]:
                    continue
                    
                # Write to disk
                import io
                from PIL import Image
                
                # Use a reliable name mapping to avoid collisions
                safe_name = f"mmafedb_{our_split}_{emotion}_{extracted_counts[our_split][emotion]}.jpg"
                dest_path = new_ds / our_split / emotion / safe_name
                
                # Just extract bytes directly
                with open(dest_path, 'wb') as out_f:
                    out_f.write(z.read(f))
                    
                extracted_counts[our_split][emotion] += 1
                stats[our_split][emotion] += 1
                
    # 4. Results
    print("\nFinal Dataset Stats:")
    grand_total = 0
    final_stats_info = {}
    
    for split in splits:
        total_split = sum(stats[split].values())
        grand_total += total_split
        print(f"--- {split.upper()} ---")
        final_stats_info[split] = {}
        for emotion in emotions:
            c = stats[split][emotion]
            print(f"  {emotion}: {c}")
            final_stats_info[split][emotion] = c
            
    print(f"\n✅ Build complete! Grand Total: {grand_total} images.")
    
    # Save meta
    meta = {
        "total_images": grand_total,
        "splits": final_stats_info,
        "note": "Merged FER2013 Base + MMAFEDB (Max ~5k Train limit per class)"
    }
    with open(new_ds / 'stats.json', 'w') as f:
        json.dump(meta, f, indent=2)

if __name__ == '__main__':
    main()
