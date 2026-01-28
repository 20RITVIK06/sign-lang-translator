"""
Convert collected images to training dataset

Processes the collected images and creates train/val/test splits
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter
import random


class ImageDatasetConverter:
    def __init__(self, images_dir="data/images", output_dir="data/processed"):
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def convert(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """Convert image data to training format"""
        print("\n" + "="*60)
        print("CONVERTING IMAGES TO TRAINING DATASET")
        print("="*60)
        
        # Find all sign directories
        sign_dirs = [d for d in self.images_dir.iterdir() if d.is_dir()]
        
        if len(sign_dirs) == 0:
            print(f"❌ No sign directories found in {self.images_dir}")
            print("   Run simple_image_collector.py first!")
            return
        
        print(f"\n📁 Found {len(sign_dirs)} sign classes:")
        
        # Load all data
        all_data = {}
        total_samples = 0
        
        for sign_dir in sign_dirs:
            sign_name = sign_dir.name
            json_files = list(sign_dir.glob("*.json"))
            
            print(f"   {sign_name}: {len(json_files)} samples")
            
            sign_data = []
            for json_file in json_files:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                sign_data.append(data)
            
            all_data[sign_name] = sign_data
            total_samples += len(sign_data)
        
        print(f"\n📊 Total samples: {total_samples}")
        
        # Create label mapping
        labels = sorted(all_data.keys())
        label_to_id = {label: idx for idx, label in enumerate(labels)}
        id_to_label = {idx: label for label, idx in label_to_id.items()}
        
        print(f"\n🏷️  Label Mapping:")
        for label, idx in label_to_id.items():
            print(f"      {idx}: {label}")
        
        # Split data
        train_data = []
        val_data = []
        test_data = []
        
        for sign_name, samples in all_data.items():
            # Shuffle samples
            random.shuffle(samples)
            
            n = len(samples)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            train_data.extend(samples[:n_train])
            val_data.extend(samples[n_train:n_train+n_val])
            test_data.extend(samples[n_train+n_val:])
        
        # Shuffle splits
        random.shuffle(train_data)
        random.shuffle(val_data)
        random.shuffle(test_data)
        
        print(f"\n📦 Data Split:")
        print(f"   Train: {len(train_data)} samples ({len(train_data)/total_samples*100:.1f}%)")
        print(f"   Val:   {len(val_data)} samples ({len(val_data)/total_samples*100:.1f}%)")
        print(f"   Test:  {len(test_data)} samples ({len(test_data)/total_samples*100:.1f}%)")
        
        # Convert to training format and save
        self._save_split(train_data, 'train', label_to_id)
        self._save_split(val_data, 'val', label_to_id)
        self._save_split(test_data, 'test', label_to_id)
        
        # Save label mapping
        label_map_path = self.output_dir / 'label_mapping.json'
        with open(label_map_path, 'w') as f:
            json.dump({
                'label_to_id': label_to_id,
                'id_to_label': id_to_label,
                'num_classes': len(labels)
            }, f, indent=2)
        
        print(f"\n✅ Dataset converted successfully!")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Files created:")
        print(f"      - train.json ({len(train_data)} samples)")
        print(f"      - val.json ({len(val_data)} samples)")
        print(f"      - test.json ({len(test_data)} samples)")
        print(f"      - label_mapping.json")
        
        return {
            'num_classes': len(labels),
            'train_size': len(train_data),
            'val_size': len(val_data),
            'test_size': len(test_data)
        }
    
    def _save_split(self, data, split_name, label_to_id):
        """Save a data split to JSON"""
        output_path = self.output_dir / f'{split_name}.json'
        
        # Convert to training format
        samples = []
        for sample in data:
            samples.append({
                'label': sample['sign_label'],
                'label_id': label_to_id[sample['sign_label']],
                'features': sample['features'],  # Already a list
                'image_file': sample['image_file'],
                'timestamp': sample['timestamp'],
                'has_left_hand': sample['has_left_hand'],
                'has_right_hand': sample['has_right_hand'],
                'has_pose': sample['has_pose']
            })
        
        with open(output_path, 'w') as f:
            json.dump(samples, f)
        
        print(f"   ✓ Saved {output_path}")


def main():
    converter = ImageDatasetConverter(
        images_dir="data/images",
        output_dir="data/processed"
    )
    
    converter.convert(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )


if __name__ == "__main__":
    main()