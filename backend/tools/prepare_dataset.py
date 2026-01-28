"""
Dataset Preparation Tool

Converts collected JSON files into training-ready format:
- Splits into train/val/test sets
- Creates label mappings
- Generates dataset statistics
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter
import random


class DatasetPreparator:
    def __init__(self, raw_data_dir="data/raw", output_dir="data/processed"):
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def prepare(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """Prepare dataset from raw JSON files"""
        print("\n" + "="*60)
        print("DATASET PREPARATION")
        print("="*60)
        
        # Load all JSON files
        json_files = list(self.raw_data_dir.glob("*.json"))
        
        if len(json_files) == 0:
            print(f"❌ No data files found in {self.raw_data_dir}")
            print("   Run data_collector.py first to collect training data")
            return
        
        print(f"\n📁 Found {len(json_files)} recordings")
        
        # Load and organize data by label
        data_by_label = {}
        total_frames = 0
        
        for json_file in json_files:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            label = data['sign_label']
            if label not in data_by_label:
                data_by_label[label] = []
            
            data_by_label[label].append(data)
            total_frames += data['num_frames']
        
        # Print statistics
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total recordings: {len(json_files)}")
        print(f"   Total frames: {total_frames}")
        print(f"   Unique signs: {len(data_by_label)}")
        print(f"\n   Recordings per sign:")
        for label, recordings in sorted(data_by_label.items()):
            print(f"      {label}: {len(recordings)} recordings")
        
        # Check minimum requirements
        min_recordings_per_sign = min(len(recordings) for recordings in data_by_label.values())
        if min_recordings_per_sign < 5:
            print(f"\n⚠️  Warning: Some signs have less than 5 recordings")
            print(f"   Recommended: At least 10-20 recordings per sign for good results")
        
        # Create label mapping
        labels = sorted(data_by_label.keys())
        label_to_id = {label: idx for idx, label in enumerate(labels)}
        id_to_label = {idx: label for label, idx in label_to_id.items()}
        
        print(f"\n🏷️  Label Mapping:")
        for label, idx in label_to_id.items():
            print(f"      {idx}: {label}")
        
        # Split data
        train_data = []
        val_data = []
        test_data = []
        
        for label, recordings in data_by_label.items():
            # Shuffle recordings
            random.shuffle(recordings)
            
            n = len(recordings)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            train_data.extend(recordings[:n_train])
            val_data.extend(recordings[n_train:n_train+n_val])
            test_data.extend(recordings[n_train+n_val:])
        
        # Shuffle splits
        random.shuffle(train_data)
        random.shuffle(val_data)
        random.shuffle(test_data)
        
        print(f"\n📦 Data Split:")
        print(f"   Train: {len(train_data)} recordings ({len(train_data)/len(json_files)*100:.1f}%)")
        print(f"   Val:   {len(val_data)} recordings ({len(val_data)/len(json_files)*100:.1f}%)")
        print(f"   Test:  {len(test_data)} recordings ({len(test_data)/len(json_files)*100:.1f}%)")
        
        # Save processed data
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
        
        print(f"\n✅ Dataset prepared successfully!")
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
        for recording in data:
            # Extract features from frames
            features = np.array([frame['features'] for frame in recording['frames']])
            
            samples.append({
                'label': recording['sign_label'],
                'label_id': label_to_id[recording['sign_label']],
                'features': features.tolist(),
                'num_frames': len(features),
                'timestamp': recording['timestamp']
            })
        
        with open(output_path, 'w') as f:
            json.dump(samples, f)
        
        print(f"   ✓ Saved {output_path}")


def main():
    preparator = DatasetPreparator(
        raw_data_dir="data/raw",
        output_dir="data/processed"
    )
    
    preparator.prepare(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )


if __name__ == "__main__":
    main()
