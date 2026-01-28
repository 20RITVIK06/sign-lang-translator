"""
Sign Language Dataset - Phase 5

PyTorch dataset for loading landmark sequences.
Compatible with MediaPipe outputs.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple


class SignLanguageDataset(Dataset):
    """
    Dataset for sign language landmark sequences.
    
    Expected data format:
    - Each sample is a sequence of landmark features
    - Labels are sign class indices
    - Supports variable-length sequences with padding
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        sequence_length: int = 60,
        feature_dim: int = 218,
        augment: bool = False
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing dataset files
            split: Dataset split ('train', 'val', 'test')
            sequence_length: Fixed sequence length (pad/truncate)
            feature_dim: Feature dimension per frame
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.augment = augment
        
        # Load dataset metadata
        self.samples = self._load_samples()
        self.label_map = self._load_label_map()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        
    def _load_samples(self) -> List[Dict]:
        """Load sample metadata"""
        samples_file = self.data_dir / f"{self.split}_samples.json"
        
        if not samples_file.exists():
            print(f"Warning: {samples_file} not found, returning empty dataset")
            return []
            
        with open(samples_file, 'r') as f:
            samples = json.load(f)
            
        return samples
        
    def _load_label_map(self) -> Dict[str, int]:
        """Load label to index mapping"""
        label_map_file = self.data_dir / "label_map.json"
        
        if not label_map_file.exists():
            print(f"Warning: {label_map_file} not found, using empty label map")
            return {}
            
        with open(label_map_file, 'r') as f:
            label_map = json.load(f)
            
        return label_map
        
    def __len__(self) -> int:
        """Dataset size"""
        return len(self.samples)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (features, label, mask)
            - features: (sequence_length, feature_dim)
            - label: scalar class index
            - mask: (sequence_length,) True for valid positions
        """
        sample = self.samples[idx]
        
        # Load features
        features_file = self.data_dir / sample["features_path"]
        features = np.load(features_file).astype(np.float32)
        
        # Get label
        label_str = sample["label"]
        label = self.label_map.get(label_str, 0)
        
        # Pad or truncate to fixed length
        seq_len = len(features)
        mask = np.ones(self.sequence_length, dtype=bool)
        
        if seq_len < self.sequence_length:
            # Pad
            pad_length = self.sequence_length - seq_len
            features = np.pad(
                features,
                ((0, pad_length), (0, 0)),
                mode='constant',
                constant_values=0
            )
            mask[seq_len:] = False
        elif seq_len > self.sequence_length:
            # Truncate
            features = features[:self.sequence_length]
            
        # Apply augmentation if enabled
        if self.augment and self.split == "train":
            features = self._augment(features, mask)
            
        # Convert to tensors
        features_tensor = torch.from_numpy(features)
        label_tensor = torch.tensor(label, dtype=torch.long)
        mask_tensor = torch.from_numpy(mask)
        
        return features_tensor, label_tensor, mask_tensor
        
    def _augment(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation.
        
        Args:
            features: Feature sequence
            mask: Valid position mask
            
        Returns:
            Augmented features
        """
        # Random noise
        if np.random.rand() < 0.3:
            noise = np.random.normal(0, 0.01, features.shape).astype(np.float32)
            features = features + noise * mask[:, np.newaxis]
            
        # Random scaling
        if np.random.rand() < 0.3:
            scale = np.random.uniform(0.9, 1.1)
            features = features * scale
            
        # Time warping (simple version)
        if np.random.rand() < 0.2:
            valid_len = mask.sum()
            if valid_len > 10:
                # Randomly drop some frames
                keep_ratio = np.random.uniform(0.8, 1.0)
                keep_len = int(valid_len * keep_ratio)
                indices = np.sort(np.random.choice(valid_len, keep_len, replace=False))
                features[:keep_len] = features[indices]
                features[keep_len:valid_len] = 0
                
        return features
        
    def get_label_name(self, label_idx: int) -> str:
        """Get label name from index"""
        inv_map = {v: k for k, v in self.label_map.items()}
        return inv_map.get(label_idx, "UNKNOWN")
        
    @staticmethod
    def collate_fn(batch):
        """
        Custom collate function for DataLoader.
        
        Args:
            batch: List of (features, label, mask) tuples
            
        Returns:
            Batched tensors
        """
        features, labels, masks = zip(*batch)
        
        features_batch = torch.stack(features)
        labels_batch = torch.stack(labels)
        masks_batch = torch.stack(masks)
        
        return features_batch, labels_batch, masks_batch
