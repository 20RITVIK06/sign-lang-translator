"""
Sequence Builder - Phase 3

Groups landmark frames into temporal sequences using sliding windows.
Maintains temporal order for model input.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from collections import deque


@dataclass
class SequenceData:
    """Container for a temporal sequence of landmarks"""
    features: np.ndarray  # Shape: (sequence_length, feature_dim)
    timestamps: np.ndarray  # Shape: (sequence_length,)
    frame_ids: List[int]
    sequence_id: int
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "sequence_id": self.sequence_id,
            "sequence_length": len(self.features),
            "feature_dim": self.features.shape[1] if len(self.features) > 0 else 0,
            "frame_ids": self.frame_ids,
            "timestamps": self.timestamps.tolist()
        }


class SequenceBuilder:
    """
    Builds temporal sequences from landmark frames using sliding windows.
    Handles variable-length sequences and missing data.
    """
    
    def __init__(
        self,
        sequence_length: int = 60,
        stride: int = 15,
        feature_dim: int = 218,  # 63 + 63 + 92 (hands + pose)
        min_sequence_length: int = 30
    ):
        """
        Initialize sequence builder.
        
        Args:
            sequence_length: Number of frames per sequence (60-120 recommended)
            stride: Number of frames to slide window (overlap = length - stride)
            feature_dim: Dimension of feature vector per frame
            min_sequence_length: Minimum frames required for valid sequence
        """
        self.sequence_length = sequence_length
        self.stride = stride
        self.feature_dim = feature_dim
        self.min_sequence_length = min_sequence_length
        
        # Sliding window buffer
        self.frame_buffer = deque(maxlen=sequence_length)
        
        # Sequence counter
        self.sequence_count = 0
        
        # Statistics
        self.frames_added = 0
        self.sequences_created = 0
        
    def add_frame(
        self,
        feature_vector: np.ndarray,
        timestamp: float,
        frame_id: int
    ):
        """
        Add a frame to the buffer.
        
        Args:
            feature_vector: Feature vector for this frame (feature_dim,)
            timestamp: Frame timestamp
            frame_id: Frame identifier
        """
        if len(feature_vector) != self.feature_dim:
            raise ValueError(
                f"Feature vector dimension mismatch: "
                f"expected {self.feature_dim}, got {len(feature_vector)}"
            )
            
        self.frame_buffer.append({
            "features": feature_vector,
            "timestamp": timestamp,
            "frame_id": frame_id
        })
        
        self.frames_added += 1
        
    def can_create_sequence(self) -> bool:
        """Check if buffer has enough frames for a sequence"""
        return len(self.frame_buffer) >= self.min_sequence_length
        
    def create_sequence(self, force: bool = False) -> Optional[SequenceData]:
        """
        Create a sequence from current buffer.
        
        Args:
            force: Create sequence even if buffer not full
            
        Returns:
            SequenceData or None if not enough frames
        """
        buffer_size = len(self.frame_buffer)
        
        # Check if we have enough frames
        if not force and buffer_size < self.sequence_length:
            if buffer_size < self.min_sequence_length:
                return None
                
        if buffer_size == 0:
            return None
            
        # Extract data from buffer
        features_list = []
        timestamps_list = []
        frame_ids_list = []
        
        for frame_data in self.frame_buffer:
            features_list.append(frame_data["features"])
            timestamps_list.append(frame_data["timestamp"])
            frame_ids_list.append(frame_data["frame_id"])
            
        # Convert to arrays
        features = np.array(features_list, dtype=np.float32)
        timestamps = np.array(timestamps_list, dtype=np.float32)
        
        # Pad if necessary
        if len(features) < self.sequence_length:
            pad_length = self.sequence_length - len(features)
            features = np.pad(
                features,
                ((0, pad_length), (0, 0)),
                mode='constant',
                constant_values=0
            )
            timestamps = np.pad(
                timestamps,
                (0, pad_length),
                mode='edge'
            )
            
        sequence = SequenceData(
            features=features,
            timestamps=timestamps,
            frame_ids=frame_ids_list,
            sequence_id=self.sequence_count
        )
        
        self.sequence_count += 1
        self.sequences_created += 1
        
        return sequence
        
    def create_sliding_sequences(self) -> List[SequenceData]:
        """
        Create multiple overlapping sequences using sliding window.
        
        Returns:
            List of SequenceData objects
        """
        sequences = []
        buffer_size = len(self.frame_buffer)
        
        if buffer_size < self.min_sequence_length:
            return sequences
            
        # Create sequences with stride
        for start_idx in range(0, buffer_size - self.min_sequence_length + 1, self.stride):
            end_idx = min(start_idx + self.sequence_length, buffer_size)
            
            # Extract window
            window_data = list(self.frame_buffer)[start_idx:end_idx]
            
            features_list = [d["features"] for d in window_data]
            timestamps_list = [d["timestamp"] for d in window_data]
            frame_ids_list = [d["frame_id"] for d in window_data]
            
            features = np.array(features_list, dtype=np.float32)
            timestamps = np.array(timestamps_list, dtype=np.float32)
            
            # Pad if necessary
            if len(features) < self.sequence_length:
                pad_length = self.sequence_length - len(features)
                features = np.pad(
                    features,
                    ((0, pad_length), (0, 0)),
                    mode='constant',
                    constant_values=0
                )
                timestamps = np.pad(
                    timestamps,
                    (0, pad_length),
                    mode='edge'
                )
                
            sequence = SequenceData(
                features=features,
                timestamps=timestamps,
                frame_ids=frame_ids_list,
                sequence_id=self.sequence_count
            )
            
            sequences.append(sequence)
            self.sequence_count += 1
            
        self.sequences_created += len(sequences)
        return sequences
        
    def reset(self):
        """Clear buffer and reset state"""
        self.frame_buffer.clear()
        
    def get_stats(self) -> dict:
        """Get builder statistics"""
        return {
            "frames_added": self.frames_added,
            "sequences_created": self.sequences_created,
            "current_buffer_size": len(self.frame_buffer),
            "sequence_length": self.sequence_length,
            "stride": self.stride,
            "feature_dim": self.feature_dim
        }
