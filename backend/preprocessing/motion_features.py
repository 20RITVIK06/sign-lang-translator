"""
Motion Feature Extractor - Phase 3

Computes velocity and acceleration from landmark sequences.
Adds temporal dynamics to static landmark features.
"""

import numpy as np
from typing import Optional


class MotionFeatureExtractor:
    """
    Extracts motion features (velocity, acceleration) from landmark sequences.
    Enhances temporal modeling with dynamic information.
    """
    
    @staticmethod
    def compute_velocity(
        sequence: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        fps: float = 30.0
    ) -> np.ndarray:
        """
        Compute velocity (first derivative) of landmark sequence.
        
        Args:
            sequence: Landmark sequence (seq_len, feature_dim)
            timestamps: Optional timestamps for variable frame rates
            fps: Frames per second (used if timestamps not provided)
            
        Returns:
            Velocity sequence (seq_len, feature_dim)
        """
        if len(sequence) < 2:
            return np.zeros_like(sequence)
            
        # Compute time deltas
        if timestamps is not None:
            dt = np.diff(timestamps)
            dt = np.concatenate([[dt[0]], dt])  # Pad first frame
            dt = dt[:, np.newaxis]  # Shape: (seq_len, 1)
        else:
            dt = 1.0 / fps
            
        # Compute differences
        velocity = np.zeros_like(sequence)
        velocity[1:] = np.diff(sequence, axis=0) / dt[1:]
        velocity[0] = velocity[1]  # Copy first velocity
        
        return velocity
        
    @staticmethod
    def compute_acceleration(
        sequence: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        fps: float = 30.0
    ) -> np.ndarray:
        """
        Compute acceleration (second derivative) of landmark sequence.
        
        Args:
            sequence: Landmark sequence (seq_len, feature_dim)
            timestamps: Optional timestamps for variable frame rates
            fps: Frames per second (used if timestamps not provided)
            
        Returns:
            Acceleration sequence (seq_len, feature_dim)
        """
        # First compute velocity
        velocity = MotionFeatureExtractor.compute_velocity(
            sequence, timestamps, fps
        )
        
        # Then compute acceleration from velocity
        acceleration = MotionFeatureExtractor.compute_velocity(
            velocity, timestamps, fps
        )
        
        return acceleration
        
    @staticmethod
    def augment_with_motion(
        sequence: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        fps: float = 30.0,
        include_acceleration: bool = True
    ) -> np.ndarray:
        """
        Augment landmark sequence with motion features.
        
        Args:
            sequence: Landmark sequence (seq_len, feature_dim)
            timestamps: Optional timestamps
            fps: Frames per second
            include_acceleration: Whether to include acceleration
            
        Returns:
            Augmented sequence (seq_len, feature_dim * 2 or 3)
        """
        velocity = MotionFeatureExtractor.compute_velocity(
            sequence, timestamps, fps
        )
        
        if include_acceleration:
            acceleration = MotionFeatureExtractor.compute_acceleration(
                sequence, timestamps, fps
            )
            # Concatenate: [position, velocity, acceleration]
            augmented = np.concatenate(
                [sequence, velocity, acceleration],
                axis=1
            )
        else:
            # Concatenate: [position, velocity]
            augmented = np.concatenate(
                [sequence, velocity],
                axis=1
            )
            
        return augmented
        
    @staticmethod
    def compute_hand_distance(
        left_hand: np.ndarray,
        right_hand: np.ndarray
    ) -> np.ndarray:
        """
        Compute distance between hands over time.
        Useful feature for two-handed signs.
        
        Args:
            left_hand: Left hand sequence (seq_len, 21*3)
            right_hand: Right hand sequence (seq_len, 21*3)
            
        Returns:
            Distance sequence (seq_len, 1)
        """
        # Reshape to get wrist positions (first landmark)
        left_wrist = left_hand[:, :3]  # (seq_len, 3)
        right_wrist = right_hand[:, :3]  # (seq_len, 3)
        
        # Compute Euclidean distance
        distance = np.linalg.norm(
            left_wrist - right_wrist,
            axis=1,
            keepdims=True
        )
        
        return distance
        
    @staticmethod
    def compute_hand_orientation(
        hand_landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Compute hand orientation (palm normal vector).
        
        Args:
            hand_landmarks: Hand sequence (seq_len, 21*3)
            
        Returns:
            Orientation vectors (seq_len, 3)
        """
        seq_len = len(hand_landmarks)
        orientations = np.zeros((seq_len, 3), dtype=np.float32)
        
        for i in range(seq_len):
            # Reshape to (21, 3)
            landmarks = hand_landmarks[i].reshape(21, 3)
            
            # Use wrist (0), index MCP (5), pinky MCP (17)
            wrist = landmarks[0]
            index_mcp = landmarks[5]
            pinky_mcp = landmarks[17]
            
            # Compute palm vectors
            v1 = index_mcp - wrist
            v2 = pinky_mcp - wrist
            
            # Cross product gives palm normal
            normal = np.cross(v1, v2)
            
            # Normalize
            norm = np.linalg.norm(normal)
            if norm > 1e-6:
                normal = normal / norm
                
            orientations[i] = normal
            
        return orientations
        
    @staticmethod
    def extract_all_motion_features(
        left_hand: Optional[np.ndarray],
        right_hand: Optional[np.ndarray],
        pose: Optional[np.ndarray],
        timestamps: Optional[np.ndarray] = None,
        fps: float = 30.0
    ) -> dict:
        """
        Extract comprehensive motion features from all landmarks.
        
        Args:
            left_hand: Left hand sequence (seq_len, 63)
            right_hand: Right hand sequence (seq_len, 63)
            pose: Pose sequence (seq_len, 92)
            timestamps: Optional timestamps
            fps: Frames per second
            
        Returns:
            Dictionary of motion features
        """
        features = {}
        
        # Velocity and acceleration for each modality
        if left_hand is not None:
            features["left_hand_velocity"] = MotionFeatureExtractor.compute_velocity(
                left_hand, timestamps, fps
            )
            features["left_hand_acceleration"] = MotionFeatureExtractor.compute_acceleration(
                left_hand, timestamps, fps
            )
            features["left_hand_orientation"] = MotionFeatureExtractor.compute_hand_orientation(
                left_hand
            )
            
        if right_hand is not None:
            features["right_hand_velocity"] = MotionFeatureExtractor.compute_velocity(
                right_hand, timestamps, fps
            )
            features["right_hand_acceleration"] = MotionFeatureExtractor.compute_acceleration(
                right_hand, timestamps, fps
            )
            features["right_hand_orientation"] = MotionFeatureExtractor.compute_hand_orientation(
                right_hand
            )
            
        if pose is not None:
            features["pose_velocity"] = MotionFeatureExtractor.compute_velocity(
                pose, timestamps, fps
            )
            features["pose_acceleration"] = MotionFeatureExtractor.compute_acceleration(
                pose, timestamps, fps
            )
            
        # Inter-hand features
        if left_hand is not None and right_hand is not None:
            features["hand_distance"] = MotionFeatureExtractor.compute_hand_distance(
                left_hand, right_hand
            )
            
        return features
