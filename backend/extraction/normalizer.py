"""
Landmark Normalizer - Phase 2

Normalizes landmarks relative to reference points (wrist/shoulder).
Makes features scale-invariant and position-invariant.
"""

import numpy as np
from typing import Optional, List, Tuple


class LandmarkNormalizer:
    """
    Normalizes landmarks for consistent feature representation.
    - Centers landmarks relative to reference point
    - Scales to unit variance
    - Handles missing landmarks
    """
    
    @staticmethod
    def normalize_hand_landmarks(
        landmarks: Optional[List[List[float]]]
    ) -> Optional[np.ndarray]:
        """
        Normalize hand landmarks relative to wrist (point 0).
        
        Args:
            landmarks: 21 x 3 hand landmarks [x, y, z]
            
        Returns:
            Normalized landmarks as numpy array (21, 3) or None
        """
        if landmarks is None or len(landmarks) == 0:
            return None
            
        landmarks_array = np.array(landmarks, dtype=np.float32)
        
        # Reference point: wrist (index 0)
        wrist = landmarks_array[0]
        
        # Center relative to wrist
        centered = landmarks_array - wrist
        
        # Scale normalization: use palm size as reference
        # Distance from wrist to middle finger MCP (point 9)
        palm_size = np.linalg.norm(centered[9])
        
        if palm_size > 1e-6:  # Avoid division by zero
            normalized = centered / palm_size
        else:
            normalized = centered
            
        return normalized
        
    @staticmethod
    def normalize_pose_landmarks(
        landmarks: Optional[List[List[float]]]
    ) -> Optional[np.ndarray]:
        """
        Normalize pose landmarks relative to shoulders.
        Focus on upper body for sign language.
        
        Args:
            landmarks: 33 x 4 pose landmarks [x, y, z, visibility]
            
        Returns:
            Normalized upper body landmarks (11, 4) or None
        """
        if landmarks is None or len(landmarks) == 0:
            return None
            
        landmarks_array = np.array(landmarks, dtype=np.float32)
        
        # Extract upper body landmarks (indices 0-10: face and shoulders)
        # Plus arms (11-22: shoulders to hands)
        upper_body_indices = list(range(11)) + list(range(11, 23))
        upper_body = landmarks_array[upper_body_indices]
        
        # Reference point: midpoint between shoulders
        # Left shoulder: index 11, Right shoulder: index 12
        if len(landmarks_array) > 12:
            left_shoulder = landmarks_array[11][:3]
            right_shoulder = landmarks_array[12][:3]
            shoulder_center = (left_shoulder + right_shoulder) / 2
        else:
            shoulder_center = landmarks_array[0][:3]
            
        # Center coordinates
        centered = upper_body.copy()
        centered[:, :3] -= shoulder_center
        
        # Scale normalization: use shoulder width
        if len(landmarks_array) > 12:
            shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
            if shoulder_width > 1e-6:
                centered[:, :3] /= shoulder_width
                
        return centered
        
    @staticmethod
    def normalize_face_landmarks(
        landmarks: Optional[List[List[float]]],
        sample_rate: int = 10
    ) -> Optional[np.ndarray]:
        """
        Normalize face landmarks.
        Sample subset of points for efficiency (468 points is too many).
        
        Args:
            landmarks: 468 x 3 face landmarks [x, y, z]
            sample_rate: Take every Nth point (default 10 -> 47 points)
            
        Returns:
            Normalized sampled landmarks or None
        """
        if landmarks is None or len(landmarks) == 0:
            return None
            
        landmarks_array = np.array(landmarks, dtype=np.float32)
        
        # Sample landmarks
        sampled = landmarks_array[::sample_rate]
        
        # Reference point: nose tip (approximate center)
        face_center = np.mean(sampled, axis=0)
        
        # Center relative to face center
        centered = sampled - face_center
        
        # Scale normalization: use face size
        face_size = np.max(np.linalg.norm(centered, axis=1))
        
        if face_size > 1e-6:
            normalized = centered / face_size
        else:
            normalized = centered
            
        return normalized
        
    @staticmethod
    def create_feature_vector(
        left_hand: Optional[np.ndarray],
        right_hand: Optional[np.ndarray],
        pose: Optional[np.ndarray],
        face: Optional[np.ndarray],
        include_face: bool = False
    ) -> np.ndarray:
        """
        Combine all landmarks into a single feature vector.
        Handle missing landmarks with zero padding.
        
        Args:
            left_hand: Normalized left hand (21, 3)
            right_hand: Normalized right hand (21, 3)
            pose: Normalized pose (variable, 4)
            face: Normalized face (variable, 3)
            include_face: Whether to include face features
            
        Returns:
            Flattened feature vector
        """
        features = []
        
        # Left hand: 21 x 3 = 63 features
        if left_hand is not None:
            features.append(left_hand.flatten())
        else:
            features.append(np.zeros(21 * 3, dtype=np.float32))
            
        # Right hand: 21 x 3 = 63 features
        if right_hand is not None:
            features.append(right_hand.flatten())
        else:
            features.append(np.zeros(21 * 3, dtype=np.float32))
            
        # Pose: variable size
        if pose is not None:
            features.append(pose.flatten())
        else:
            # Default upper body size
            features.append(np.zeros(23 * 4, dtype=np.float32))
            
        # Face: optional
        if include_face:
            if face is not None:
                features.append(face.flatten())
            else:
                # Sampled face size (468 / 10 = 47 points)
                features.append(np.zeros(47 * 3, dtype=np.float32))
                
        # Concatenate all features
        feature_vector = np.concatenate(features)
        
        return feature_vector
        
    @staticmethod
    def get_feature_dimensions(include_face: bool = False) -> dict:
        """
        Get expected feature dimensions.
        
        Returns:
            Dictionary with dimension information
        """
        dims = {
            "left_hand": 21 * 3,  # 63
            "right_hand": 21 * 3,  # 63
            "pose": 23 * 4,  # 92
            "face": 47 * 3 if include_face else 0,  # 141 or 0
        }
        
        dims["total"] = sum(dims.values())
        
        return dims
