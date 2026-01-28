"""
MediaPipe Keypoint Extractor - Phase 2

Extracts hand, pose, and face landmarks from frames.
Outputs structured JSON with normalized coordinates.
"""

import mediapipe as mp
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict
import time


@dataclass
class LandmarkData:
    """Container for extracted landmarks from a single frame"""
    timestamp: float
    frame_id: int
    left_hand: Optional[List[List[float]]]  # 21 points x [x, y, z]
    right_hand: Optional[List[List[float]]]  # 21 points x [x, y, z]
    pose: Optional[List[List[float]]]  # 33 points x [x, y, z, visibility]
    face: Optional[List[List[float]]]  # 468 points x [x, y, z]
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return asdict(self)
        
    def to_json_dict(self) -> dict:
        """Convert to JSON-serializable dictionary"""
        return {
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "left_hand": self.left_hand,
            "right_hand": self.right_hand,
            "pose": self.pose,
            "face": self.face
        }


class MediaPipeExtractor:
    """
    Extracts landmarks using MediaPipe Hands, Pose, and Face Mesh.
    Processes frames and outputs normalized landmark coordinates.
    """
    
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        enable_hands: bool = True,
        enable_pose: bool = True,
        enable_face: bool = True,
        max_num_hands: int = 2
    ):
        """
        Initialize MediaPipe extractors.
        
        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            enable_hands: Enable hand landmark detection
            enable_pose: Enable pose landmark detection
            enable_face: Enable face mesh detection
            max_num_hands: Maximum number of hands to detect
        """
        self.enable_hands = enable_hands
        self.enable_pose = enable_pose
        self.enable_face = enable_face
        
        # Initialize MediaPipe solutions
        mp_hands = mp.solutions.hands
        mp_pose = mp.solutions.pose
        mp_face_mesh = mp.solutions.face_mesh
        
        # Hand detector
        if self.enable_hands:
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            self.hands = None
            
        # Pose detector
        if self.enable_pose:
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            self.pose = None
            
        # Face mesh detector
        if self.enable_face:
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        else:
            self.face_mesh = None
            
        # Statistics
        self.frames_processed = 0
        self.total_processing_time = 0.0
        
    def extract(self, frame: np.ndarray, timestamp: float, frame_id: int) -> LandmarkData:
        """
        Extract landmarks from a single frame.
        
        Args:
            frame: RGB image array (H, W, 3)
            timestamp: Frame timestamp
            frame_id: Frame identifier
            
        Returns:
            LandmarkData with extracted landmarks
        """
        start_time = time.time()
        
        # Extract hand landmarks
        left_hand = None
        right_hand = None
        if self.hands:
            hands_results = self.hands.process(frame)
            if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    hands_results.multi_hand_landmarks,
                    hands_results.multi_handedness
                ):
                    # Determine if left or right hand
                    hand_label = handedness.classification[0].label
                    
                    # Extract landmarks (21 points)
                    landmarks = [
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks.landmark
                    ]
                    
                    if hand_label == "Left":
                        left_hand = landmarks
                    else:
                        right_hand = landmarks
                        
        # Extract pose landmarks
        pose_landmarks = None
        if self.pose:
            pose_results = self.pose.process(frame)
            if pose_results.pose_landmarks:
                # Extract upper body landmarks (33 points)
                # Include visibility for pose
                pose_landmarks = [
                    [lm.x, lm.y, lm.z, lm.visibility]
                    for lm in pose_results.pose_landmarks.landmark
                ]
                
        # Extract face landmarks
        face_landmarks = None
        if self.face_mesh:
            face_results = self.face_mesh.process(frame)
            if face_results.multi_face_landmarks:
                # Extract face mesh (468 points)
                face_landmarks = [
                    [lm.x, lm.y, lm.z]
                    for lm in face_results.multi_face_landmarks[0].landmark
                ]
                
        # Update statistics
        processing_time = time.time() - start_time
        self.frames_processed += 1
        self.total_processing_time += processing_time
        
        return LandmarkData(
            timestamp=timestamp,
            frame_id=frame_id,
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose_landmarks,
            face=face_landmarks
        )
        
    def extract_batch(
        self,
        frames: List[np.ndarray],
        timestamps: List[float],
        frame_ids: List[int]
    ) -> List[LandmarkData]:
        """
        Extract landmarks from multiple frames.
        
        Args:
            frames: List of RGB image arrays
            timestamps: List of timestamps
            frame_ids: List of frame IDs
            
        Returns:
            List of LandmarkData
        """
        results = []
        for frame, timestamp, frame_id in zip(frames, timestamps, frame_ids):
            landmark_data = self.extract(frame, timestamp, frame_id)
            results.append(landmark_data)
        return results
        
    def get_stats(self) -> dict:
        """Get extraction statistics"""
        avg_time = (
            self.total_processing_time / self.frames_processed
            if self.frames_processed > 0
            else 0
        )
        
        return {
            "frames_processed": self.frames_processed,
            "avg_processing_time_ms": round(avg_time * 1000, 2),
            "estimated_fps": round(1.0 / avg_time if avg_time > 0 else 0, 2),
            "enabled_features": {
                "hands": self.enable_hands,
                "pose": self.enable_pose,
                "face": self.enable_face
            }
        }
        
    def close(self):
        """Release MediaPipe resources"""
        if self.hands:
            self.hands.close()
        if self.pose:
            self.pose.close()
        if self.face_mesh:
            self.face_mesh.close()
            
    def __enter__(self):
        """Context manager entry"""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()
