"""
Test script for complete pipeline (capture -> extract -> sequence).
Run this to verify the full preprocessing pipeline.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from capture import CameraCapture
from extraction import MediaPipeExtractor, LandmarkNormalizer
from preprocessing import SequenceBuilder
import time


def main():
    print("Testing Complete Pipeline")
    print("=" * 50)
    
    # Initialize components
    camera = CameraCapture(camera_id=0, target_fps=30)
    extractor = MediaPipeExtractor(enable_hands=True, enable_pose=True, enable_face=False)
    normalizer = LandmarkNormalizer()
    sequence_builder = SequenceBuilder(sequence_length=60, stride=15, feature_dim=218)
    
    camera.start()
    print("Pipeline initialized")
    print("Show signs to the camera for 15 seconds...")
    
    # Process frames
    start_time = time.time()
    sequences_created = 0
    
    try:
        while time.time() - start_time < 15.0:
            frame_data = camera.get_latest_frame()
            
            if frame_data is not None:
                # Extract landmarks
                landmarks = extractor.extract(
                    frame_data.frame,
                    frame_data.timestamp,
                    frame_data.frame_id
                )
                
                # Normalize
                left_norm = normalizer.normalize_hand_landmarks(landmarks.left_hand)
                right_norm = normalizer.normalize_hand_landmarks(landmarks.right_hand)
                pose_norm = normalizer.normalize_pose_landmarks(landmarks.pose)
                
                # Create feature vector
                features = normalizer.create_feature_vector(
                    left_norm, right_norm, pose_norm, None, include_face=False
                )
                
                # Add to sequence builder
                sequence_builder.add_frame(features, landmarks.timestamp, landmarks.frame_id)
                
                # Try to create sequence
                if sequence_builder.can_create_sequence():
                    sequence = sequence_builder.create_sequence(force=True)
                    if sequence is not None:
                        sequences_created += 1
                        print(f"Sequence {sequences_created} created: "
                              f"shape={sequence.features.shape}, "
                              f"frames={len(sequence.frame_ids)}")
                        
            time.sleep(0.033)  # ~30 FPS
            
    finally:
        camera.stop()
        extractor.close()
        
    # Print final statistics
    print("\nPipeline Statistics:")
    print(f"  Camera: {camera.get_stats()}")
    print(f"  Extractor: {extractor.get_stats()}")
    print(f"  Sequences: {sequence_builder.get_stats()}")
    print(f"  Total sequences created: {sequences_created}")
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
