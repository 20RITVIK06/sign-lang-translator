"""
Test script for MediaPipe landmark extraction.
Run this to verify landmark extraction is working.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from capture import CameraCapture
from extraction import MediaPipeExtractor, LandmarkNormalizer
import time


def main():
    print("Testing MediaPipe Extraction Module")
    print("=" * 50)
    
    # Create extractor
    extractor = MediaPipeExtractor(
        enable_hands=True,
        enable_pose=True,
        enable_face=False  # Disable face for speed
    )
    
    normalizer = LandmarkNormalizer()
    
    # Create camera
    with CameraCapture(camera_id=0, target_fps=30) as camera:
        print("Camera and extractor initialized")
        print("Show your hands to the camera...")
        
        # Process frames for 10 seconds
        start_time = time.time()
        detection_count = 0
        
        while time.time() - start_time < 10.0:
            frame_data = camera.get_latest_frame()
            
            if frame_data is not None:
                # Extract landmarks
                landmarks = extractor.extract(
                    frame_data.frame,
                    frame_data.timestamp,
                    frame_data.frame_id
                )
                
                # Check what was detected
                has_left = landmarks.left_hand is not None
                has_right = landmarks.right_hand is not None
                has_pose = landmarks.pose is not None
                
                if has_left or has_right:
                    detection_count += 1
                    print(f"Frame {frame_data.frame_id}: "
                          f"Left={'✓' if has_left else '✗'} "
                          f"Right={'✓' if has_right else '✗'} "
                          f"Pose={'✓' if has_pose else '✗'}")
                    
                    # Test normalization
                    if has_left:
                        left_norm = normalizer.normalize_hand_landmarks(landmarks.left_hand)
                        print(f"  Left hand normalized shape: {left_norm.shape}")
                        
            time.sleep(0.1)
            
        # Print statistics
        stats = extractor.get_stats()
        print("\nExtraction Statistics:")
        print(f"  Frames processed: {stats['frames_processed']}")
        print(f"  Detections: {detection_count}")
        print(f"  Avg processing time: {stats['avg_processing_time_ms']}ms")
        print(f"  Estimated FPS: {stats['estimated_fps']}")
        
    extractor.close()
    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
