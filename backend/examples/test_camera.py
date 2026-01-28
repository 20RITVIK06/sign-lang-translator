"""
Test script for camera capture module.
Run this to verify camera is working correctly.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from capture import CameraCapture
import time


def main():
    print("Testing Camera Capture Module")
    print("=" * 50)
    
    # Create camera capture
    with CameraCapture(camera_id=0, target_fps=30) as camera:
        print(f"Camera started successfully")
        
        # Capture for 5 seconds
        start_time = time.time()
        frame_count = 0
        
        while time.time() - start_time < 5.0:
            frame = camera.get_latest_frame()
            
            if frame is not None:
                frame_count += 1
                print(f"Frame {frame_count}: {frame.width}x{frame.height} @ {frame.timestamp:.3f}")
                
            time.sleep(0.1)
            
        # Print statistics
        stats = camera.get_stats()
        print("\nCamera Statistics:")
        print(f"  Total frames: {stats['frame_count']}")
        print(f"  Target FPS: {stats['target_fps']}")
        print(f"  Actual FPS: {stats['actual_fps']}")
        print(f"  Resolution: {stats['resolution']}")
        
    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
