"""
Data Collection Tool - Capture and label sign language videos

This tool helps you:
1. Record sign language gestures
2. Label them with sign names
3. Save as training data
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import cv2
import json
import time
import numpy as np
from datetime import datetime
from capture import CameraCapture
from extraction import MediaPipeExtractor, LandmarkNormalizer


class DataCollector:
    def __init__(self, output_dir="data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.camera = CameraCapture(camera_id=0, target_fps=30)
        self.extractor = MediaPipeExtractor(
            enable_hands=True,
            enable_pose=True,
            enable_face=False
        )
        self.normalizer = LandmarkNormalizer()
        
        self.current_sign = None
        self.recording = False
        self.recorded_frames = []
        
    def start(self):
        """Start the data collection interface"""
        self.camera.start()
        print("\n" + "="*60)
        print("SIGN LANGUAGE DATA COLLECTOR")
        print("="*60)
        print("\nControls:")
        print("  SPACE - Start/Stop recording")
        print("  S     - Save current recording")
        print("  D     - Discard current recording")
        print("  Q     - Quit")
        print("\nInstructions:")
        print("1. Type the sign name (e.g., 'HELLO', 'THANK_YOU')")
        print("2. Press SPACE to start recording")
        print("3. Perform the sign (aim for 2-3 seconds)")
        print("4. Press SPACE to stop recording")
        print("5. Press S to save or D to discard")
        print("="*60 + "\n")
        
        # Get sign name
        self.current_sign = input("Enter sign name: ").strip().upper()
        if not self.current_sign:
            print("No sign name provided. Exiting.")
            return
            
        print(f"\nRecording sign: {self.current_sign}")
        print("Press SPACE when ready to record...\n")
        
        try:
            while True:
                frame_data = self.camera.get_latest_frame()
                
                if frame_data is not None:
                    frame = frame_data.frame.copy()
                    
                    # Extract landmarks
                    landmarks = self.extractor.extract(
                        frame_data.frame,
                        frame_data.timestamp,
                        frame_data.frame_id
                    )
                    
                    # Draw landmarks on frame
                    self._draw_landmarks(frame, landmarks)
                    
                    # If recording, save the data
                    if self.recording:
                        # Normalize landmarks
                        left_norm = self.normalizer.normalize_hand_landmarks(landmarks.left_hand)
                        right_norm = self.normalizer.normalize_hand_landmarks(landmarks.right_hand)
                        pose_norm = self.normalizer.normalize_pose_landmarks(landmarks.pose)
                        
                        # Create feature vector
                        features = self.normalizer.create_feature_vector(
                            left_norm, right_norm, pose_norm, None, include_face=False
                        )
                        
                        self.recorded_frames.append({
                            'timestamp': landmarks.timestamp,
                            'frame_id': landmarks.frame_id,
                            'features': features.tolist(),
                            'has_left_hand': left_norm is not None,
                            'has_right_hand': right_norm is not None,
                            'has_pose': pose_norm is not None
                        })
                        
                        # Show recording indicator
                        cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
                        cv2.putText(frame, "REC", (60, 40), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Show info
                    info_text = f"Sign: {self.current_sign} | Frames: {len(self.recorded_frames)}"
                    cv2.putText(frame, info_text, (10, frame.shape[0] - 20),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    if not self.recording and len(self.recorded_frames) == 0:
                        cv2.putText(frame, "Press SPACE to start recording", 
                                  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    elif not self.recording and len(self.recorded_frames) > 0:
                        cv2.putText(frame, "Press S to SAVE or D to DISCARD", 
                                  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    # Display frame
                    cv2.imshow('Data Collector', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' '):  # SPACE - toggle recording
                    self.recording = not self.recording
                    if self.recording:
                        print(f"🔴 Recording started...")
                        self.recorded_frames = []
                    else:
                        print(f"⏸️  Recording stopped. Captured {len(self.recorded_frames)} frames")
                        
                elif key == ord('s') and not self.recording and len(self.recorded_frames) > 0:
                    # Save recording
                    self._save_recording()
                    
                elif key == ord('d') and not self.recording and len(self.recorded_frames) > 0:
                    # Discard recording
                    print("🗑️  Recording discarded")
                    self.recorded_frames = []
                    
                elif key == ord('q'):
                    break
                    
        finally:
            self.cleanup()
    
    def _draw_landmarks(self, frame, landmarks):
        """Draw landmarks on frame for visual feedback"""
        h, w = frame.shape[:2]
        
        # Draw left hand
        if landmarks.left_hand is not None:
            for point in landmarks.left_hand:
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        
        # Draw right hand
        if landmarks.right_hand is not None:
            for point in landmarks.right_hand:
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)
        
        # Draw pose (upper body only)
        if landmarks.pose is not None:
            for i in range(min(11, len(landmarks.pose))):  # First 11 points
                point = landmarks.pose[i]
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
    
    def _save_recording(self):
        """Save the recorded data"""
        if len(self.recorded_frames) < 30:
            print(f"⚠️  Recording too short ({len(self.recorded_frames)} frames). Need at least 30 frames.")
            return
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.current_sign}_{timestamp}.json"
        filepath = self.output_dir / filename
        
        # Prepare data
        data = {
            'sign_label': self.current_sign,
            'timestamp': timestamp,
            'num_frames': len(self.recorded_frames),
            'fps': 30,
            'feature_dim': 218,
            'frames': self.recorded_frames
        }
        
        # Save to JSON
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Saved: {filepath}")
        print(f"   Frames: {len(self.recorded_frames)}")
        print(f"   Duration: {len(self.recorded_frames)/30:.1f} seconds")
        
        # Reset for next recording
        self.recorded_frames = []
        
        # Ask for next sign
        next_sign = input("\nEnter next sign name (or press Enter to record same sign again, Q to quit): ").strip().upper()
        if next_sign == 'Q':
            raise KeyboardInterrupt
        elif next_sign:
            self.current_sign = next_sign
            print(f"\nRecording sign: {self.current_sign}")
    
    def cleanup(self):
        """Cleanup resources"""
        cv2.destroyAllWindows()
        self.camera.stop()
        self.extractor.close()
        print("\n✅ Data collector closed")


def main():
    collector = DataCollector(output_dir="data/raw")
    try:
        collector.start()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        collector.cleanup()


if __name__ == "__main__":
    main()
