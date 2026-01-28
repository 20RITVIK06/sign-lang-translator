"""
Simple Image Collector - Automatically capture 200 images per sign class

This tool:
1. Opens camera
2. Shows countdown
3. Automatically captures 200 images per sign
4. Saves images with labels for training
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


class SimpleImageCollector:
    def __init__(self, output_dir="data/images", images_per_class=200):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.images_per_class = images_per_class
        self.camera = CameraCapture(camera_id=0, target_fps=30)
        self.extractor = MediaPipeExtractor(
            enable_hands=True,
            enable_pose=True,
            enable_face=False
        )
        self.normalizer = LandmarkNormalizer()
        
        self.current_sign = None
        self.captured_count = 0
        
    def start(self):
        """Start the simple image collection"""
        self.camera.start()
        
        print("\n" + "="*60)
        print("SIMPLE SIGN LANGUAGE IMAGE COLLECTOR")
        print("="*60)
        print(f"📸 Will capture {self.images_per_class} images per sign")
        print("\nControls:")
        print("  SPACE - Start capturing current sign")
        print("  Q     - Quit")
        print("="*60 + "\n")
        
        try:
            while True:
                # Get sign name
                self.current_sign = input("Enter sign name (or 'q' to quit): ").strip().upper()
                
                if self.current_sign.lower() == 'q':
                    break
                    
                if not self.current_sign:
                    print("Please enter a sign name!")
                    continue
                
                # Create directory for this sign
                sign_dir = self.output_dir / self.current_sign
                sign_dir.mkdir(exist_ok=True)
                
                print(f"\n🎯 Ready to capture {self.images_per_class} images for: {self.current_sign}")
                print("Position yourself and press SPACE when ready...")
                
                # Wait for user to be ready
                self._wait_for_space()
                
                # Capture images
                self._capture_images_for_sign(sign_dir)
                
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        finally:
            self.cleanup()
    
    def _wait_for_space(self):
        """Wait for user to press space while showing camera feed"""
        print("👀 Camera preview - Press SPACE when ready...")
        
        while True:
            frame_data = self.camera.get_latest_frame()
            
            if frame_data is not None:
                frame = frame_data.frame.copy()
                
                # Draw instructions
                cv2.putText(frame, f"Sign: {self.current_sign}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, "Press SPACE when ready", 
                          (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.putText(frame, f"Will capture {self.images_per_class} images", 
                          (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show landmarks for feedback
                landmarks = self.extractor.extract(
                    frame_data.frame, frame_data.timestamp, frame_data.frame_id
                )
                self._draw_landmarks(frame, landmarks)
                
                cv2.imshow('Image Collector - Press SPACE when ready', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                break
            elif key == ord('q'):
                raise KeyboardInterrupt
    
    def _capture_images_for_sign(self, sign_dir):
        """Capture images automatically for the current sign"""
        self.captured_count = 0
        
        # Countdown
        for i in range(3, 0, -1):
            print(f"Starting in {i}...")
            time.sleep(1)
        
        print(f"🔴 CAPTURING {self.images_per_class} IMAGES - START PERFORMING THE SIGN!")
        
        start_time = time.time()
        
        while self.captured_count < self.images_per_class:
            frame_data = self.camera.get_latest_frame()
            
            if frame_data is not None:
                frame = frame_data.frame.copy()
                
                # Extract landmarks
                landmarks = self.extractor.extract(
                    frame_data.frame, frame_data.timestamp, frame_data.frame_id
                )
                
                # Only save if we detect hands (good quality data)
                if landmarks.left_hand is not None or landmarks.right_hand is not None:
                    # Normalize landmarks
                    left_norm = self.normalizer.normalize_hand_landmarks(landmarks.left_hand)
                    right_norm = self.normalizer.normalize_hand_landmarks(landmarks.right_hand)
                    pose_norm = self.normalizer.normalize_pose_landmarks(landmarks.pose)
                    
                    # Create feature vector
                    features = self.normalizer.create_feature_vector(
                        left_norm, right_norm, pose_norm, None, include_face=False
                    )
                    
                    # Save image and features
                    image_filename = f"{self.current_sign}_{self.captured_count:04d}.jpg"
                    features_filename = f"{self.current_sign}_{self.captured_count:04d}.json"
                    
                    # Save image
                    cv2.imwrite(str(sign_dir / image_filename), frame_data.frame)
                    
                    # Save features and metadata
                    data = {
                        'sign_label': self.current_sign,
                        'image_file': image_filename,
                        'timestamp': landmarks.timestamp,
                        'frame_id': landmarks.frame_id,
                        'features': features.tolist(),
                        'has_left_hand': left_norm is not None,
                        'has_right_hand': right_norm is not None,
                        'has_pose': pose_norm is not None
                    }
                    
                    with open(sign_dir / features_filename, 'w') as f:
                        json.dump(data, f)
                    
                    self.captured_count += 1
                    
                    # Show progress every 10 images
                    if self.captured_count % 10 == 0:
                        progress = (self.captured_count / self.images_per_class) * 100
                        print(f"📸 Progress: {self.captured_count}/{self.images_per_class} ({progress:.1f}%)")
                
                # Draw progress on frame
                progress = (self.captured_count / self.images_per_class) * 100
                cv2.putText(frame, f"Capturing: {self.current_sign}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Progress: {self.captured_count}/{self.images_per_class} ({progress:.1f}%)", 
                          (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Draw progress bar
                bar_width = 400
                bar_height = 20
                bar_x, bar_y = 10, 100
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
                fill_width = int((progress / 100) * bar_width)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), (0, 255, 0), -1)
                
                # Show landmarks
                self._draw_landmarks(frame, landmarks)
                
                cv2.imshow('Capturing Images - Keep performing the sign!', frame)
                
                # Check for quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        
        elapsed_time = time.time() - start_time
        
        print(f"\n✅ Completed capturing {self.captured_count} images for {self.current_sign}")
        print(f"   Time taken: {elapsed_time:.1f} seconds")
        print(f"   Saved to: {sign_dir}")
        print(f"   Average: {self.captured_count/elapsed_time:.1f} images/second\n")
    
    def _draw_landmarks(self, frame, landmarks):
        """Draw landmarks on frame for visual feedback"""
        h, w = frame.shape[:2]
        
        # Draw left hand (green)
        if landmarks.left_hand is not None:
            for point in landmarks.left_hand:
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        
        # Draw right hand (blue)
        if landmarks.right_hand is not None:
            for point in landmarks.right_hand:
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)
        
        # Draw pose (yellow)
        if landmarks.pose is not None:
            for i in range(min(11, len(landmarks.pose))):
                point = landmarks.pose[i]
                x, y = int(point[0] * w), int(point[1] * h)
                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
    
    def cleanup(self):
        """Cleanup resources"""
        cv2.destroyAllWindows()
        self.camera.stop()
        self.extractor.close()
        print("\n✅ Image collector closed")


def main():
    print("Simple Image Collector")
    print("This will automatically capture 200 images per sign class")
    
    collector = SimpleImageCollector(
        output_dir="data/images",
        images_per_class=200
    )
    
    try:
        collector.start()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        collector.cleanup()


if __name__ == "__main__":
    main()