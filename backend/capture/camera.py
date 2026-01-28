"""
Camera Capture Module - Phase 1

Captures video frames from webcam or mobile camera.
Supports 20-30 FPS with in-memory frame storage.
"""

import cv2
import numpy as np
import time
from dataclasses import dataclass
from typing import Optional, Tuple
from queue import Queue
import threading


@dataclass
class FrameData:
    """Container for captured frame with metadata"""
    frame: np.ndarray  # RGB image array
    timestamp: float  # Unix timestamp in seconds
    frame_id: int  # Sequential frame number
    width: int
    height: int
    
    def to_dict(self):
        """Convert to dictionary (without frame data for logging)"""
        return {
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "width": self.width,
            "height": self.height
        }


class CameraCapture:
    """
    Handles real-time camera capture with configurable FPS.
    Stores frames in memory and provides streaming interface.
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        target_fps: int = 30,
        frame_width: int = 640,
        frame_height: int = 480,
        buffer_size: int = 60
    ):
        """
        Initialize camera capture.
        
        Args:
            camera_id: Camera device ID (0 for default webcam)
            target_fps: Target frames per second (20-30 recommended)
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            buffer_size: Maximum frames to keep in memory buffer
        """
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.buffer_size = buffer_size
        
        # Frame buffer (circular queue)
        self.frame_buffer = Queue(maxsize=buffer_size)
        
        # Capture state
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_capturing = False
        self.capture_thread: Optional[threading.Thread] = None
        
        # Statistics
        self.frame_count = 0
        self.start_time = None
        self.actual_fps = 0.0
        
    def start(self) -> bool:
        """
        Start camera capture in background thread.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self.is_capturing:
            print("Camera already capturing")
            return True
            
        # Initialize camera
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print(f"Failed to open camera {self.camera_id}")
            return False
            
        # Configure camera
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        # Start capture thread
        self.is_capturing = True
        self.start_time = time.time()
        self.frame_count = 0
        
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        print(f"Camera started: {self.frame_width}x{self.frame_height} @ {self.target_fps} FPS")
        return True
        
    def stop(self):
        """Stop camera capture and release resources"""
        self.is_capturing = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)
            
        if self.cap:
            self.cap.release()
            self.cap = None
            
        print(f"Camera stopped. Captured {self.frame_count} frames")
        
    def _capture_loop(self):
        """Background thread for continuous frame capture"""
        frame_interval = 1.0 / self.target_fps
        last_capture_time = time.time()
        
        while self.is_capturing:
            current_time = time.time()
            
            # Maintain target FPS
            if current_time - last_capture_time < frame_interval:
                time.sleep(0.001)  # Small sleep to prevent CPU spinning
                continue
                
            # Capture frame
            ret, frame = self.cap.read()
            
            if not ret:
                print("Failed to read frame")
                continue
                
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Create frame data
            frame_data = FrameData(
                frame=frame_rgb,
                timestamp=current_time,
                frame_id=self.frame_count,
                width=frame_rgb.shape[1],
                height=frame_rgb.shape[0]
            )
            
            # Add to buffer (drop oldest if full)
            if self.frame_buffer.full():
                try:
                    self.frame_buffer.get_nowait()
                except:
                    pass
                    
            self.frame_buffer.put(frame_data)
            
            # Update statistics
            self.frame_count += 1
            last_capture_time = current_time
            
            # Calculate actual FPS every second
            if self.frame_count % 30 == 0:
                elapsed = current_time - self.start_time
                self.actual_fps = self.frame_count / elapsed if elapsed > 0 else 0
                
    def get_latest_frame(self) -> Optional[FrameData]:
        """
        Get the most recent frame from buffer.
        
        Returns:
            Latest FrameData or None if buffer is empty
        """
        if self.frame_buffer.empty():
            return None
            
        # Get all frames and return the latest
        latest = None
        while not self.frame_buffer.empty():
            try:
                latest = self.frame_buffer.get_nowait()
            except:
                break
                
        return latest
        
    def get_frame_batch(self, batch_size: int = 30) -> list[FrameData]:
        """
        Get a batch of recent frames.
        
        Args:
            batch_size: Number of frames to retrieve
            
        Returns:
            List of FrameData objects (may be less than batch_size)
        """
        frames = []
        for _ in range(batch_size):
            if self.frame_buffer.empty():
                break
            try:
                frames.append(self.frame_buffer.get_nowait())
            except:
                break
                
        return frames
        
    def get_stats(self) -> dict:
        """Get capture statistics"""
        return {
            "is_capturing": self.is_capturing,
            "frame_count": self.frame_count,
            "target_fps": self.target_fps,
            "actual_fps": round(self.actual_fps, 2),
            "buffer_size": self.frame_buffer.qsize(),
            "resolution": f"{self.frame_width}x{self.frame_height}"
        }
        
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()
