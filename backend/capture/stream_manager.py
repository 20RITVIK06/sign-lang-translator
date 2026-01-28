"""
Stream Manager - Phase 1

Manages multiple camera streams and provides unified interface.
Supports both webcam and future mobile camera integration.
"""

import asyncio
from typing import Dict, Optional, Callable
from .camera import CameraCapture, FrameData
import base64
import cv2
import numpy as np


class StreamManager:
    """
    Manages multiple camera streams and frame distribution.
    Provides async interface for real-time streaming.
    """
    
    def __init__(self):
        self.streams: Dict[str, CameraCapture] = {}
        self.callbacks: Dict[str, list[Callable]] = {}
        
    def create_stream(
        self,
        stream_id: str,
        camera_id: int = 0,
        target_fps: int = 30,
        frame_width: int = 640,
        frame_height: int = 480
    ) -> bool:
        """
        Create a new camera stream.
        
        Args:
            stream_id: Unique identifier for this stream
            camera_id: Camera device ID
            target_fps: Target frames per second
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            True if created successfully
        """
        if stream_id in self.streams:
            print(f"Stream {stream_id} already exists")
            return False
            
        capture = CameraCapture(
            camera_id=camera_id,
            target_fps=target_fps,
            frame_width=frame_width,
            frame_height=frame_height
        )
        
        if capture.start():
            self.streams[stream_id] = capture
            self.callbacks[stream_id] = []
            print(f"Stream {stream_id} created")
            return True
        else:
            return False
            
    def stop_stream(self, stream_id: str):
        """Stop and remove a stream"""
        if stream_id in self.streams:
            self.streams[stream_id].stop()
            del self.streams[stream_id]
            del self.callbacks[stream_id]
            print(f"Stream {stream_id} stopped")
            
    def stop_all_streams(self):
        """Stop all active streams"""
        for stream_id in list(self.streams.keys()):
            self.stop_stream(stream_id)
            
    def get_stream(self, stream_id: str) -> Optional[CameraCapture]:
        """Get a specific stream"""
        return self.streams.get(stream_id)
        
    def get_latest_frame(self, stream_id: str) -> Optional[FrameData]:
        """Get latest frame from a stream"""
        stream = self.streams.get(stream_id)
        if stream:
            return stream.get_latest_frame()
        return None
        
    def register_callback(self, stream_id: str, callback: Callable):
        """Register a callback for new frames"""
        if stream_id in self.callbacks:
            self.callbacks[stream_id].append(callback)
            
    async def stream_frames(self, stream_id: str, interval: float = 0.033):
        """
        Async generator that yields frames from a stream.
        
        Args:
            stream_id: Stream to read from
            interval: Time between frame checks (default ~30 FPS)
            
        Yields:
            FrameData objects
        """
        stream = self.streams.get(stream_id)
        if not stream:
            return
            
        while stream.is_capturing:
            frame = stream.get_latest_frame()
            if frame:
                yield frame
                
                # Notify callbacks
                for callback in self.callbacks.get(stream_id, []):
                    try:
                        callback(frame)
                    except Exception as e:
                        print(f"Callback error: {e}")
                        
            await asyncio.sleep(interval)
            
    def get_all_stats(self) -> Dict[str, dict]:
        """Get statistics for all streams"""
        return {
            stream_id: stream.get_stats()
            for stream_id, stream in self.streams.items()
        }
        
    @staticmethod
    def encode_frame_jpeg(frame_data: FrameData, quality: int = 85) -> str:
        """
        Encode frame as JPEG base64 string for transmission.
        
        Args:
            frame_data: Frame to encode
            quality: JPEG quality (0-100)
            
        Returns:
            Base64 encoded JPEG string
        """
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame_data.frame, cv2.COLOR_RGB2BGR)
        
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        
        # Convert to base64
        jpg_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jpg_base64
        
    @staticmethod
    def decode_frame_jpeg(base64_str: str) -> Optional[FrameData]:
        """
        Decode base64 JPEG string to FrameData.
        Useful for mobile camera frames sent over network.
        
        Args:
            base64_str: Base64 encoded JPEG
            
        Returns:
            FrameData or None if decode fails
        """
        try:
            # Decode base64
            jpg_bytes = base64.b64decode(base64_str)
            
            # Decode JPEG
            nparr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                return None
                
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            return FrameData(
                frame=frame_rgb,
                timestamp=asyncio.get_event_loop().time(),
                frame_id=0,  # Will be set by caller
                width=frame_rgb.shape[1],
                height=frame_rgb.shape[0]
            )
            
        except Exception as e:
            print(f"Frame decode error: {e}")
            return None
