"""
Phase 1: Image Capture Module

Handles camera input from webcam and mobile devices.
Captures frames at 20-30 FPS with timestamps.
"""

from .camera import CameraCapture, FrameData
from .stream_manager import StreamManager

__all__ = ['CameraCapture', 'FrameData', 'StreamManager']
