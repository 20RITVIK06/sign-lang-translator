"""
Phase 6: Real-time Inference API

FastAPI backend with WebSocket support for real-time sign language recognition.
"""

from .server import app
from .inference import InferenceEngine

__all__ = ['app', 'InferenceEngine']
