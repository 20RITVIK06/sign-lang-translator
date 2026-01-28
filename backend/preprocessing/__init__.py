"""
Phase 3: Temporal Sequence Building

Groups frames into sliding windows and computes motion features.
Produces tensors ready for model input.
"""

from .sequence_builder import SequenceBuilder, SequenceData
from .motion_features import MotionFeatureExtractor

__all__ = ['SequenceBuilder', 'SequenceData', 'MotionFeatureExtractor']
