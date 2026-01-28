"""
Inference Engine - Phase 6

Real-time inference for sign language recognition.
"""

import torch
import numpy as np
from typing import Dict, Optional, List
import time


class InferenceEngine:
    """
    Real-time inference engine for sign language recognition.
    Handles model loading, preprocessing, and prediction.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        label_map: Dict[int, str],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        confidence_threshold: float = 0.5
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Trained sign language model
            label_map: Mapping from class indices to sign names
            device: Device for inference
            confidence_threshold: Minimum confidence for predictions
        """
        self.model = model.to(device)
        self.model.eval()
        self.label_map = label_map
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        # Statistics
        self.inference_count = 0
        self.total_inference_time = 0.0
        
    @torch.no_grad()
    def predict(
        self,
        features: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Predict sign from feature sequence.
        
        Args:
            features: Feature sequence (seq_len, feature_dim)
            mask: Optional mask for valid positions (seq_len,)
            
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Convert to tensor
        features_tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        
        if mask is not None:
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(self.device)
            padding_mask = ~mask_tensor
        else:
            padding_mask = None
            
        # Forward pass
        logits = self.model(features_tensor, src_key_padding_mask=padding_mask)
        
        # Get probabilities
        probs = torch.softmax(logits, dim=1)
        confidence, predicted_idx = probs.max(dim=1)
        
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()
        
        # Get sign name
        sign_name = self.label_map.get(predicted_idx, "UNKNOWN")
        
        # Get top-5 predictions
        top5_probs, top5_indices = torch.topk(probs, min(5, probs.size(1)), dim=1)
        top5_predictions = [
            {
                "sign": self.label_map.get(idx.item(), "UNKNOWN"),
                "confidence": prob.item()
            }
            for prob, idx in zip(top5_probs[0], top5_indices[0])
        ]
        
        # Update statistics
        inference_time = time.time() - start_time
        self.inference_count += 1
        self.total_inference_time += inference_time
        
        # Build result
        result = {
            "sign": sign_name,
            "confidence": round(confidence, 4),
            "predicted_class": predicted_idx,
            "top5_predictions": top5_predictions,
            "inference_time_ms": round(inference_time * 1000, 2),
            "is_confident": confidence >= self.confidence_threshold
        }
        
        return result
        
    @torch.no_grad()
    def predict_batch(
        self,
        features_batch: List[np.ndarray],
        masks_batch: Optional[List[np.ndarray]] = None
    ) -> List[Dict]:
        """
        Predict signs from batch of feature sequences.
        
        Args:
            features_batch: List of feature sequences
            masks_batch: Optional list of masks
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i, features in enumerate(features_batch):
            mask = masks_batch[i] if masks_batch else None
            result = self.predict(features, mask)
            results.append(result)
            
        return results
        
    def get_stats(self) -> Dict:
        """Get inference statistics"""
        avg_time = (
            self.total_inference_time / self.inference_count
            if self.inference_count > 0
            else 0
        )
        
        return {
            "inference_count": self.inference_count,
            "avg_inference_time_ms": round(avg_time * 1000, 2),
            "estimated_fps": round(1.0 / avg_time if avg_time > 0 else 0, 2),
            "device": str(self.device)
        }
        
    @staticmethod
    def load_from_checkpoint(
        checkpoint_path: str,
        model_class,
        label_map: Dict[int, str],
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ) -> 'InferenceEngine':
        """
        Load inference engine from checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            model_class: Model class to instantiate
            label_map: Label mapping
            device: Device for inference
            
        Returns:
            InferenceEngine instance
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_config = checkpoint["model_config"]
        
        # Create model
        model = model_class(**model_config)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        # Create inference engine
        engine = InferenceEngine(
            model=model,
            label_map=label_map,
            device=device
        )
        
        print(f"Loaded model from {checkpoint_path}")
        print(f"Model config: {model_config}")
        
        return engine
