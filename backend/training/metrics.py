"""
Evaluation Metrics - Phase 5

Accuracy and Word Error Rate (WER) for sign language recognition.
"""

import torch
import numpy as np
from typing import List


def compute_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Compute classification accuracy.
    
    Args:
        predictions: Predicted class indices (batch_size,)
        targets: Ground truth class indices (batch_size,)
        
    Returns:
        Accuracy as float [0, 1]
    """
    correct = (predictions == targets).sum().item()
    total = len(targets)
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def compute_top_k_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5
) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        logits: Model output logits (batch_size, num_classes)
        targets: Ground truth class indices (batch_size,)
        k: Number of top predictions to consider
        
    Returns:
        Top-k accuracy as float [0, 1]
    """
    _, top_k_preds = torch.topk(logits, k, dim=1)
    targets_expanded = targets.unsqueeze(1).expand_as(top_k_preds)
    correct = (top_k_preds == targets_expanded).any(dim=1).sum().item()
    total = len(targets)
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def levenshtein_distance(seq1: List[int], seq2: List[int]) -> int:
    """
    Compute Levenshtein distance between two sequences.
    
    Args:
        seq1: First sequence
        seq2: Second sequence
        
    Returns:
        Edit distance
    """
    m, n = len(seq1), len(seq2)
    
    # Create DP table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # Initialize
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # Deletion
                    dp[i][j - 1],      # Insertion
                    dp[i - 1][j - 1]   # Substitution
                )
                
    return dp[m][n]


def compute_wer(
    predictions: List[List[int]],
    references: List[List[int]]
) -> float:
    """
    Compute Word Error Rate (WER) for sequence predictions.
    
    WER = (Substitutions + Deletions + Insertions) / Total Reference Words
    
    Args:
        predictions: List of predicted sequences
        references: List of reference sequences
        
    Returns:
        WER as float [0, inf] (0 is perfect, >1 means more errors than words)
    """
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have same length")
        
    total_distance = 0
    total_length = 0
    
    for pred, ref in zip(predictions, references):
        distance = levenshtein_distance(pred, ref)
        total_distance += distance
        total_length += len(ref)
        
    wer = total_distance / total_length if total_length > 0 else 0.0
    return wer


def compute_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        predictions: Predicted class indices (N,)
        targets: Ground truth class indices (N,)
        num_classes: Total number of classes
        
    Returns:
        Confusion matrix (num_classes, num_classes)
    """
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()
    
    for pred, target in zip(predictions, targets):
        if 0 <= pred < num_classes and 0 <= target < num_classes:
            confusion[target, pred] += 1
            
    return confusion


def compute_per_class_accuracy(
    confusion_matrix: np.ndarray
) -> np.ndarray:
    """
    Compute per-class accuracy from confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix (num_classes, num_classes)
        
    Returns:
        Per-class accuracy array (num_classes,)
    """
    class_totals = confusion_matrix.sum(axis=1)
    class_correct = np.diag(confusion_matrix)
    
    # Avoid division by zero
    per_class_acc = np.zeros(len(class_totals))
    mask = class_totals > 0
    per_class_acc[mask] = class_correct[mask] / class_totals[mask]
    
    return per_class_acc
