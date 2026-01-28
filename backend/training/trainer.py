"""
Sign Language Trainer - Phase 5

Training loop with validation and model checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import json
from typing import Optional, Dict
from tqdm import tqdm

from .metrics import compute_accuracy, compute_top_k_accuracy


class SignLanguageTrainer:
    """
    Trainer for sign language recognition model.
    Handles training, validation, checkpointing, and ONNX export.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "checkpoints"
    ):
        """
        Initialize trainer.
        
        Args:
            model: Sign language model
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }
        
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for features, labels, masks in pbar:
            # Move to device
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Create padding mask (True for padded positions)
            padding_mask = ~masks
            
            logits = self.model(features, src_key_padding_mask=padding_mask)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            predictions = logits.argmax(dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = compute_accuracy(
            torch.tensor(all_predictions),
            torch.tensor(all_targets)
        )
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy
        }
        
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model.
        
        Returns:
            Dictionary with validation metrics
        """
        if self.val_loader is None:
            return {}
            
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_logits = []
        
        for features, labels, masks in tqdm(self.val_loader, desc="Validation"):
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)
            
            padding_mask = ~masks
            logits = self.model(features, src_key_padding_mask=padding_mask)
            loss = self.criterion(logits, labels)
            
            total_loss += loss.item()
            predictions = logits.argmax(dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_logits.append(logits.cpu())
            
        # Compute metrics
        avg_loss = total_loss / len(self.val_loader)
        accuracy = compute_accuracy(
            torch.tensor(all_predictions),
            torch.tensor(all_targets)
        )
        
        all_logits = torch.cat(all_logits, dim=0)
        top5_acc = compute_top_k_accuracy(
            all_logits,
            torch.tensor(all_targets),
            k=5
        )
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "top5_accuracy": top5_acc
        }
        
    def train(self, num_epochs: int):
        """
        Train for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            
            print(f"\nEpoch {epoch}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Train Acc:  {train_metrics['accuracy']:.4f}")
            
            # Validate
            if self.val_loader is not None:
                val_metrics = self.validate()
                self.history["val_loss"].append(val_metrics["loss"])
                self.history["val_acc"].append(val_metrics["accuracy"])
                
                print(f"  Val Loss:   {val_metrics['loss']:.4f}")
                print(f"  Val Acc:    {val_metrics['accuracy']:.4f}")
                print(f"  Val Top-5:  {val_metrics['top5_accuracy']:.4f}")
                
                # Learning rate scheduling
                self.scheduler.step(val_metrics["loss"])
                
                # Save best model
                if val_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["loss"]
                    self.save_checkpoint("best_model.pt")
                    print("  ✓ Saved best model")
                    
            # Save regular checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch}.pt")
                
        print("\nTraining complete!")
        
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "model_config": self.model.get_config()
        }
        
        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint_path = self.checkpoint_dir / filename
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        
    def export_onnx(self, filename: str = "model.onnx", sequence_length: int = 60):
        """
        Export model to ONNX format.
        
        Args:
            filename: Output filename
            sequence_length: Sequence length for export
        """
        self.model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(
            1, sequence_length, self.model.input_dim
        ).to(self.device)
        
        dummy_mask = torch.zeros(1, sequence_length, dtype=torch.bool).to(self.device)
        
        # Export
        output_path = self.checkpoint_dir / filename
        torch.onnx.export(
            self.model,
            (dummy_input, dummy_mask),
            output_path,
            input_names=["features", "padding_mask"],
            output_names=["logits"],
            dynamic_axes={
                "features": {0: "batch_size"},
                "padding_mask": {0: "batch_size"},
                "logits": {0: "batch_size"}
            },
            opset_version=14
        )
        
        print(f"Model exported to {output_path}")
