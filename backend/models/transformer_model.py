"""
Sign Language Transformer Model - Phase 4

Transformer encoder for temporal modeling of sign language sequences.
"""

import torch
import torch.nn as nn
from .positional_encoding import PositionalEncoding


class SignLanguageTransformer(nn.Module):
    """
    Transformer-based model for sign language recognition.
    
    Architecture:
    - Input projection layer
    - Positional encoding
    - Transformer encoder layers
    - Classification head
    """
    
    def __init__(
        self,
        input_dim: int = 218,  # Feature dimension (hands + pose)
        d_model: int = 256,  # Model dimension
        nhead: int = 8,  # Number of attention heads
        num_encoder_layers: int = 6,  # Number of transformer layers
        dim_feedforward: int = 1024,  # FFN dimension
        dropout: float = 0.1,
        num_classes: int = 100,  # Number of sign classes
        max_seq_len: int = 120,
        activation: str = "relu"
    ):
        """
        Initialize transformer model.
        
        Args:
            input_dim: Input feature dimension per frame
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of transformer encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            num_classes: Number of output sign classes
            max_seq_len: Maximum sequence length
            activation: Activation function ('relu' or 'gelu')
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        
        # Input projection: map features to model dimension
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            d_model=d_model,
            max_len=max_seq_len,
            dropout=dropout
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=False  # (seq_len, batch, features)
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            src_key_padding_mask: Mask for padded positions (batch_size, seq_len)
                                  True for positions to mask
            
        Returns:
            Class logits (batch_size, num_classes)
        """
        # Project input to model dimension
        # (batch, seq_len, input_dim) -> (batch, seq_len, d_model)
        x = self.input_projection(x)
        
        # Transpose for transformer: (seq_len, batch, d_model)
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        # src_key_padding_mask: (batch, seq_len)
        encoded = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask
        )
        
        # Global average pooling over sequence
        # (seq_len, batch, d_model) -> (batch, d_model)
        if src_key_padding_mask is not None:
            # Mask out padded positions before pooling
            mask = ~src_key_padding_mask  # Invert: True for valid positions
            mask = mask.transpose(0, 1).unsqueeze(-1)  # (seq_len, batch, 1)
            encoded = encoded * mask
            pooled = encoded.sum(dim=0) / mask.sum(dim=0).clamp(min=1)
        else:
            pooled = encoded.mean(dim=0)
            
        # Classification
        logits = self.classifier(pooled)
        
        return logits
        
    def extract_features(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Extract encoded features without classification.
        Useful for feature visualization or transfer learning.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            src_key_padding_mask: Mask for padded positions
            
        Returns:
            Encoded features (batch_size, d_model)
        """
        x = self.input_projection(x)
        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        encoded = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        if src_key_padding_mask is not None:
            mask = ~src_key_padding_mask
            mask = mask.transpose(0, 1).unsqueeze(-1)
            encoded = encoded * mask
            pooled = encoded.sum(dim=0) / mask.sum(dim=0).clamp(min=1)
        else:
            pooled = encoded.mean(dim=0)
            
        return pooled
        
    def get_attention_weights(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor = None,
        layer_idx: int = -1
    ) -> torch.Tensor:
        """
        Extract attention weights from a specific layer.
        Useful for visualization and interpretation.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            src_key_padding_mask: Mask for padded positions
            layer_idx: Which encoder layer to extract from (-1 for last)
            
        Returns:
            Attention weights (batch_size, nhead, seq_len, seq_len)
        """
        # This requires modifying the forward pass to return attention
        # For now, return None (implement if needed for visualization)
        return None
        
    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
        
    def get_config(self) -> dict:
        """Get model configuration"""
        return {
            "input_dim": self.input_dim,
            "d_model": self.d_model,
            "num_classes": self.num_classes,
            "num_parameters": self.count_parameters()
        }
