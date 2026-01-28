"""
Model Training Script

Trains the Transformer model on collected sign language data.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from training import SignLanguageDataset, SignLanguageTrainer
from models import SignLanguageTransformer


def load_config():
    """Load or create training configuration"""
    config = {
        # Model parameters
        'feature_dim': 218,
        'num_classes': None,  # Will be set from data
        'd_model': 256,
        'nhead': 8,
        'num_layers': 6,
        'dim_feedforward': 1024,
        'dropout': 0.1,
        'max_seq_length': 120,
        
        # Training parameters
        'batch_size': 16,
        'num_epochs': 50,
        'learning_rate': 0.0001,
        'weight_decay': 0.0001,
        
        # Paths
        'data_dir': 'data/processed',
        'output_dir': 'models/checkpoints',
        'log_dir': 'logs'
    }
    return config


def main():
    print("\n" + "="*60)
    print("SIGN LANGUAGE MODEL TRAINING")
    print("="*60)
    
    # Load configuration
    config = load_config()
    
    # Check if processed data exists
    data_dir = Path(config['data_dir'])
    if not data_dir.exists():
        print(f"\n❌ Data directory not found: {data_dir}")
        print("   Run prepare_dataset.py first!")
        return
    
    # Load label mapping
    label_map_path = data_dir / 'label_mapping.json'
    if not label_map_path.exists():
        print(f"\n❌ Label mapping not found: {label_map_path}")
        print("   Run prepare_dataset.py first!")
        return
    
    with open(label_map_path, 'r') as f:
        label_mapping = json.load(f)
    
    config['num_classes'] = label_mapping['num_classes']
    
    print(f"\n📊 Training Configuration:")
    print(f"   Number of classes: {config['num_classes']}")
    print(f"   Feature dimension: {config['feature_dim']}")
    print(f"   Model dimension: {config['d_model']}")
    print(f"   Attention heads: {config['nhead']}")
    print(f"   Transformer layers: {config['num_layers']}")
    print(f"   Batch size: {config['batch_size']}")
    print(f"   Learning rate: {config['learning_rate']}")
    print(f"   Epochs: {config['num_epochs']}")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    if device.type == 'cpu':
        print("   ⚠️  Training on CPU will be slow. Consider using GPU if available.")
    
    # Create datasets
    print(f"\n📦 Loading datasets...")
    train_dataset = SignLanguageDataset(
        data_path=str(data_dir / 'train.json'),
        sequence_length=60,
        augment=True
    )
    
    val_dataset = SignLanguageDataset(
        data_path=str(data_dir / 'val.json'),
        sequence_length=60,
        augment=False
    )
    
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    print(f"\n🏗️  Building model...")
    model = SignLanguageTransformer(
        feature_dim=config['feature_dim'],
        num_classes=config['num_classes'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout'],
        max_seq_length=config['max_seq_length']
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Model parameters: {num_params:,}")
    
    # Create trainer
    trainer = SignLanguageTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        device=device,
        checkpoint_dir=config['output_dir'],
        log_dir=config['log_dir']
    )
    
    # Train model
    print(f"\n🚀 Starting training...")
    print("="*60)
    
    try:
        trainer.train(num_epochs=config['num_epochs'])
        
        print("\n" + "="*60)
        print("✅ Training completed!")
        print(f"   Best model saved to: {config['output_dir']}/best_model.pth")
        print(f"   Training logs saved to: {config['log_dir']}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print(f"   Latest checkpoint saved to: {config['output_dir']}/latest_model.pth")
    
    # Save label mapping with model
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'label_mapping.json', 'w') as f:
        json.dump(label_mapping, f, indent=2)
    
    print(f"\n📝 Next steps:")
    print(f"   1. Check training logs in: {config['log_dir']}")
    print(f"   2. Test model with: python tools/test_model.py")
    print(f"   3. Deploy model by updating api/inference.py")


if __name__ == "__main__":
    main()
