"""
Simple Model Training Script

Trains the Transformer model on collected sign language data.
Works with the simple image collector format.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import time

# Import our modules
from models import SignLanguageTransformer


class SimpleSignDataset(Dataset):
    """Simple dataset for our collected sign data"""
    
    def __init__(self, data_path, sequence_length=60):
        self.sequence_length = sequence_length
        
        # Load data
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded {len(self.data)} samples from {data_path}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        # Get features (single frame for image data)
        features = np.array(sample['features'], dtype=np.float32)
        
        # Create sequence by repeating the frame (simple approach)
        # In practice, you'd want temporal sequences
        sequence = np.tile(features, (self.sequence_length, 1))
        
        # Add some noise to make it more realistic
        noise = np.random.normal(0, 0.01, sequence.shape).astype(np.float32)
        sequence = sequence + noise
        
        label = sample['label_id']
        
        # Create mask (all valid for now)
        mask = np.ones(self.sequence_length, dtype=bool)
        
        return (
            torch.from_numpy(sequence),
            torch.tensor(label, dtype=torch.long),
            torch.from_numpy(mask)
        )


class SimpleTrainer:
    """Simple trainer for sign language model"""
    
    def __init__(self, model, train_loader, val_loader, device='cpu'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Optimizer and loss
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        self.criterion = nn.CrossEntropyLoss()
        
        # Tracking
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_accuracies = []
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        
        for features, labels, masks in pbar:
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(features, src_key_padding_mask=~masks)  # Invert mask
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for features, labels, masks in self.val_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(features, src_key_padding_mask=~masks)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def train(self, num_epochs=50):
        """Train the model"""
        print(f"\n🚀 Starting training for {num_epochs} epochs...")
        print("="*60)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_acc = self.validate()
            
            # Track metrics
            self.train_losses.append(train_loss)
            self.val_accuracies.append(val_acc)
            
            # Print results
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model('models/checkpoints/best_model.pth')
                print(f"✅ New best model saved! Val Acc: {val_acc:.2f}%")
            
            # Save latest model
            self.save_model('models/checkpoints/latest_model.pth')
        
        print(f"\n✅ Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
    
    def save_model(self, path):
        """Save model checkpoint"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)


def main():
    print("\n" + "="*60)
    print("SIMPLE SIGN LANGUAGE MODEL TRAINING")
    print("="*60)
    
    # Check if processed data exists
    data_dir = Path('data/processed')
    if not data_dir.exists():
        print(f"\n❌ Data directory not found: {data_dir}")
        print("   Run images_to_dataset.py first!")
        return
    
    # Load label mapping
    label_map_path = data_dir / 'label_mapping.json'
    if not label_map_path.exists():
        print(f"\n❌ Label mapping not found: {label_map_path}")
        print("   Run images_to_dataset.py first!")
        return
    
    with open(label_map_path, 'r') as f:
        label_mapping = json.load(f)
    
    num_classes = label_mapping['num_classes']
    
    print(f"\n📊 Training Configuration:")
    print(f"   Number of classes: {num_classes}")
    print(f"   Classes: {list(label_mapping['label_to_id'].keys())}")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")
    
    # Create datasets
    print(f"\n📦 Loading datasets...")
    train_dataset = SimpleSignDataset(
        data_path=str(data_dir / 'train.json'),
        sequence_length=60
    )
    
    val_dataset = SimpleSignDataset(
        data_path=str(data_dir / 'val.json'),
        sequence_length=60
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    print(f"\n🏗️  Building model...")
    model = SignLanguageTransformer(
        input_dim=218,
        num_classes=num_classes,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=120
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Model parameters: {num_params:,}")
    
    # Create trainer
    trainer = SimpleTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )
    
    # Train model
    try:
        trainer.train(num_epochs=30)  # Reduced epochs for faster training
        
        # Save label mapping with model
        output_dir = Path('models/checkpoints')
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'label_mapping.json', 'w') as f:
            json.dump(label_mapping, f, indent=2)
        
        print(f"\n📝 Training completed!")
        print(f"   Best model: models/checkpoints/best_model.pth")
        print(f"   Label mapping: models/checkpoints/label_mapping.json")
        print(f"   Best accuracy: {trainer.best_val_acc:.2f}%")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        trainer.save_model('models/checkpoints/interrupted_model.pth')


if __name__ == "__main__":
    main()