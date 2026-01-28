#!/usr/bin/env python3
"""
Quick retrain to fix model bias for exhibition
This will retrain the model with better balance to fix the THANK YOU bias
"""

import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import json
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

class SimpleDataset(Dataset):
    """Simple dataset for quick retraining"""
    def __init__(self, data, sequence_length=30):
        self.data = data
        self.sequence_length = sequence_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        features = np.array(sample['features']).reshape(-1, 218)  # Reshape to (seq_len, features)
        label = sample['label_id']
        
        # Pad or truncate to sequence_length
        if len(features) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(features), 218))
            features = np.vstack([features, padding])
            mask = np.concatenate([np.ones(len(sample['features'])//218), np.zeros(self.sequence_length - len(sample['features'])//218)])
        else:
            features = features[:self.sequence_length]
            mask = np.ones(self.sequence_length)
        
        return torch.FloatTensor(features), torch.LongTensor([label])[0], torch.BoolTensor(mask)

# Add backend to path
backend_path = os.path.join(os.path.dirname(__file__), 'backend')
sys.path.insert(0, backend_path)

from models.transformer_model import SignLanguageTransformer

def quick_retrain():
    """Quick retrain with class balancing to fix bias"""
    
    print("🚀 Starting quick retrain to fix model bias...")
    
    # Load data
    print("📊 Loading training data...")
    with open('data/processed/train.json', 'r') as f:
        train_data = json.load(f)
    
    with open('data/processed/val.json', 'r') as f:
        val_data = json.load(f)
    
    # Check class distribution
    class_counts = {}
    for sample in train_data:
        label = sample['label_id']
        class_counts[label] = class_counts.get(label, 0) + 1
    
    print("Class distribution:")
    for class_id, count in sorted(class_counts.items()):
        print(f"  Class {class_id}: {count} samples")
    
    # Compute class weights to fix bias
    labels = [sample['label_id'] for sample in train_data]
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    print("Computed class weights:")
    for i, weight in enumerate(class_weights):
        print(f"  Class {i}: {weight:.3f}")
    
    # Create datasets
    train_dataset = SimpleDataset(train_data, sequence_length=30)
    val_dataset = SimpleDataset(val_data, sequence_length=30)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Create model
    print("🧠 Creating model...")
    model = SignLanguageTransformer(
        input_dim=218,
        num_classes=5,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=120
    )
    
    # Load existing weights as starting point
    try:
        model.load_state_dict(torch.load('models/checkpoints/best_model.pth', map_location='cpu'))
        print("✅ Loaded existing model weights as starting point")
    except:
        print("⚠️  Starting with random weights")
    
    # Setup training with class weights
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Use weighted loss to fix bias
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Use lower learning rate for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    
    print(f"🎯 Training on {device}")
    print("🔧 Using weighted loss to fix class bias")
    
    # Quick training - just a few epochs to fix bias
    num_epochs = 10
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (features, labels, masks) in enumerate(train_loader):
            features = features.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(features, src_key_padding_mask=~masks)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        class_correct = [0] * 5
        class_total = [0] * 5
        
        with torch.no_grad():
            for features, labels, masks in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                masks = masks.to(device)
                
                outputs = model(features, src_key_padding_mask=~masks)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                # Per-class accuracy
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_total[label] += 1
                    if predicted[i] == label:
                        class_correct[label] += 1
        
        val_acc = 100. * val_correct / val_total
        
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss/len(val_loader):.4f}, Acc: {val_acc:.2f}%")
        
        # Per-class validation accuracy
        print("  Per-class Val Acc:")
        label_names = ['HELLO', 'LOVE', 'PLEASE', 'THANK YOU', 'YES']
        for i in range(5):
            if class_total[i] > 0:
                acc = 100. * class_correct[i] / class_total[i]
                print(f"    {label_names[i]}: {acc:.1f}% ({class_correct[i]}/{class_total[i]})")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'models/checkpoints/best_model.pth')
            print(f"  ✅ New best model saved! Val Acc: {val_acc:.2f}%")
    
    print(f"\n🎉 Quick retrain completed!")
    print(f"📈 Best validation accuracy: {best_val_acc:.2f}%")
    print("🔄 Model saved to models/checkpoints/best_model.pth")
    print("\n💡 Restart the backend server to use the updated model!")

if __name__ == "__main__":
    quick_retrain()