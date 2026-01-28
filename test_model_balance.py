#!/usr/bin/env python3
"""
Quick test to check model balance across all 5 classes
"""

import sys
import os

# Add backend to path
backend_path = os.path.join(os.path.dirname(__file__), 'backend')
sys.path.insert(0, backend_path)

import torch
import json
import numpy as np
from models.transformer_model import SignLanguageTransformer

def test_model_balance():
    try:
        # Load label mapping
        with open('models/checkpoints/label_mapping.json', 'r') as f:
            label_mapping = json.load(f)
        
        print("Label mapping:", label_mapping['id_to_label'])
        
        # Create model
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
        
        # Load weights
        model.load_state_dict(torch.load('models/checkpoints/best_model.pth', map_location='cpu'))
        model.eval()
        
        print("✅ Model loaded successfully!")
        
        # Test with multiple random inputs to see class distribution
        class_predictions = {i: 0 for i in range(5)}
        num_tests = 100
        
        print(f"\nTesting with {num_tests} random inputs...")
        
        with torch.no_grad():
            for _ in range(num_tests):
                # Random input
                test_input = torch.randn(1, 30, 218)
                output = model(test_input)
                predicted_class = torch.argmax(output, dim=1).item()
                class_predictions[predicted_class] += 1
        
        print("\nRandom input predictions distribution:")
        for class_id, count in class_predictions.items():
            class_name = label_mapping['id_to_label'][str(class_id)]
            percentage = (count / num_tests) * 100
            print(f"  {class_name}: {count}/{num_tests} ({percentage:.1f}%)")
        
        # Test with actual training data sample
        print("\nTesting with actual training data...")
        
        with open('data/processed/train.json', 'r') as f:
            train_data = json.load(f)
        
        # Test a few samples from each class
        class_correct = {i: 0 for i in range(5)}
        class_total = {i: 0 for i in range(5)}
        
        # Take 10 samples from each class
        samples_per_class = {}
        for sample in train_data:
            label_id = sample['label_id']
            if label_id not in samples_per_class:
                samples_per_class[label_id] = []
            if len(samples_per_class[label_id]) < 10:
                samples_per_class[label_id].append(sample)
        
        with torch.no_grad():
            for class_id, samples in samples_per_class.items():
                for sample in samples:
                    # Convert features to tensor
                    features = torch.tensor(sample['features']).unsqueeze(0).unsqueeze(0)  # Add batch and seq dims
                    
                    # Pad or truncate to sequence length 30
                    if features.shape[1] < 30:
                        padding = torch.zeros(1, 30 - features.shape[1], 218)
                        features = torch.cat([features, padding], dim=1)
                    else:
                        features = features[:, :30, :]
                    
                    output = model(features)
                    predicted_class = torch.argmax(output, dim=1).item()
                    
                    class_total[class_id] += 1
                    if predicted_class == class_id:
                        class_correct[class_id] += 1
        
        print("\nPer-class accuracy on training samples:")
        for class_id in range(5):
            class_name = label_mapping['id_to_label'][str(class_id)]
            if class_total[class_id] > 0:
                accuracy = (class_correct[class_id] / class_total[class_id]) * 100
                print(f"  {class_name}: {class_correct[class_id]}/{class_total[class_id]} ({accuracy:.1f}%)")
            else:
                print(f"  {class_name}: No samples tested")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_balance()