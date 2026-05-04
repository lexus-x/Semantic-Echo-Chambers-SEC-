"""Training script for Semantic Echo Chamber model"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.sec_model import SemanticEchoChamber
from data.mock_data import create_mock_dataloader
import os
import json
from datetime import datetime
import argparse


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train model for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        target_context = batch['target_context'].to(device)
        
        # Shift input for next-token prediction
        input_seq = input_ids[:, :-1]
        target_seq = input_ids[:, 1:]
        
        # Forward pass
        outputs = model(input_seq, target_context)
        logits = outputs['logits']
        
        # Calculate loss
        loss = criterion(logits.reshape(-1, logits.size(-1)), target_seq.reshape(-1))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device):
    """Evaluate model performance"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            target_context = batch['target_context'].to(device)
            
            # Shift input for next-token prediction
            input_seq = input_ids[:, :-1]
            target_seq = input_ids[:, 1:]
            
            # Forward pass
            outputs = model(input_seq, target_context)
            logits = outputs['logits']
            
            # Calculate loss
            loss = criterion(logits.reshape(-1, logits.size(-1)), target_seq.reshape(-1))
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description='Train Semantic Echo Chamber')
    parser.add_argument('--vocab_size', type=int, default=10000, help='Vocabulary size')
    parser.add_argument('--embedding_dim', type=int, default=512, help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of resonance layers')
    parser.add_argument('--max_memories', type=int, default=1000, help='Maximum memories in echo bank')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = SemanticEchoChamber(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        max_memories=args.max_memories
    ).to(device)
    
    # Create optimizer and loss function
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding tokens
    
    # Create data loaders
    train_loader = create_mock_dataloader(args.batch_size, dataset_size=50)
    val_loader = create_mock_dataloader(args.batch_size, dataset_size=20)
    
    # Training loop
    best_val_loss = float('inf')
    training_history = []
    
    print("Starting training...")
    for epoch in range(args.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss = evaluate(model, val_loader, criterion, device)
        
        # Print progress
        print(f"Epoch {epoch+1}/{args.epochs}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(args.save_dir, f'sec_best_model.pt')
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss
            }, checkpoint_path)
            print(f"  Saved best model to {checkpoint_path}")
        
        # Record history
        training_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss
        })
    
    # Save training history
    history_path = os.path.join(args.save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print(f"Training completed! Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
