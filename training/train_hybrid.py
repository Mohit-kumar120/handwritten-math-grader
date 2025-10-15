# training/train_hybrid.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import wandb
from tqdm import tqdm

from models.cnn_transformer.model import MathExpressionRecognizer
from src.utils.dataset import MathExpressionDataset
from src.utils.metrics import calculate_metrics

class MathModelTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = MathExpressionRecognizer(
            vocab_size=config['model']['vocab_size']
        ).to(self.device)
        
        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss(ignore_index=config['model']['vocab_size'] - 1)
        self.optimizer = Adam(self.model.parameters(), 
                            lr=config['training']['learning_rate'])
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', patience=5)
        
        # Initialize wandb
        wandb.init(project="math-grading-system", config=config)
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch_idx, (images, sequences, lengths) in enumerate(pbar):
            images = images.to(self.device)
            sequences = sequences.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images, sequences[:, :-1])  # Teacher forcing
            
            # Calculate loss
            targets = sequences[:, 1:].contiguous().view(-1)
            outputs = outputs.contiguous().view(-1, outputs.size(-1))
            
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, sequences, lengths in val_loader:
                images = images.to(self.device)
                sequences = sequences.to(self.device)
                
                # Forward pass
                outputs = self.model(images, sequences[:, :-1])
                
                # Calculate loss
                targets = sequences[:, 1:].contiguous().view(-1)
                outputs_flat = outputs.contiguous().view(-1, outputs.size(-1))
                loss = self.criterion(outputs_flat, targets)
                
                total_loss += loss.item()
                
                # Store predictions for metrics
                predictions = outputs.argmax(dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(sequences[:, 1:].cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        metrics = calculate_metrics(all_predictions, all_targets)
        
        return avg_loss, metrics
    
    def train(self, train_loader, val_loader, epochs):
        """Complete training loop"""
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss, metrics = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Log to wandb
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                **metrics
            })
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Metrics: {metrics}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 
                          'models/checkpoints/best_model.pth')
                print("Saved best model!")

# Training script
if __name__ == "__main__":
    # Load configuration
    config = yaml.safe_load(open('config/config.yaml', 'r'))
    
    # Create datasets
    train_dataset = MathExpressionDataset('data/datasets/train', 'train')
    val_dataset = MathExpressionDataset('data/datasets/val', 'val')
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], 
                            shuffle=True, collate_fn=train_dataset.collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], 
                          shuffle=False, collate_fn=val_dataset.collate_fn)
    
    # Initialize trainer and train
    trainer = MathModelTrainer(config)
    trainer.train(train_loader, val_loader, config['training']['epochs'])
