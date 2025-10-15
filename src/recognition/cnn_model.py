# src/recognition/cnn_model.py
import torch
import torch.nn as nn

class MathCNNEncoder(nn.Module):
    def __init__(self, input_channels=1, feature_dim=768):
        super().__init__()
        
        self.feature_extractor = nn.Sequential(
            # First block
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Second block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Third block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Fourth block
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Project to transformer dimensions
        self.projection = nn.Linear(512, feature_dim)
        
    def forward(self, x):
        # Extract features: (batch, 1, 224, 224) -> (batch, 512, 14, 14)
        features = self.feature_extractor(x)
        
        # Flatten spatial dimensions: (batch, 512, 14, 14) -> (batch, 196, 512)
        batch_size, channels, height, width = features.shape
        features = features.permute(0, 2, 3, 1).contiguous()
        features = features.view(batch_size, height * width, channels)
        
        # Project to transformer dimension
        projected = self.projection(features)  # (batch, 196, 768)
        
        return projected
