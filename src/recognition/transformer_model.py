# src/recognition/transformer_model.py
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, dim_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, dim_model, 2).float() * 
                           -(math.log(10000.0) / dim_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MathTransformerDecoder(nn.Module):
    def __init__(self, vocab_size, dim_model=768, num_heads=8, num_layers=6):
        super().__init__()
        
        self.dim_model = dim_model
        self.vocab_size = vocab_size
        
        self.pos_encoding = PositionalEncoding(dim_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=num_heads,
            dim_feedforward=2048,
            dropout=0.1
        )
        
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )
        
        self.output_projection = nn.Linear(dim_model, vocab_size)
        
    def forward(self, memory, tgt, tgt_mask=None):
        # Add positional encoding
        tgt = self.pos_encoding(tgt)
        
        # Apply transformer decoder
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        
        # Project to vocabulary
        logits = self.output_projection(output)
        
        return logits
