# models/cnn_transformer/model.py
class MathExpressionRecognizer(nn.Module):
    def __init__(self, vocab_size, max_seq_len=256):
        super().__init__()
        
        self.cnn_encoder = MathCNNEncoder()
        self.transformer_decoder = MathTransformerDecoder(vocab_size)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        # Special tokens
        self.start_token = vocab_size - 3
        self.end_token = vocab_size - 2
        self.pad_token = vocab_size - 1
        
    def forward(self, images, target_sequences=None):
        # Encode images
        memory = self.cnn_encoder(images)  # (batch, seq_len, dim)
        
        if self.training and target_sequences is not None:
            # Teacher forcing during training
            return self.transformer_decoder(memory, target_sequences)
        else:
            # Autoregressive generation during inference
            return self.generate_sequence(memory)
    
    def generate_sequence(self, memory):
        batch_size = memory.size(0)
        device = memory.device
        
        # Start with start token
        generated = torch.full((batch_size, 1), self.start_token, 
                              dtype=torch.long, device=device)
        
        for _ in range(self.max_seq_len - 1):
            # Create target mask
            tgt_mask = self._generate_square_subsequent_mask(generated.size(1)).to(device)
            
            # Forward pass
            output = self.transformer_decoder(memory, generated, tgt_mask)
            
            # Get next token probabilities
            next_token_logits = output[:, -1, :]  # (batch_size, vocab_size)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append to sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check if all sequences have ended
            if (next_token == self.end_token).all():
                break
        
        return generated
