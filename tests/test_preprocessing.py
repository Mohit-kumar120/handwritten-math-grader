# tests/test_preprocessing.py
import pytest
import numpy as np
import cv2
from src.preprocessing.image_utils import MathImagePreprocessor

class TestMathImagePreprocessor:
    def setup_method(self):
        self.preprocessor = MathImagePreprocessor()
    
    def test_preprocess_image(self):
        """Test basic preprocessing functionality"""
        # Create test image
        test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # Process image
        result = self.preprocessor.preprocess_image(test_image)
        
        # Assertions
        assert result.shape == (224, 224)
        assert result.dtype == np.float32
        assert 0 <= result.min() <= result.max() <= 1
    
    def test_deskew_image(self):
        """Test image deskewing"""
        # Create a skewed test image
        test_image = np.zeros((100, 100), dtype=np.uint8)
        cv2.line(test_image, (10, 10), (90, 30), 255, 2)
        
        deskewed = self.preprocessor._deskew_image(test_image)
        
        assert deskewed.shape == test_image.shape
        assert deskewed.dtype == test_image.dtype

# tests/test_model.py
import pytest
import torch
from models.cnn_transformer.model import MathExpressionRecognizer

class TestMathExpressionRecognizer:
    def setup_method(self):
        self.model = MathExpressionRecognizer(vocab_size=512)
        self.model.eval()
    
    def test_forward_pass(self):
        """Test model forward pass"""
        batch_size = 2
        test_input = torch.randn(batch_size, 1, 224, 224)
        
        with torch.no_grad():
            output = self.model(test_input)
        
        assert output is not None
        assert len(output.shape) == 2  # (batch_size, sequence_length)
    
    def test_generation(self):
        """Test sequence generation"""
        test_input = torch.randn(1, 1, 224, 224)
        
        with torch.no_grad():
            generated = self.model(test_input)
        
        assert generated.shape[0] == 1
        assert generated.shape[1] <= self.model.max_seq_len
