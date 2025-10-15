# src/preprocessing/image_utils.py
import cv2
import numpy as np
from typing import Tuple, List

class MathImagePreprocessor:
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Complete preprocessing pipeline"""
        # Noise reduction
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Convert to grayscale if needed
        if len(denoised.shape) == 3:
            gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        else:
            gray = denoised
        
        # Binarization using adaptive thresholding
        binary = cv2.adaptiveThreshold(gray, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)
        
        # Deskewing
        binary = self._deskew_image(binary)
        
        # Resize to target size
        resized = cv2.resize(binary, self.target_size)
        
        # Normalize pixel values
        normalized = resized.astype(np.float32) / 255.0
        
        return normalized
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Correct rotation and skewing"""
        coords = np.column_stack(np.where(image > 0))
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), 
                               flags=cv2.INTER_CUBIC, 
                               borderMode=cv2.BORDER_REPLICATE)
        return rotated
