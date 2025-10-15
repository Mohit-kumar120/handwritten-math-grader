# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from web_app.app import app
import io
from PIL import Image

client = TestClient(app)

class TestAPI:
    def test_health_check(self):
        """Test API health endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
    
    def test_predict_endpoint(self):
        """Test image prediction endpoint"""
        # Create test image
        test_image = Image.new('RGB', (224, 224), color='white')
        img_bytes = io.BytesIO()
        test_image.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        # Send request
        response = client.post("/predict", 
                             files={"file": ("test.png", img_bytes, "image/png")})
        
        assert response.status_code == 200
        data = response.json()
        assert "latex_expression" in data
        assert "sympy_expression" in data
    
    def test_grade_endpoint(self):
        """Test grading endpoint"""
        test_data = {
            "student_expression": "x + 1",
            "correct_expression": "x + 1"
        }
        
        response = client.post("/grade", json=test_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["is_correct"] == True
        assert data["score"] == 1.0
