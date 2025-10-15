# web_app/app.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import torch
import cv2
import numpy as np
from PIL import Image
import io

from src.recognition.cnn_model import MathExpressionRecognizer
from src.preprocessing.image_utils import MathImagePreprocessor
from src.parsing.parser import MathExpressionParser
from src.grading.comparator import MathAnswerComparator

app = FastAPI(title="Math Grading System", version="1.0.0")

# Global variables for models
model = None
preprocessor = None
parser = None
comparator = None

@app.on_event("startup")
async def startup_event():
    """Load models and initialize components"""
    global model, preprocessor, parser, comparator
    
    # Load trained model
    model = MathExpressionRecognizer(vocab_size=512)
    model.load_state_dict(torch.load('models/checkpoints/best_model.pth', 
                                   map_location='cpu'))
    model.eval()
    
    # Initialize components
    preprocessor = MathImagePreprocessor()
    parser = MathExpressionParser()
    comparator = MathAnswerComparator()

@app.post("/predict")
async def predict_expression(file: UploadFile = File(...)):
    """Process uploaded image and return recognized expression"""
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Invalid file type")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image_array = np.array(image)
        
        # Preprocess
        processed_image = preprocessor.preprocess_image(image_array)
        
        # Convert to tensor
        image_tensor = torch.FloatTensor(processed_image).unsqueeze(0).unsqueeze(0)
        
        # Generate prediction
        with torch.no_grad():
            predictions = model(image_tensor)
        
        # Convert to tokens and then to expression
        tokens = predictions.argmax(dim=-1).squeeze().tolist()
        latex_expr = parser.tokens_to_latex(tokens)
        sympy_expr = parser.latex_to_sympy(latex_expr)
        
        return {
            "latex_expression": latex_expr,
            "sympy_expression": str(sympy_expr),
            "tokens": tokens
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/grade")
async def grade_expression(student_expression: str, correct_expression: str):
    """Grade student expression against correct answer"""
    
    try:
        # Parse both expressions
        student_expr = parser.latex_to_sympy(student_expression)
        correct_expr = parser.latex_to_sympy(correct_expression)
        
        # Compare and grade
        results = comparator.compare_expressions(student_expr, correct_expr)
        
        return results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the main web interface"""
    with open("web_app/templates/index.html", "r") as f:
        return HTMLResponse(f.read())

# Mount static files
app.mount("/static", StaticFiles(directory="web_app/static"), name="static")
