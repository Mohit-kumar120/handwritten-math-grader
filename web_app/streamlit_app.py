# web_app/streamlit_app.py
import streamlit as st
import requests
import json
from PIL import Image
import io

st.set_page_config(
    page_title="Math Grading System",
    page_icon="🧮",
    layout="wide"
)

st.title("🧮 Instant Grading for Handwritten Math")
st.markdown("Upload handwritten math solutions for automatic grading")

# Sidebar for configuration
st.sidebar.header("Configuration")
api_url = st.sidebar.text_input("API URL", "http://localhost:8000")

# Main interface
col1, col2 = st.columns([1, 1])

with col1:
    st.header("Upload Student Work")
    uploaded_file = st.file_uploader("Choose an image...", 
                                   type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        # Process image
        if st.button("Recognize Expression"):
            with st.spinner("Processing..."):
                try:
                    # Send to API
                    files = {"file": uploaded_file.getvalue()}
                    response = requests.post(f"{api_url}/predict", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.session_state.recognized_expr = result
                    else:
                        st.error("Failed to process image")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

with col2:
    st.header("Grading")
    
    if 'recognized_expr' in st.session_state:
        result = st.session_state.recognized_expr
        
        st.subheader("Recognized Expression:")
        st.latex(result.get('latex_expression', ''))
        st.write(f"SymPy: {result.get('sympy_expression', '')}")
        
        # Input correct answer
        correct_answer = st.text_input("Enter correct answer (LaTeX format):")
        
        if st.button("Grade Answer") and correct_answer:
            try:
                grade_data = {
                    "student_expression": result['latex_expression'],
                    "correct_expression": correct_answer
                }
                
                grade_response = requests.post(f"{api_url}/grade", 
                                             json=grade_data)
                
                if grade_response.status_code == 200:
                    grade_result = grade_response.json()
                    
                    # Display results
                    if grade_result['is_correct']:
                        st.success("✅ Correct Answer!")
                        st.balloons()
                    else:
                        st.warning("❌ Incorrect Answer")
                    
                    st.write(f"**Score:** {grade_result['score']:.1%}")
                    st.write(f"**Feedback:** {grade_result['feedback']}")
                    
                    if grade_result.get('partial_credit', 0) > 0:
                        st.info(f"Partial Credit: {grade_result['partial_credit']:.1%}")
                
            except Exception as e:
                st.error(f"Grading error: {str(e)}")
