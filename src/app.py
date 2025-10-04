import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import numpy as np
from PIL import Image
import json
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Pneumonia Detection System - PyTorch",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #333;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .normal-prediction {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .pneumonia-prediction {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .sidebar-info {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class PneumoniaClassifier(nn.Module):
    def __init__(self, num_classes=1):
        super(PneumoniaClassifier, self).__init__()
        
        # Load pre-trained EfficientNet-B0
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Replace classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.backbone(x)

@st.cache_resource
def load_model():
    """Load the trained PyTorch model"""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = PneumoniaClassifier()
        
        # Try to load the complete model first
        if os.path.exists('Models/pneumonia_model_complete.pth'):
            checkpoint = torch.load('pneumonia_model_complete.pth', map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        elif os.path.exists('best_pneumonia_model.pth'):
            model.load_state_dict(torch.load('best_pneumonia_model.pth', map_location=device))
        else:
            st.error("No trained model found. Please run the training notebook first.")
            return None, None
        
        model.to(device)
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def preprocess_image(image):
    """Preprocess the uploaded image for PyTorch model"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms and add batch dimension
    img_tensor = transform(image).unsqueeze(0)
    
    return img_tensor

def predict_pneumonia(model, image_tensor, device):
    """Make prediction on the preprocessed image"""
    try:
        image_tensor = image_tensor.to(device)
        
        with torch.no_grad():
            prediction = model(image_tensor)
            confidence = float(prediction.squeeze().cpu().numpy())
        
        if confidence > 0.5:
            result = "PNEUMONIA"
            probability = confidence
        else:
            result = "NORMAL"
            probability = 1 - confidence
            
        return result, probability, confidence
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">🫁 Pneumonia Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">PyTorch-powered chest X-ray analysis with CUDA acceleration</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📋 About This System")
        st.markdown("""
        <div class="sidebar-info" style="color:black">
        This system uses PyTorch with EfficientNet-B0 for pneumonia detection from chest X-ray images.
        
        <strong>Key Features:</strong>
        • PyTorch with CUDA support
        • EfficientNet-B0 transfer learning
        • Real-time GPU acceleration
        • High accuracy classification
        </div>
        """, unsafe_allow_html=True)
        
        
        st.markdown("## ⚠️ Medical Disclaimer")
        st.warning("""
        This tool is for educational and research purposes only. 
        It should NOT be used as a substitute for professional medical diagnosis. 
        Always consult with qualified healthcare professionals.
        """)
        
        # Model performance metrics
        if os.path.exists('model_performance.json'):
            with open('model_performance.json', 'r') as f:
                metrics = json.load(f)
            
            st.markdown("## 📊 Model Performance")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", f"{metrics.get('test_accuracy', 0):.3f}")
                st.metric("Precision", f"{metrics.get('precision', 0):.3f}")
            with col2:
                st.metric("Recall", f"{metrics.get('recall', 0):.3f}")
                st.metric("F1-Score", f"{metrics.get('f1_score', 0):.3f}")
            
            st.metric("AUC Score", f"{metrics.get('auc_score', 0):.3f}")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📤 Upload Chest X-Ray Image</h2>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image...",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear chest X-ray image in PNG, JPG, or JPEG format"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-Ray Image", use_column_width=True)
            
            # Image info
            st.markdown("**Image Information:**")
            st.write(f"• Filename: {uploaded_file.name}")
            st.write(f"• Size: {image.size}")
            st.write(f"• Mode: {image.mode}")
    
    with col2:
        st.markdown('<h2 class="sub-header">🔍 Analysis Results</h2>', unsafe_allow_html=True)
        
        if uploaded_file is not None:
            # Load model
            model, device = load_model()
            
            if model is not None:
                with st.spinner("Analyzing image with PyTorch..."):
                    # Preprocess and predict
                    processed_image = preprocess_image(image)
                    result, probability, raw_confidence = predict_pneumonia(model, processed_image, device)
                    
                    if result is not None:
                        # Display prediction
                        if result == "PNEUMONIA":
                            st.markdown(f"""
                            <div class="prediction-box pneumonia-prediction" style="color:black">
                                <h3>🚨 PNEUMONIA DETECTED</h3>
                                <p><strong>Confidence: {probability:.1%}</strong></p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="prediction-box normal-prediction" style="color:black">
                                <h3>✅ NORMAL</h3>
                                <p><strong>Confidence: {probability:.1%}</strong></p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Confidence visualization
                        st.markdown("**Confidence Breakdown:**")
                        
                        # Normal confidence
                        normal_conf = 1 - raw_confidence
                        st.write(f"Normal: {normal_conf:.1%}")
                        st.progress(float(normal_conf))
                        
                        # Pneumonia confidence
                        st.write(f"Pneumonia: {raw_confidence:.1%}")
                        st.progress(float(raw_confidence))
                        
                        # Additional information
                        st.markdown("---")
                        st.markdown("**Interpretation Guidelines:**")
                        if probability > 0.9:
                            st.success("🟢 High confidence prediction")
                        elif probability > 0.7:
                            st.warning("🟡 Moderate confidence prediction")
                        else:
                            st.info("🔵 Low confidence prediction - consider additional analysis")
                        
                        # Technical info
                        st.markdown("**Technical Details:**")
                        st.write(f"• Framework: PyTorch")
                        st.write(f"• Model: EfficientNet-B0")
                        st.write(f"• Device: {device}")
                        
                        # Timestamp
                        st.markdown(f"*Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
            else:
                st.error("Model could not be loaded. Please ensure the trained model exists.")
        else:
            st.info("👆 Please upload a chest X-ray image to begin analysis")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        <p>Developed using PyTorch, EfficientNet-B0, and Streamlit</p>
        <p>Optimized for CUDA GPU acceleration</p>
        <p>For educational and research purposes only</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()