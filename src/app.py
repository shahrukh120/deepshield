import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import os

# Import your model architecture
from model import DualStreamTransformer

# --- CONFIGURATION ---
# We use a relative path. Since we run this from 'src', we go up one level.
MODEL_PATH = "../models/deepfake_detector_v1.pth"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# --- 1. LOAD MODEL (Cached so it doesn't reload every time) ---
@st.cache_resource
def load_model():
    model = DualStreamTransformer()
    # Load weights
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    else:
        st.error(f"Model file not found at {MODEL_PATH}. Please check the path!")
        return None
    
    model.to(DEVICE)
    model.eval()
    return model

# --- 2. PREPROCESSING FUNCTION ---
def preprocess_for_model(image_file):
    """
    Convert uploaded Streamlit file (Bytes) -> PyTorch Tensors
    """
    # Convert string buffer to numpy array
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # Resize
    img = cv2.resize(img, (224, 224))
    
    # 1. RGB Stream
    rgb_img_vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # For display
    rgb_tensor = torch.from_numpy(rgb_img_vis).permute(2, 0, 1).float() / 255.0
    
    # 2. Frequency Stream
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_float = np.float32(gray) / 255.0
    dct = cv2.dct(img_float)
    dct_log = np.log(np.abs(dct) + 1e-5)
    
    # Normalize
    dct_norm = (dct_log - np.min(dct_log)) / (np.max(dct_log) - np.min(dct_log))
    dct_tensor = torch.from_numpy(dct_norm).unsqueeze(0).float()
    
    # Add Batch Dimension (1, C, H, W)
    return rgb_img_vis, dct_log, rgb_tensor.unsqueeze(0), dct_tensor.unsqueeze(0)

# --- 3. UI LAYOUT ---
st.set_page_config(page_title="Deepfake Shield", layout="wide")

st.title("🛡️ Deepfake Shield AI")
st.markdown("### Dual-Stream Transformer (Spatial + Frequency Analysis)")
st.write("Upload a face image to detect if it is Real or Generated.")

# Sidebar
st.sidebar.title("System Status")
model = load_model()
if model:
    st.sidebar.success("✅ Model Loaded Successfully")
    st.sidebar.info(f"Running on: {DEVICE}")

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Process
    rgb_vis, dct_vis, rgb_input, freq_input = preprocess_for_model(uploaded_file)
    
    # Show Images
    col1, col2 = st.columns(2)
    with col1:
        # FIXED: Changed 'use_container_width' to 'use_column_width'
        st.image(rgb_vis, caption="Uploaded Image", use_column_width=True)
    with col2:
        # Visualize DCT heatmap
        # FIXED: Changed 'use_container_width' to 'use_column_width'
        st.image(dct_vis, caption="Frequency Analysis (Hidden Artifacts)", clamp=True, use_column_width=True)

    # Run Inference
    if st.button("🔍 Analyze Image"):
        with st.spinner('Scanning for artifacts...'):
            rgb_input = rgb_input.to(DEVICE)
            freq_input = freq_input.to(DEVICE)
            
            with torch.no_grad():
                outputs = model(rgb_input, freq_input)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_class = torch.max(probs, 1)
            
            # Result
            is_fake = predicted_class.item() == 1
            score = confidence.item() * 100
            
            st.divider()
            if is_fake:
                st.error(f"🚨 DEEPFAKE DETECTED (Confidence: {score:.2f}%)")
                st.progress(int(score), text="Fake Probability")
            else:
                st.success(f"✅ REAL FACE VERIFIED (Confidence: {score:.2f}%)")
                st.progress(int(score), text="Real Probability")