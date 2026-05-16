"""
FRONTEND: STREAMLIT GUI
-----------------------
Streamlit web interface for anomaly detection.
"""

import streamlit as st
import requests
from PIL import Image
import io
import json
from pathlib import Path

# Page config
st.set_page_config(
    page_title="General Anomaly Detection",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("🔍 General Anomaly Detection")
st.markdown("Upload an image to detect anomalies using DINOv2-based discriminator")

# Sidebar
st.sidebar.header("Settings")
api_url = st.sidebar.text_input(
    "API URL",
    value="http://localhost:8000",
    help="URL of the FastAPI backend"
)
generate_heatmap = st.sidebar.checkbox("Generate Heatmap", value=True)

# Main content
uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png", "bmp"],
    help="Upload an image to analyze"
)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Predict button
    if st.button("🔍 Detect Anomalies", type="primary"):
        with st.spinner("Processing image..."):
            try:
                # Prepare file for upload
                file_bytes = uploaded_file.read()
                files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
                
                # Make API request
                response = requests.post(
                    f"{api_url}/predict",
                    files=files,
                    params={"generate_heatmap": generate_heatmap}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display results
                    st.success("✅ Analysis Complete!")
                    
                    # Results columns
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Prediction")
                        if result["is_anomaly"]:
                            st.error(f"🚨 **ANOMALY DETECTED**")
                        else:
                            st.success(f"✅ **NORMAL**")
                        
                        st.metric("Anomaly Score", f"{result['anomaly_score']:.4f}")
                        st.metric("Raw Score", f"{result['raw_score']:.4f}")
                    
                    with col2:
                        st.subheader("Top Anomalous Patches")
                        top_patches = result["top_anomalous_patches"]
                        for i, (idx, score) in enumerate(zip(
                            top_patches["indices"],
                            top_patches["scores"]
                        )):
                            st.text(f"Patch {idx}: {score:.4f}")
                    
                    # Display heatmap if available
                    if "heatmap_path" in result:
                        st.subheader("Anomaly Heatmap")
                        heatmap_url = f"{api_url}/heatmap/{Path(result['heatmap_path']).name}"
                        st.image(heatmap_url, caption="Anomaly Heatmap", use_container_width=True)
                    
                    # Show raw JSON
                    with st.expander("View Raw Response"):
                        st.json(result)
                
                else:
                    st.error(f"Error: {response.status_code} - {response.text}")
            
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Make sure the backend server is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("**General Anomaly Detection System** | Built with DINOv2 and PyTorch")

