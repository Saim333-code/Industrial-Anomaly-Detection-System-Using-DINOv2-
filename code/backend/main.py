"""
BACKEND: FASTAPI SERVER
-----------------------
FastAPI backend for anomaly detection API.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import json
from pathlib import Path
import numpy as np
import sys

sys.path.append(str(Path(__file__).parent.parent))

from backend.model_loader import ModelLoader
from backend.utils.preprocessing import preprocess_image, is_valid_image
from backend.utils.postprocess import format_prediction
from backend.utils.heatmap import patch_scores_to_heatmap, normalize_heatmap
from phase5.heatmap_utils import overlay_heatmap, save_heatmap

# Initialize FastAPI app
app = FastAPI(title="General Anomaly Detection API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model loader (initialized on startup)
model_loader = None

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global model_loader
    
    checkpoint_path = Path("checkpoints/best_model.pth")
    model_config_path = Path("configs/model_config.json")
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not model_config_path.exists():
        raise FileNotFoundError(f"Model config not found: {model_config_path}")
    
    print("Loading models...")
    model_loader = ModelLoader(
        checkpoint_path=str(checkpoint_path),
        model_config_path=str(model_config_path)
    )
    print("✓ Models loaded successfully")

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "General Anomaly Detection API",
        "status": "running",
        "endpoints": {
            "/predict": "POST - Upload image for anomaly detection",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model_loader is not None
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), generate_heatmap: bool = False):
    """
    Predict anomaly in uploaded image.
    
    Args:
        file: Uploaded image file
        generate_heatmap: Whether to generate and save heatmap
    
    Returns:
        JSON response with prediction results
    """
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Validate image
        if not is_valid_image(image):
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Preprocess
        processed_image = preprocess_image(image)
        
        # Extract features
        features = model_loader.extract_features(processed_image)
        
        # Predict
        image_score, patch_scores = model_loader.predict(features)
        
        # Format results
        result = format_prediction(image_score, patch_scores)
        
        # Generate heatmap if requested
        if generate_heatmap:
            image_size = model_loader.model_config["dinov2"]["image_size"]
            patch_size = model_loader.model_config["dinov2"]["patch_size"]
            
            heatmap = patch_scores_to_heatmap(
                patch_scores,
                image_size=image_size,
                patch_size=patch_size
            )
            
            # Save heatmap
            static_dir = Path("code/backend/static")
            static_dir.mkdir(parents=True, exist_ok=True)
            heatmap_path = static_dir / f"{file.filename}_heatmap.png"
            save_heatmap(heatmap, heatmap_path, colormap="jet")
            
            result["heatmap_path"] = str(heatmap_path)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/heatmap/{filename}")
async def get_heatmap(filename: str):
    """Get saved heatmap image."""
    heatmap_path = Path("code/backend/static") / filename
    if heatmap_path.exists():
        return FileResponse(heatmap_path)
    else:
        raise HTTPException(status_code=404, detail="Heatmap not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

