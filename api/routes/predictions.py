"""
Prediction routes for emotion detection API
"""
from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from typing import List, Optional
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from core.utils import EmotionPredictor
from core.explainability import create_gradcam_visualization
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from configs.settings import get_model_config

router = APIRouter(prefix="/api/v1", tags=["predictions"])

# Global model cache
models_cache = {}

@router.post("/predict")
async def predict_emotion(
    file: UploadFile = File(...),
    model_name: str = "transfer_learning",
    include_gradcam: bool = False
):
    """
    Predict emotion from uploaded image
    
    - **file**: Image file (JPG, PNG, etc.)
    - **model_name**: Model to use for prediction
    - **include_gradcam**: Whether to generate Grad-CAM visualization
    """
    import time
    import io
    import base64
    from PIL import Image
    
    start_time = time.time()
    
    # Validate file
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Get model configuration
    config = get_model_config()
    
    # Check model availability
    model_path = _get_model_path(model_name)
    if not model_path:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Model '{model_name}' not found. Available models: {available_models}"
        )
    
    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Get or create predictor
        if model_name not in models_cache:
            predictor = EmotionPredictor(model_path, config.__dict__)
            models_cache[model_name] = predictor
        else:
            predictor = models_cache[model_name]
        
        # Make prediction
        result = predictor.predict_from_pil_image(image)
        
        processing_time = time.time() - start_time
        
        # Generate Grad-CAM if requested
        gradcam_base64 = None
        if include_gradcam:
            try:
                # Save image temporarily
                temp_path = f"temp_{int(time.time())}_{file.filename}"
                image.save(temp_path)
                
                # Generate Grad-CAM
                gradcam_path = os.path.join(
                    config.results_dir, 
                    f"gradcam_{int(time.time())}_{file.filename}"
                )
                create_gradcam_visualization(
                    model_path, temp_path, config.__dict__, gradcam_path
                )
                
                # Convert to base64
                if os.path.exists(gradcam_path):
                    with open(gradcam_path, "rb") as img_file:
                        gradcam_base64 = base64.b64encode(img_file.read()).decode()
                
                # Clean up
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    
            except Exception as e:
                print(f"Grad-CAM generation failed: {str(e)}")
        
        response = {
            "success": True,
            "emotion": result['predicted_emotion'],
            "confidence": result['confidence'],
            "all_emotions": result['all_emotions'],
            "model_type": result['model_type'],
            "processing_time": processing_time
        }
        
        if gradcam_base64:
            response['gradcam_base64'] = gradcam_base64
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@router.post("/predict-batch")
async def predict_emotion_batch(
    files: List[UploadFile] = File(...),
    model_name: str = "transfer_learning"
):
    """
    Predict emotions from multiple images
    
    - **files**: Multiple image files
    - **model_name**: Model to use for prediction
    """
    import time
    import io
    from PIL import Image
    
    start_time = time.time()
    
    # Get model configuration
    config = get_model_config()
    
    # Check model availability
    model_path = _get_model_path(model_name)
    if not model_path:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Model '{model_name}' not found. Available models: {available_models}"
        )
    
    try:
        # Get or create predictor
        if model_name not in models_cache:
            predictor = EmotionPredictor(model_path, config.__dict__)
            models_cache[model_name] = predictor
        else:
            predictor = models_cache[model_name]
        
        results = []
        
        for i, file in enumerate(files):
            if not file.content_type.startswith('image/'):
                continue
            
            try:
                # Read and process image
                contents = await file.read()
                image = Image.open(io.BytesIO(contents))
                
                # Make prediction
                result = predictor.predict_from_pil_image(image)
                result['filename'] = file.filename
                result['index'] = i
                results.append(result)
                
            except Exception as e:
                results.append({
                    'filename': file.filename,
                    'index': i,
                    'error': str(e),
                    'success': False
                })
        
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "results": results,
            "total_files": len(files),
            "processed_files": len(results),
            "model_name": model_name,
            "processing_time": processing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@router.post("/predict-base64")
async def predict_emotion_base64(
    image_data: str,
    model_name: str = "transfer_learning"
):
    """
    Predict emotion from base64 encoded image
    
    - **image_data**: Base64 encoded image string
    - **model_name**: Model to use for prediction
    """
    import time
    import io
    import base64
    from PIL import Image
    
    start_time = time.time()
    
    # Get model configuration
    config = get_model_config()
    
    # Check model availability
    model_path = _get_model_path(model_name)
    if not model_path:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Model '{model_name}' not found. Available models: {available_models}"
        )
    
    try:
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Get or create predictor
        if model_name not in models_cache:
            predictor = EmotionPredictor(model_path, config.__dict__)
            models_cache[model_name] = predictor
        else:
            predictor = models_cache[model_name]
        
        # Make prediction
        result = predictor.predict_from_pil_image(image)
        
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "emotion": result['predicted_emotion'],
            "confidence": result['confidence'],
            "all_emotions": result['all_emotions'],
            "model_type": result['model_type'],
            "processing_time": processing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Base64 prediction failed: {str(e)}")

def _get_model_path(model_name: str) -> Optional[str]:
    """Get model path by name"""
    config = get_model_config()
    
    model_mappings = {
        "cnn": os.path.join(config.model_dir, "cnn_final.h5"),
        "cnn_custom": os.path.join(config.model_dir, "model.h5"),
        "transfer": os.path.join(config.model_dir, "transfer_final.h5"),
        "transfer_learning": os.path.join(config.model_dir, "transfer_final.h5"),
        "transfer_best": os.path.join(config.model_dir, "best_model_transfer.h5"),
        "transfer_alt": os.path.join(config.model_dir, "model_transfer.h5")
    }
    
    model_path = model_mappings.get(model_name.lower())
    
    if model_path and os.path.exists(model_path):
        return model_path
    
    return None
