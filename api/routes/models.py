"""
Model management routes for emotion detection API
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from typing import List, Dict, Any
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from core.utils import ModelUtils
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from configs.settings import get_model_config

router = APIRouter(prefix="/api/v1", tags=["models"])

@router.get("/models")
async def get_available_models():
    """
    Get list of available models with their information
    """
    try:
        config = get_model_config()
        model_files = []
        
        # Find all .h5 files in models directory
        if os.path.exists(config.model_dir):
            for file in os.listdir(config.model_dir):
                if file.endswith('.h5'):
                    model_path = os.path.join(config.model_dir, file)
                    model_info = ModelUtils.get_model_info(model_path)
                    
                    if 'error' not in model_info:
                        model_files.append({
                            'name': file.replace('.h5', ''),
                            'type': model_info['model_type'],
                            'path': model_path,
                            'input_shape': f"{model_info['input_shape'][0]}x{model_info['input_shape'][1]}x{model_info['input_shape'][2]}",
                            'num_classes': 7,  # FER2013 has 7 classes
                            'file_size': f"{model_info['file_size_mb']} MB",
                            'parameters': model_info['total_parameters'],
                            'layers': model_info['num_layers']
                        })
                    else:
                        model_files.append({
                            'name': file.replace('.h5', ''),
                            'type': 'unknown',
                            'path': model_path,
                            'error': model_info['error']
                        })
        
        return {
            'success': True,
            'models': model_files,
            'total_models': len(model_files)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load models: {str(e)}")

@router.get("/models/{model_name}")
async def get_model_info(model_name: str):
    """
    Get detailed information about a specific model
    """
    try:
        config = get_model_config()
        model_path = os.path.join(config.model_dir, f"{model_name}.h5")
        
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
        
        model_info = ModelUtils.get_model_info(model_path)
        
        if 'error' in model_info:
            raise HTTPException(status_code=500, detail=model_info['error'])
        
        return {
            'success': True,
            'model_info': model_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@router.delete("/models/{model_name}")
async def delete_model(model_name: str):
    """
    Delete a specific model
    """
    try:
        config = get_model_config()
        model_path = os.path.join(config.model_dir, f"{model_name}.h5")
        
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
        
        # Don't allow deletion of currently used models
        protected_models = ['cnn_final.h5', 'transfer_final.h5']
        if f"{model_name}.h5" in protected_models:
            raise HTTPException(status_code=403, detail=f"Cannot delete protected model '{model_name}'")
        
        os.remove(model_path)
        
        return {
            'success': True,
            'message': f"Model '{model_name}' deleted successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete model: {str(e)}")

@router.get("/models/compare")
async def compare_models():
    """
    Compare all available models
    """
    try:
        config = get_model_config()
        model_files = []
        
        # Find all .h5 files in models directory
        if os.path.exists(config.model_dir):
            for file in os.listdir(config.model_dir):
                if file.endswith('.h5'):
                    model_files.append(os.path.join(config.model_dir, file))
        
        if not model_files:
            return {
                'success': True,
                'message': 'No models found to compare',
                'comparison': []
            }
        
        # Compare models
        comparison_df = ModelUtils.compare_models(model_files)
        
        if comparison_df.empty:
            return {
                'success': True,
                'message': 'No valid models found for comparison',
                'comparison': []
            }
        
        # Convert DataFrame to list of dictionaries
        comparison_data = comparison_df.to_dict('records')
        
        return {
            'success': True,
            'comparison': comparison_data,
            'total_models': len(comparison_data)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compare models: {str(e)}")
