"""
API routes package
"""
from .predictions import router as predictions_router
from .models import router as models_router

__all__ = ["predictions_router", "models_router"]
