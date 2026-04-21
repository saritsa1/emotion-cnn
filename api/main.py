"""
Main FastAPI application for emotion detection API
"""
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from api.routes import predictions_router, models_router
from configs.settings import get_api_config

# Initialize FastAPI app
def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    config = get_api_config()
    
    app = FastAPI(
        title="Emotion Detection API",
        description="Advanced AI-powered emotion detection with explainable AI",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers
    app.include_router(predictions_router)
    app.include_router(models_router)
    
    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint"""
        try:
            import psutil
            import tensorflow as tf
            
            return {
                "status": "healthy",
                "timestamp": "2024-01-01T12:00:00Z",  # Would use actual timestamp
                "models_loaded": len(predictions_router.models_cache),
                "gpu_available": len(tf.config.list_physical_devices('GPU')) > 0,
                "memory_usage": psutil.virtual_memory().percent,
                "cpu_usage": psutil.cpu_percent()
            }
        except ImportError:
            return {
                "status": "healthy",
                "models_loaded": len(predictions_router.models_cache)
            }
    
    # Root endpoint
    @app.get("/")
    async def root():
        """Root endpoint"""
        return {
            "message": "Emotion Detection API",
            "version": "1.0.0",
            "docs": "/docs",
            "models_loaded": len(predictions_router.models_cache)
        }
    
    return app

# Create app instance
app = create_app()

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    from configs.settings import get_api_config
    
    config = get_api_config()
    
    print("🚀 Starting Emotion Detection API...")
    print(f"📊 Server: http://{config.host}:{config.port}")
    print(f"📚 Docs: http://{config.host}:{config.port}/docs")
    
    uvicorn.run(
        "api.main:app",
        host=config.host,
        port=config.port,
        reload=config.reload,
        log_level=config.log_level.lower()
    )
