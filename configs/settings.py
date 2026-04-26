"""
Professional configuration management system
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path

@dataclass
class ModelConfig:
    """Model configuration parameters"""
    # Dataset paths
    train_dir: str = r"C:\Users\niluh\dataset_merged\train"
    test_dir: str = r"C:\Users\niluh\dataset_merged\test"
    val_dir: Optional[str] = None
    
    # Model parameters
    img_size_cnn: Tuple[int, int] = (48, 48)
    img_size_transfer: Tuple[int, int] = (96, 96)
    batch_size_cnn: int = 64
    batch_size_transfer: int = 32
    
    # Training parameters
    epochs_cnn: int = 50
    epochs_transfer: int = 30
    learning_rate_cnn: float = 0.001
    learning_rate_transfer: float = 0.0001
    fine_tune_lr: float = 1e-5
    
    # Model paths
    model_dir: str = "model"
    results_dir: str = "results"
    
    # Emotion labels (FER2013)
    emotion_labels: List[str] = field(default_factory=lambda: [
        'angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'
    ])
    
    # Data augmentation
    rotation_range: int = 20
    width_shift_range: float = 0.2
    height_shift_range: float = 0.2
    zoom_range: float = 0.2
    horizontal_flip: bool = True
    brightness_range: List[float] = field(default_factory=lambda: [0.8, 1.2])
    shear_range: float = 0.1
    
    # Regularization
    dropout_rate: float = 0.25
    dense_dropout: float = 0.5
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        Path(self.model_dir).mkdir(parents=True, exist_ok=True)
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)
        
        # Validate dataset directories
        if not os.path.exists(self.train_dir):
            print(f"⚠️  Warning: Training directory not found: {self.train_dir}")
        if not os.path.exists(self.test_dir):
            print(f"⚠️  Warning: Test directory not found: {self.test_dir}")

@dataclass
class WebcamConfig:
    """Webcam configuration"""
    camera_id: int = 0
    fps_target: int = 30
    buffer_size: int = 10
    min_face_size: Tuple[int, int] = (60, 60)
    scale_factor: float = 1.1
    min_neighbors: int = 5
    confidence_threshold: float = 0.5
    display_size: Tuple[int, int] = (640, 480)
    
    # Face detection cascade
    cascade_path: str = "haarcascade_frontalface_default.xml"

@dataclass
class APIConfig:
    """API configuration for deployment"""
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    reload: bool = False
    log_level: str = "INFO"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    
    # Security
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    rate_limit: str = "10/minute"
    
    # Performance
    max_workers: int = 4
    timeout: int = 30
    
    # Authentication (optional)
    secret_key: Optional[str] = None
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

@dataclass
class WebConfig:
    """Web interface configuration"""
    title: str = "Emotion Detection AI"
    theme: str = "light"
    layout: str = "wide"
    sidebar_state: str = "expanded"
    
    # UI Elements
    show_sidebar: bool = True
    show_metrics: bool = True
    show_gradcam: bool = True
    show_history: bool = True
    
    # File upload
    max_upload_size: int = 5 * 1024 * 1024  # 5MB
    allowed_extensions: List[str] = field(default_factory=lambda: [
        'jpg', 'jpeg', 'png', 'webp'
    ])

@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "logs/app.log"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    
    # Console logging
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    
    def __post_init__(self):
        """Create log directory"""
        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)

@dataclass
class DatabaseConfig:
    """Database configuration (for future use)"""
    url: str = "sqlite:///emotion_detection.db"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10

class ConfigManager:
    """Professional configuration manager"""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize configuration manager
        
        Args:
            config_file: Path to configuration file
        """
        self.config_file = config_file or "configs/config.yaml"
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or environment variables"""
        config = {}
        
        # Load from environment variables
        config.update(self._load_from_env())
        
        # Load from file if exists
        if os.path.exists(self.config_file):
            config.update(self._load_from_file())
        
        return config
    
    def _load_from_env(self) -> Dict[str, Any]:
        """Load configuration from environment variables"""
        env_config = {}
        
        # Model configuration
        if os.getenv('TRAIN_DIR'):
            env_config['train_dir'] = os.getenv('TRAIN_DIR')
        if os.getenv('TEST_DIR'):
            env_config['test_dir'] = os.getenv('TEST_DIR')
        if os.getenv('MODEL_DIR'):
            env_config['model_dir'] = os.getenv('MODEL_DIR')
        if os.getenv('RESULTS_DIR'):
            env_config['results_dir'] = os.getenv('RESULTS_DIR')
        
        # API configuration
        if os.getenv('API_HOST'):
            env_config['host'] = os.getenv('API_HOST')
        if os.getenv('API_PORT'):
            env_config['port'] = int(os.getenv('API_PORT'))
        if os.getenv('API_DEBUG'):
            env_config['debug'] = os.getenv('API_DEBUG').lower() == 'true'
        
        # Database configuration
        if os.getenv('DATABASE_URL'):
            env_config['url'] = os.getenv('DATABASE_URL')
        
        return env_config
    
    def _load_from_file(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            import yaml
            with open(self.config_file, 'r') as f:
                return yaml.safe_load(f) or {}
        except ImportError:
            print("⚠️  PyYAML not installed, using default configuration")
            return {}
        except Exception as e:
            print(f"⚠️  Error loading config file: {e}")
            return {}
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration"""
        model_config_dict = self._config.get('model', {})
        return ModelConfig(**model_config_dict)
    
    def get_webcam_config(self) -> WebcamConfig:
        """Get webcam configuration"""
        webcam_config_dict = self._config.get('webcam', {})
        return WebcamConfig(**webcam_config_dict)
    
    def get_api_config(self) -> APIConfig:
        """Get API configuration"""
        api_config_dict = self._config.get('api', {})
        return APIConfig(**api_config_dict)
    
    def get_web_config(self) -> WebConfig:
        """Get web configuration"""
        web_config_dict = self._config.get('web', {})
        return WebConfig(**web_config_dict)
    
    def get_logging_config(self) -> LoggingConfig:
        """Get logging configuration"""
        logging_config_dict = self._config.get('logging', {})
        return LoggingConfig(**logging_config_dict)
    
    def get_database_config(self) -> DatabaseConfig:
        """Get database configuration"""
        db_config_dict = self._config.get('database', {})
        return DatabaseConfig(**db_config_dict)
    
    def save_config(self) -> None:
        """Save current configuration to file"""
        try:
            import yaml
            
            config_dict = {
                'model': self.get_model_config().__dict__,
                'webcam': self.get_webcam_config().__dict__,
                'api': self.get_api_config().__dict__,
                'web': self.get_web_config().__dict__,
                'logging': self.get_logging_config().__dict__,
                'database': self.get_database_config().__dict__
            }
            
            # Create config directory
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            
            with open(self.config_file, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
            
            print(f"✅ Configuration saved to {self.config_file}")
            
        except ImportError:
            print("⚠️  PyYAML not installed, cannot save configuration")
        except Exception as e:
            print(f"❌ Error saving configuration: {e}")

# Global configuration instances
config_manager = ConfigManager()

# Convenience functions
def get_model_config() -> ModelConfig:
    """Get model configuration"""
    return config_manager.get_model_config()

def get_webcam_config() -> WebcamConfig:
    """Get webcam configuration"""
    return config_manager.get_webcam_config()

def get_api_config() -> APIConfig:
    """Get API configuration"""
    return config_manager.get_api_config()

def get_web_config() -> WebConfig:
    """Get web configuration"""
    return config_manager.get_web_config()

def get_logging_config() -> LoggingConfig:
    """Get logging configuration"""
    return config_manager.get_logging_config()

def get_database_config() -> DatabaseConfig:
    """Get database configuration"""
    return config_manager.get_database_config()

def save_config() -> None:
    """Save current configuration"""
    config_manager.save_config()

# Global configuration instances
model_config = ModelConfig()
webcam_config = WebcamConfig()
api_config = APIConfig()
