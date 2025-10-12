"""
Configuration management for the Stroke Prediction System
"""
import os
from pathlib import Path
from typing import Optional
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # Environment
    env: str = Field(default="development", env="ENV")
    debug: bool = Field(default=True, env="DEBUG")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_workers: int = Field(default=1, env="API_WORKERS")
    
    # Streamlit Configuration
    streamlit_port: int = Field(default=8501, env="STREAMLIT_PORT")
    streamlit_host: str = Field(default="0.0.0.0", env="STREAMLIT_HOST")
    
    # MLflow Configuration
    mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db", env="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(default="stroke_prediction", env="MLFLOW_EXPERIMENT_NAME")
    
    # Model Configuration
    model_path: str = Field(default="saved_models/best_model.pkl", env="MODEL_PATH")
    model_version: str = Field(default="1.0.0", env="MODEL_VERSION")
    
    # Data Configuration
    data_path: str = Field(default="data/raw/healthcare-dataset-stroke-data.csv", env="DATA_PATH")
    processed_data_path: str = Field(default="data/processed/processed_data.csv", env="PROCESSED_DATA_PATH")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: str = Field(default="logs/app.log", env="LOG_FILE")
    
    # Security
    api_key: Optional[str] = Field(default=None, env="API_KEY")
    rate_limit: int = Field(default=100, env="RATE_LIMIT")
    
    # Database
    database_url: str = Field(default="sqlite:///stroke_prediction.db", env="DATABASE_URL")
    
    # External APIs
    kaggle_username: Optional[str] = Field(default=None, env="KAGGLE_USERNAME")
    kaggle_key: Optional[str] = Field(default=None, env="KAGGLE_KEY")
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    @property
    def base_dir(self) -> Path:
        """Get the base directory of the project"""
        return Path(__file__).parent.parent.parent
    
    @property
    def data_dir(self) -> Path:
        """Get the data directory"""
        return self.base_dir / "data"
    
    @property
    def models_dir(self) -> Path:
        """Get the models directory"""
        return self.base_dir / "saved_models"
    
    @property
    def logs_dir(self) -> Path:
        """Get the logs directory"""
        return self.base_dir / "logs"
    
    def create_directories(self):
        """Create necessary directories"""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "processed").mkdir(exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
settings.create_directories()
