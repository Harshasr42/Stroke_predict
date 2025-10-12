#!/usr/bin/env python3
"""
Data download script for Stroke Prediction System
"""
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.core.config import settings
from src.core.logger import app_logger


def create_sample_data():
    """Create sample data for demonstration"""
    app_logger.info("Creating sample stroke prediction dataset")
    
    np.random.seed(42)
    n_samples = 5000
    
    # Create realistic data
    data = {
        'id': range(1, n_samples + 1),
        'gender': np.random.choice(['Male', 'Female', 'Other'], n_samples, p=[0.5, 0.48, 0.02]),
        'age': np.random.normal(50, 15, n_samples).clip(0, 100),
        'hypertension': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'heart_disease': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'ever_married': np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3]),
        'work_type': np.random.choice(['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'], 
                                    n_samples, p=[0.5, 0.2, 0.1, 0.1, 0.1]),
        'residence_type': np.random.choice(['Urban', 'Rural'], n_samples, p=[0.6, 0.4]),
        'avg_glucose_level': np.random.normal(100, 30, n_samples).clip(50, 300),
        'bmi': np.random.normal(25, 5, n_samples).clip(15, 50),
        'smoking_status': np.random.choice(['never smoked', 'formerly smoked', 'smokes', 'Unknown'], 
                                         n_samples, p=[0.4, 0.3, 0.2, 0.1])
    }
    
    # Create stroke target with realistic probabilities
    stroke_prob = (
        (data['age'] - 20) / 100 * 0.3 +  # Age factor
        data['hypertension'] * 0.2 +      # Hypertension factor
        data['heart_disease'] * 0.3 +     # Heart disease factor
        (data['bmi'] - 20) / 30 * 0.1 +   # BMI factor
        (data['avg_glucose_level'] - 80) / 200 * 0.1  # Glucose factor
    ).clip(0, 1)
    
    data['stroke'] = np.random.binomial(1, stroke_prob, n_samples)
    
    df = pd.DataFrame(data)
    
    # Add some missing values to BMI (realistic scenario)
    missing_bmi = np.random.choice(df.index, size=int(0.04 * len(df)), replace=False)
    df.loc[missing_bmi, 'bmi'] = np.nan
    
    app_logger.info(f"Created sample dataset with {len(df)} samples")
    app_logger.info(f"Stroke cases: {df['stroke'].sum()} ({df['stroke'].mean()*100:.1f}%)")
    app_logger.info(f"Missing BMI values: {df['bmi'].isnull().sum()}")
    
    return df


def download_kaggle_data():
    """Download data from Kaggle (requires kaggle API)"""
    try:
        import kaggle
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        app_logger.info("Downloading data from Kaggle")
        
        # Initialize Kaggle API
        api = KaggleApi()
        api.authenticate()
        
        # Download dataset
        api.dataset_download_files(
            'fedesoriano/stroke-prediction-dataset',
            path=settings.data_dir / 'raw',
            unzip=True
        )
        
        app_logger.info("Kaggle data downloaded successfully")
        return True
        
    except ImportError:
        app_logger.warning("Kaggle API not available. Install with: pip install kaggle")
        return False
    except Exception as e:
        app_logger.error(f"Error downloading from Kaggle: {e}")
        return False


def main():
    """Main data download function"""
    app_logger.info("Starting data download process")
    
    # Create data directory
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / 'raw').mkdir(exist_ok=True)
    (settings.data_dir / 'processed').mkdir(exist_ok=True)
    
    # Try to download from Kaggle first
    if download_kaggle_data():
        app_logger.info("Using Kaggle dataset")
    else:
        # Create sample data
        app_logger.info("Creating sample dataset for demonstration")
        df = create_sample_data()
        
        # Save sample data
        data_path = settings.data_dir / 'raw' / 'healthcare-dataset-stroke-data.csv'
        df.to_csv(data_path, index=False)
        app_logger.info(f"Sample data saved to {data_path}")
    
    app_logger.info("Data download process completed")


if __name__ == "__main__":
    main()
