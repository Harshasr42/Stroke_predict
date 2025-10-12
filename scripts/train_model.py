#!/usr/bin/env python3
"""
Model training script for Stroke Prediction System
"""
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

from src.data.preprocessor import StrokeDataPreprocessor, load_stroke_data
from src.models.automl_trainer import AutoMLTrainer
from src.core.config import settings
from src.core.logger import app_logger


def train_baseline_model(df):
    """Train a baseline Random Forest model"""
    app_logger.info("Training baseline Random Forest model")
    
    # Preprocess data
    preprocessor = StrokeDataPreprocessor()
    X, y = preprocessor.fit_transform(df, 'stroke')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    auc_score = roc_auc_score(y_test, y_pred_proba)
    app_logger.info(f"Baseline model ROC-AUC: {auc_score:.3f}")
    
    # Save model and preprocessor
    model_path = settings.models_dir / "best_model.pkl"
    preprocessor_path = settings.models_dir / "preprocessor.pkl"
    
    joblib.dump(model, model_path)
    preprocessor.save_preprocessor(preprocessor_path)
    
    app_logger.info(f"Model saved to {model_path}")
    app_logger.info(f"Preprocessor saved to {preprocessor_path}")
    
    return model, preprocessor, auc_score


def train_automl_model(df):
    """Train AutoML model using AutoGluon"""
    app_logger.info("Training AutoML model with AutoGluon")
    
    try:
        # Initialize trainer
        trainer = AutoMLTrainer()
        
        # Split data
        train_data, test_data = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['stroke']
        )
        
        # Train model
        results = trainer.train_automl_model(
            train_data=train_data,
            test_data=test_data,
            presets='best_quality',
            time_limit=1800  # 30 minutes
        )
        
        if results['success']:
            app_logger.info("AutoML training completed successfully")
            app_logger.info(f"Performance: {results['performance']}")
            return trainer, results['performance']
        else:
            app_logger.error(f"AutoML training failed: {results['error']}")
            return None, None
            
    except Exception as e:
        app_logger.error(f"Error in AutoML training: {e}")
        return None, None


def main():
    """Main training function"""
    app_logger.info("Starting model training pipeline")
    
    # Load data
    data_path = settings.data_path
    if not os.path.exists(data_path):
        app_logger.error(f"Data file not found: {data_path}")
        app_logger.info("Please download the dataset and place it in data/raw/")
        return
    
    app_logger.info(f"Loading data from {data_path}")
    df = load_stroke_data(data_path)
    app_logger.info(f"Loaded dataset with shape: {df.shape}")
    
    # Train baseline model
    baseline_model, preprocessor, baseline_auc = train_baseline_model(df)
    
    # Train AutoML model
    automl_trainer, automl_performance = train_automl_model(df)
    
    # Compare models
    app_logger.info("Model comparison:")
    app_logger.info(f"Baseline Random Forest ROC-AUC: {baseline_auc:.3f}")
    
    if automl_performance:
        automl_auc = automl_performance.get('roc_auc', 0)
        app_logger.info(f"AutoML ROC-AUC: {automl_auc:.3f}")
        
        if automl_auc > baseline_auc:
            app_logger.info("AutoML model performs better!")
        else:
            app_logger.info("Baseline model performs better!")
    
    app_logger.info("Model training pipeline completed")


if __name__ == "__main__":
    main()
