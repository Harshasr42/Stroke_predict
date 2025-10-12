"""
AutoML training using AutoGluon for stroke prediction
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from autogluon.tabular import TabularPredictor
import joblib
from pathlib import Path
import time

from ..core.config import settings
from ..core.logger import app_logger
from ..core.mlflow_utils import mlflow_manager


class AutoMLTrainer:
    """AutoML trainer using AutoGluon for stroke prediction"""
    
    def __init__(self, target_column: str = 'stroke'):
        self.target_column = target_column
        self.predictor = None
        self.training_time = None
        self.best_model_name = None
        self.feature_importance = None
        self.model_performance = None
        
    def train_automl_model(
        self, 
        train_data: pd.DataFrame, 
        test_data: Optional[pd.DataFrame] = None,
        presets: str = 'best_quality',
        time_limit: int = 3600,  # 1 hour
        eval_metric: str = 'roc_auc'
    ) -> Dict[str, Any]:
        """
        Train AutoML model using AutoGluon
        
        Args:
            train_data: Training dataset
            test_data: Optional test dataset
            presets: AutoGluon presets ('best_quality', 'high_quality', 'good_quality', 'medium_quality', 'optimize_for_deployment')
            time_limit: Training time limit in seconds
            eval_metric: Evaluation metric
            
        Returns:
            Dictionary with training results
        """
        app_logger.info(f"Starting AutoML training with preset: {presets}")
        start_time = time.time()
        
        # Initialize AutoGluon predictor
        self.predictor = TabularPredictor(
            label=self.target_column,
            problem_type='binary',
            eval_metric=eval_metric,
            path=settings.models_dir / 'autogluon_models'
        )
        
        # Start MLflow run
        with mlflow_manager.start_run(run_name=f"autogluon_{presets}_{int(time.time())}") as run:
            try:
                # Train the model
                app_logger.info("Training AutoGluon model...")
                self.predictor.fit(
                    train_data,
                    presets=presets,
                    time_limit=time_limit,
                    verbosity=2
                )
                
                # Get training time
                self.training_time = time.time() - start_time
                app_logger.info(f"Training completed in {self.training_time:.2f} seconds")
                
                # Get model performance
                if test_data is not None:
                    performance = self.predictor.evaluate(test_data, silent=True)
                    self.model_performance = performance
                    app_logger.info(f"Model performance: {performance}")
                else:
                    # Use validation performance
                    performance = self.predictor.evaluate(train_data, silent=True)
                    self.model_performance = performance
                
                # Get feature importance
                self.feature_importance = self.predictor.feature_importance(train_data)
                app_logger.info(f"Feature importance calculated for {len(self.feature_importance)} features")
                
                # Get best model info
                leaderboard = self.predictor.leaderboard(train_data, silent=True)
                self.best_model_name = leaderboard.index[0] if not leaderboard.empty else "Unknown"
                
                # Log to MLflow
                mlflow_manager.log_model_params({
                    'presets': presets,
                    'time_limit': time_limit,
                    'eval_metric': eval_metric,
                    'training_time': self.training_time,
                    'best_model': self.best_model_name
                })
                
                mlflow_manager.log_model_metrics(performance)
                
                # Save the predictor
                self.save_predictor()
                
                # Log model to MLflow
                mlflow_manager.log_model(
                    self.predictor,
                    "autogluon_model",
                    input_example=train_data.head(1).to_dict()
                )
                
                app_logger.info("AutoML training completed successfully")
                
                return {
                    'success': True,
                    'performance': performance,
                    'training_time': self.training_time,
                    'best_model': self.best_model_name,
                    'feature_importance': self.feature_importance.to_dict(),
                    'leaderboard': leaderboard.to_dict()
                }
                
            except Exception as e:
                app_logger.error(f"Error in AutoML training: {e}")
                return {
                    'success': False,
                    'error': str(e)
                }
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Make predictions using the trained model"""
        if self.predictor is None:
            raise ValueError("Model not trained yet. Call train_automl_model first.")
        
        try:
            predictions = self.predictor.predict(data)
            app_logger.info(f"Generated predictions for {len(predictions)} samples")
            return predictions
        except Exception as e:
            app_logger.error(f"Error making predictions: {e}")
            raise
    
    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities"""
        if self.predictor is None:
            raise ValueError("Model not trained yet. Call train_automl_model first.")
        
        try:
            probabilities = self.predictor.predict_proba(data)
            app_logger.info(f"Generated probabilities for {len(probabilities)} samples")
            return probabilities
        except Exception as e:
            app_logger.error(f"Error getting prediction probabilities: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained model"""
        if self.predictor is None:
            return {'error': 'Model not trained yet'}
        
        try:
            info = {
                'model_type': 'AutoGluon TabularPredictor',
                'target_column': self.target_column,
                'best_model': self.best_model_name,
                'training_time': self.training_time,
                'performance': self.model_performance,
                'feature_importance': self.feature_importance.to_dict() if self.feature_importance is not None else None
            }
            
            # Get leaderboard if available
            try:
                leaderboard = self.predictor.leaderboard()
                info['leaderboard'] = leaderboard.to_dict()
            except:
                info['leaderboard'] = None
            
            return info
            
        except Exception as e:
            app_logger.error(f"Error getting model info: {e}")
            return {'error': str(e)}
    
    def save_predictor(self, filepath: Optional[str] = None):
        """Save the trained predictor"""
        if self.predictor is None:
            raise ValueError("No model to save")
        
        if filepath is None:
            filepath = settings.models_dir / 'autogluon_predictor.pkl'
        
        try:
            # AutoGluon models are already saved in the predictor path
            # We just need to save metadata
            metadata = {
                'target_column': self.target_column,
                'best_model_name': self.best_model_name,
                'training_time': self.training_time,
                'model_performance': self.model_performance,
                'feature_importance': self.feature_importance.to_dict() if self.feature_importance is not None else None
            }
            
            joblib.dump(metadata, filepath)
            app_logger.info(f"Predictor metadata saved to {filepath}")
            
        except Exception as e:
            app_logger.error(f"Error saving predictor: {e}")
            raise
    
    def load_predictor(self, filepath: Optional[str] = None):
        """Load a saved predictor"""
        if filepath is None:
            filepath = settings.models_dir / 'autogluon_predictor.pkl'
        
        try:
            # Load metadata
            metadata = joblib.load(filepath)
            self.target_column = metadata['target_column']
            self.best_model_name = metadata['best_model_name']
            self.training_time = metadata['training_time']
            self.model_performance = metadata['model_performance']
            self.feature_importance = pd.Series(metadata['feature_importance']) if metadata['feature_importance'] else None
            
            # Load the actual predictor
            predictor_path = settings.models_dir / 'autogluon_models'
            self.predictor = TabularPredictor.load(predictor_path)
            
            app_logger.info(f"Predictor loaded from {filepath}")
            
        except Exception as e:
            app_logger.error(f"Error loading predictor: {e}")
            raise
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get top N most important features"""
        if self.feature_importance is None:
            app_logger.warning("No feature importance available")
            return pd.DataFrame()
        
        return self.feature_importance.head(top_n).reset_index()
    
    def explain_predictions(self, data: pd.DataFrame, sample_size: int = 100) -> Dict[str, Any]:
        """Get explanations for predictions (if supported by the model)"""
        if self.predictor is None:
            raise ValueError("Model not trained yet")
        
        try:
            # Get a sample for explanation
            sample_data = data.sample(min(sample_size, len(data)))
            
            # Get predictions and probabilities
            predictions = self.predict(sample_data)
            probabilities = self.predict_proba(sample_data)
            
            # Get feature importance for the sample
            explanations = {
                'sample_predictions': predictions.tolist(),
                'sample_probabilities': probabilities.tolist(),
                'feature_importance': self.get_feature_importance().to_dict(),
                'sample_size': len(sample_data)
            }
            
            return explanations
            
        except Exception as e:
            app_logger.error(f"Error explaining predictions: {e}")
            return {'error': str(e)}


def train_automl_pipeline(
    train_data: pd.DataFrame,
    test_data: Optional[pd.DataFrame] = None,
    presets: str = 'best_quality'
) -> AutoMLTrainer:
    """
    Complete AutoML training pipeline
    
    Args:
        train_data: Training dataset
        test_data: Optional test dataset
        presets: AutoGluon presets
        
    Returns:
        Trained AutoMLTrainer instance
    """
    app_logger.info("Starting AutoML training pipeline")
    
    # Initialize trainer
    trainer = AutoMLTrainer()
    
    # Train the model
    results = trainer.train_automl_model(
        train_data=train_data,
        test_data=test_data,
        presets=presets,
        time_limit=3600  # 1 hour
    )
    
    if results['success']:
        app_logger.info("AutoML training pipeline completed successfully")
        return trainer
    else:
        app_logger.error(f"AutoML training pipeline failed: {results['error']}")
        raise RuntimeError(f"AutoML training failed: {results['error']}")
