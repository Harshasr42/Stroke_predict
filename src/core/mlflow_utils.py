"""
MLflow utilities for experiment tracking and model management
"""
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
from pathlib import Path
from typing import Dict, Any, Optional
from .config import settings
from .logger import app_logger


class MLflowManager:
    """MLflow experiment and model management"""
    
    def __init__(self):
        self.tracking_uri = settings.mlflow_tracking_uri
        self.experiment_name = settings.mlflow_experiment_name
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        mlflow.set_tracking_uri(self.tracking_uri)
        
        # Create or get experiment
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(self.experiment_name)
                app_logger.info(f"Created new experiment: {self.experiment_name}")
            else:
                experiment_id = experiment.experiment_id
                app_logger.info(f"Using existing experiment: {self.experiment_name}")
        except Exception as e:
            app_logger.error(f"Error setting up MLflow: {e}")
            raise
    
    def start_run(self, run_name: Optional[str] = None) -> mlflow.ActiveRun:
        """Start a new MLflow run"""
        return mlflow.start_run(run_name=run_name)
    
    def log_model_params(self, params: Dict[str, Any]):
        """Log model parameters"""
        mlflow.log_params(params)
        app_logger.info(f"Logged parameters: {params}")
    
    def log_model_metrics(self, metrics: Dict[str, float]):
        """Log model metrics"""
        mlflow.log_metrics(metrics)
        app_logger.info(f"Logged metrics: {metrics}")
    
    def log_model_artifacts(self, artifacts_path: str):
        """Log model artifacts"""
        mlflow.log_artifacts(artifacts_path)
        app_logger.info(f"Logged artifacts from: {artifacts_path}")
    
    def log_model(self, model, model_name: str, signature=None, input_example=None):
        """Log a trained model"""
        try:
            if hasattr(model, 'predict_proba'):
                # For sklearn models
                mlflow.sklearn.log_model(
                    model, 
                    model_name,
                    signature=signature,
                    input_example=input_example
                )
            elif hasattr(model, 'booster'):
                # For XGBoost models
                mlflow.xgboost.log_model(
                    model,
                    model_name,
                    signature=signature,
                    input_example=input_example
                )
            else:
                # Generic model logging
                mlflow.pyfunc.log_model(
                    model,
                    model_name,
                    signature=signature,
                    input_example=input_example
                )
            app_logger.info(f"Logged model: {model_name}")
        except Exception as e:
            app_logger.error(f"Error logging model {model_name}: {e}")
            raise
    
    def get_best_model(self, metric_name: str = "roc_auc", ascending: bool = False):
        """Get the best model based on a metric"""
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            
            if runs.empty:
                app_logger.warning("No runs found in experiment")
                return None
            
            # Sort by metric
            sorted_runs = runs.sort_values(f"metrics.{metric_name}", ascending=ascending)
            best_run = sorted_runs.iloc[0]
            
            app_logger.info(f"Best model found: {best_run['run_id']} with {metric_name}={best_run[f'metrics.{metric_name}']}")
            return best_run
            
        except Exception as e:
            app_logger.error(f"Error getting best model: {e}")
            return None
    
    def load_model(self, run_id: str, model_name: str = "model"):
        """Load a model from MLflow"""
        try:
            model_uri = f"runs:/{run_id}/{model_name}"
            model = mlflow.sklearn.load_model(model_uri)
            app_logger.info(f"Loaded model from run: {run_id}")
            return model
        except Exception as e:
            app_logger.error(f"Error loading model from run {run_id}: {e}")
            return None


# Global MLflow manager instance
mlflow_manager = MLflowManager()
