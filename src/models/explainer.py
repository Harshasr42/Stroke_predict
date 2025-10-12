"""
Model explainability using SHAP for stroke prediction
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from ..core.config import settings
from ..core.logger import app_logger


class ModelExplainer:
    """SHAP-based model explainer for stroke prediction"""
    
    def __init__(self, model=None, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        
    def fit_explainer(self, X_train: pd.DataFrame, model_type: str = 'tree'):
        """
        Fit SHAP explainer to the model
        
        Args:
            X_train: Training data for background
            model_type: Type of model ('tree', 'linear', 'kernel', 'deep')
        """
        app_logger.info(f"Fitting SHAP explainer for {model_type} model")
        
        try:
            if model_type == 'tree':
                self.explainer = shap.TreeExplainer(self.model)
            elif model_type == 'linear':
                self.explainer = shap.LinearExplainer(self.model, X_train)
            elif model_type == 'kernel':
                # Use a subset for kernel explainer (faster)
                background = shap.sample(X_train, 100)
                self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
            elif model_type == 'deep':
                self.explainer = shap.DeepExplainer(self.model, X_train.values)
            else:
                # Default to tree explainer
                self.explainer = shap.TreeExplainer(self.model)
            
            app_logger.info("SHAP explainer fitted successfully")
            
        except Exception as e:
            app_logger.error(f"Error fitting SHAP explainer: {e}")
            # Fallback to kernel explainer
            try:
                background = shap.sample(X_train, 50)
                self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
                app_logger.info("Using Kernel explainer as fallback")
            except Exception as e2:
                app_logger.error(f"Error with fallback explainer: {e2}")
                raise
    
    def explain_global(self, X: pd.DataFrame, max_display: int = 20) -> Dict[str, Any]:
        """
        Generate global explanations for the model
        
        Args:
            X: Data to explain
            max_display: Maximum number of features to display
            
        Returns:
            Dictionary with global explanations
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_explainer first.")
        
        app_logger.info("Generating global explanations")
        
        try:
            # Calculate SHAP values
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification, use positive class
            else:
                shap_values = self.explainer(X)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Get expected value
            if hasattr(self.explainer, 'expected_value'):
                self.expected_value = self.explainer.expected_value
            else:
                self.expected_value = np.mean(shap_values)
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values).mean(axis=0)
            feature_names = self.feature_names if self.feature_names else [f'feature_{i}' for i in range(len(feature_importance))]
            
            # Create importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            # Get top features
            top_features = importance_df.head(max_display)
            
            explanations = {
                'feature_importance': top_features.to_dict('records'),
                'expected_value': float(self.expected_value),
                'shap_values_mean': shap_values.mean(axis=0).tolist(),
                'shap_values_std': shap_values.std(axis=0).tolist(),
                'feature_names': feature_names,
                'num_features': len(feature_names)
            }
            
            app_logger.info(f"Global explanations generated for {len(feature_names)} features")
            return explanations
            
        except Exception as e:
            app_logger.error(f"Error generating global explanations: {e}")
            return {'error': str(e)}
    
    def explain_local(self, X: pd.DataFrame, sample_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """
        Generate local explanations for specific samples
        
        Args:
            X: Data to explain
            sample_indices: Specific samples to explain (if None, explain all)
            
        Returns:
            Dictionary with local explanations
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_explainer first.")
        
        app_logger.info("Generating local explanations")
        
        try:
            # Select samples to explain
            if sample_indices is not None:
                X_sample = X.iloc[sample_indices]
            else:
                X_sample = X.head(10)  # Limit to first 10 samples for performance
            
            # Calculate SHAP values
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X_sample)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification
            else:
                shap_values = self.explainer(X_sample)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Get feature names
            feature_names = self.feature_names if self.feature_names else [f'feature_{i}' for i in range(X_sample.shape[1])]
            
            # Create explanations for each sample
            local_explanations = []
            for i, (idx, row) in enumerate(X_sample.iterrows()):
                sample_explanation = {
                    'sample_index': int(idx),
                    'feature_values': row.to_dict(),
                    'shap_values': shap_values[i].tolist(),
                    'prediction_contribution': shap_values[i].sum(),
                    'base_value': float(self.expected_value) if self.expected_value is not None else 0.0,
                    'predicted_value': float(self.expected_value + shap_values[i].sum()) if self.expected_value is not None else 0.0
                }
                local_explanations.append(sample_explanation)
            
            explanations = {
                'local_explanations': local_explanations,
                'feature_names': feature_names,
                'num_samples': len(local_explanations)
            }
            
            app_logger.info(f"Local explanations generated for {len(local_explanations)} samples")
            return explanations
            
        except Exception as e:
            app_logger.error(f"Error generating local explanations: {e}")
            return {'error': str(e)}
    
    def get_feature_importance(self, X: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance based on SHAP values
        
        Args:
            X: Data to analyze
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_explainer first.")
        
        try:
            # Calculate SHAP values
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification
            else:
                shap_values = self.explainer(X)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Calculate mean absolute SHAP values
            feature_importance = np.abs(shap_values).mean(axis=0)
            feature_names = self.feature_names if self.feature_names else [f'feature_{i}' for i in range(len(feature_importance))]
            
            # Create importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance,
                'mean_shap': shap_values.mean(axis=0),
                'std_shap': shap_values.std(axis=0)
            }).sort_values('importance', ascending=False)
            
            return importance_df.head(top_n)
            
        except Exception as e:
            app_logger.error(f"Error calculating feature importance: {e}")
            return pd.DataFrame()
    
    def create_waterfall_plot(self, X: pd.DataFrame, sample_idx: int = 0, save_path: Optional[str] = None):
        """
        Create SHAP waterfall plot for a specific sample
        
        Args:
            X: Data to explain
            sample_idx: Index of sample to explain
            save_path: Path to save the plot
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_explainer first.")
        
        try:
            # Get SHAP values for the sample
            sample = X.iloc[[sample_idx]]
            
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(sample)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification
            else:
                shap_values = self.explainer(sample)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Create waterfall plot
            plt.figure(figsize=(10, 8))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=self.expected_value if self.expected_value is not None else 0,
                    data=sample.iloc[0].values,
                    feature_names=self.feature_names if self.feature_names else sample.columns.tolist()
                )
            )
            
            plt.title(f'SHAP Waterfall Plot - Sample {sample_idx}')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                app_logger.info(f"Waterfall plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            app_logger.error(f"Error creating waterfall plot: {e}")
    
    def create_summary_plot(self, X: pd.DataFrame, save_path: Optional[str] = None):
        """
        Create SHAP summary plot
        
        Args:
            X: Data to explain
            save_path: Path to save the plot
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit_explainer first.")
        
        try:
            # Calculate SHAP values
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # For binary classification
            else:
                shap_values = self.explainer(X)
                if hasattr(shap_values, 'values'):
                    shap_values = shap_values.values
            
            # Create summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values,
                X,
                feature_names=self.feature_names if self.feature_names else X.columns.tolist(),
                show=False
            )
            
            plt.title('SHAP Summary Plot')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                app_logger.info(f"Summary plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            app_logger.error(f"Error creating summary plot: {e}")
    
    def save_explanations(self, explanations: Dict[str, Any], filepath: str):
        """Save explanations to JSON file"""
        try:
            with open(filepath, 'w') as f:
                json.dump(explanations, f, indent=2, default=str)
            app_logger.info(f"Explanations saved to {filepath}")
        except Exception as e:
            app_logger.error(f"Error saving explanations: {e}")
    
    def load_explanations(self, filepath: str) -> Dict[str, Any]:
        """Load explanations from JSON file"""
        try:
            with open(filepath, 'r') as f:
                explanations = json.load(f)
            app_logger.info(f"Explanations loaded from {filepath}")
            return explanations
        except Exception as e:
            app_logger.error(f"Error loading explanations: {e}")
            return {}


def create_explainer_for_model(model, X_train: pd.DataFrame, feature_names: Optional[List[str]] = None) -> ModelExplainer:
    """
    Create and fit explainer for a trained model
    
    Args:
        model: Trained model
        X_train: Training data
        feature_names: Feature names
        
    Returns:
        Fitted ModelExplainer instance
    """
    app_logger.info("Creating model explainer")
    
    # Initialize explainer
    explainer = ModelExplainer(model=model, feature_names=feature_names)
    
    # Determine model type
    model_type = 'tree'  # Default
    if hasattr(model, 'coef_'):
        model_type = 'linear'
    elif hasattr(model, 'predict_proba'):
        # Try tree explainer first
        try:
            explainer.fit_explainer(X_train, 'tree')
        except:
            # Fallback to kernel explainer
            explainer.fit_explainer(X_train, 'kernel')
    
    app_logger.info(f"Explainer created with type: {model_type}")
    return explainer
