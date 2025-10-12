"""
Advanced data preprocessing pipeline for stroke prediction
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
import joblib
from pathlib import Path

from ..core.config import settings
from ..core.logger import app_logger


class StrokeDataPreprocessor:
    """Advanced preprocessing pipeline for stroke prediction data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.onehot_encoder = OneHotEncoder(drop='first', sparse_output=False)
        self.knn_imputer = KNNImputer(n_neighbors=5)
        self.smote_tomek = SMOTETomek(random_state=42)
        self.preprocessor = None
        self.feature_names = None
        self.is_fitted = False
        
    def _create_age_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create age groups for better categorical representation"""
        df = df.copy()
        df['age_group'] = pd.cut(
            df['age'], 
            bins=[0, 18, 30, 45, 60, 75, 100], 
            labels=['0-18', '19-30', '31-45', '46-60', '61-75', '75+']
        )
        return df
    
    def _create_bmi_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create BMI categories based on WHO standards"""
        df = df.copy()
        df['bmi_category'] = pd.cut(
            df['bmi'], 
            bins=[0, 18.5, 25, 30, 100], 
            labels=['Underweight', 'Normal', 'Overweight', 'Obese']
        )
        return df
    
    def _create_glucose_risk_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create glucose risk levels"""
        df = df.copy()
        df['glucose_risk'] = pd.cut(
            df['avg_glucose_level'],
            bins=[0, 100, 125, 200, 1000],
            labels=['Normal', 'Prediabetes', 'Diabetes', 'Severe Diabetes']
        )
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df = df.copy()
        
        # Age and hypertension interaction
        df['age_hypertension'] = df['age'] * df['hypertension']
        
        # Age and heart disease interaction
        df['age_heart_disease'] = df['age'] * df['heart_disease']
        
        # BMI and glucose interaction
        df['bmi_glucose'] = df['bmi'] * df['avg_glucose_level']
        
        # Age and smoking interaction (if smoking status is encoded)
        if 'smoking_status_encoded' in df.columns:
            df['age_smoking'] = df['age'] * df['smoking_status_encoded']
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with smart imputation"""
        df = df.copy()
        
        # For BMI, use KNN imputation
        if 'bmi' in df.columns and df['bmi'].isnull().sum() > 0:
            # Use age, gender, and other health indicators for BMI imputation
            bmi_features = ['age', 'gender', 'hypertension', 'heart_disease', 'avg_glucose_level']
            available_features = [col for col in bmi_features if col in df.columns]
            
            if len(available_features) > 0:
                # Encode categorical variables for KNN
                temp_df = df[available_features + ['bmi']].copy()
                for col in temp_df.select_dtypes(include=['object']).columns:
                    le = LabelEncoder()
                    temp_df[col] = le.fit_transform(temp_df[col].astype(str))
                
                # KNN imputation
                imputer = KNNImputer(n_neighbors=5)
                temp_df_imputed = imputer.fit_transform(temp_df)
                
                # Update original dataframe
                df['bmi'] = temp_df_imputed[:, -1]
                app_logger.info(f"Imputed {df['bmi'].isnull().sum()} missing BMI values using KNN")
        
        return df
    
    def _encode_categorical_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables appropriately"""
        df = df.copy()
        
        # Binary encoding for binary variables
        binary_vars = ['hypertension', 'heart_disease', 'ever_married']
        for var in binary_vars:
            if var in df.columns:
                df[var] = df[var].map({'Yes': 1, 'No': 0, 1: 1, 0: 0})
        
        # Label encoding for ordinal variables
        ordinal_vars = ['work_type', 'Residence_type', 'smoking_status']
        for var in ordinal_vars:
            if var in df.columns:
                le = LabelEncoder()
                df[f'{var}_encoded'] = le.fit_transform(df[var].astype(str))
                self.label_encoders[var] = le
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'stroke') -> Tuple[pd.DataFrame, pd.Series]:
        """Fit and transform the data"""
        app_logger.info("Starting data preprocessing pipeline")
        
        # Create a copy to avoid modifying original
        df_processed = df.copy()
        
        # Step 1: Create derived features
        df_processed = self._create_age_groups(df_processed)
        df_processed = self._create_bmi_categories(df_processed)
        df_processed = self._create_glucose_risk_levels(df_processed)
        
        # Step 2: Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Step 3: Encode categorical variables
        df_processed = self._encode_categorical_variables(df_processed)
        
        # Step 4: Create interaction features
        df_processed = self._create_interaction_features(df_processed)
        
        # Step 5: Prepare features and target
        # Remove non-feature columns
        exclude_cols = ['id', target_col, 'age_group', 'bmi_category', 'glucose_risk']
        feature_cols = [col for col in df_processed.columns if col not in exclude_cols]
        
        X = df_processed[feature_cols]
        y = df_processed[target_col] if target_col in df_processed.columns else None
        
        # Step 6: Handle class imbalance
        if y is not None:
            app_logger.info(f"Original class distribution: {y.value_counts().to_dict()}")
            
            # Apply SMOTE + Tomek Links for balanced sampling
            X_resampled, y_resampled = self.smote_tomek.fit_resample(X, y)
            app_logger.info(f"Resampled class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
            
            # Convert back to DataFrame
            X_resampled = pd.DataFrame(X_resampled, columns=feature_cols)
            y_resampled = pd.Series(y_resampled, name=target_col)
        else:
            X_resampled = X
            y_resampled = y
        
        # Step 7: Scale numerical features
        numerical_cols = X_resampled.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            X_resampled[numerical_cols] = self.scaler.fit_transform(X_resampled[numerical_cols])
        
        # Store feature names and mark as fitted
        self.feature_names = feature_cols
        self.is_fitted = True
        
        app_logger.info(f"Preprocessing completed. Features: {len(feature_cols)}")
        app_logger.info(f"Final dataset shape: {X_resampled.shape}")
        
        return X_resampled, y_resampled
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessor"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        app_logger.info("Transforming new data")
        
        # Create a copy
        df_processed = df.copy()
        
        # Apply same transformations
        df_processed = self._create_age_groups(df_processed)
        df_processed = self._create_bmi_categories(df_processed)
        df_processed = self._create_glucose_risk_levels(df_processed)
        df_processed = self._handle_missing_values(df_processed)
        df_processed = self._encode_categorical_variables(df_processed)
        df_processed = self._create_interaction_features(df_processed)
        
        # Select same features as training
        X = df_processed[self.feature_names]
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            X[numerical_cols] = self.scaler.transform(X[numerical_cols])
        
        return X
    
    def save_preprocessor(self, filepath: str):
        """Save the fitted preprocessor"""
        preprocessor_data = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        joblib.dump(preprocessor_data, filepath)
        app_logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """Load a fitted preprocessor"""
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data['scaler']
        self.label_encoders = preprocessor_data['label_encoders']
        self.feature_names = preprocessor_data['feature_names']
        self.is_fitted = preprocessor_data['is_fitted']
        app_logger.info(f"Preprocessor loaded from {filepath}")


def load_stroke_data(filepath: str) -> pd.DataFrame:
    """Load the stroke prediction dataset"""
    try:
        df = pd.read_csv(filepath)
        app_logger.info(f"Loaded dataset with shape: {df.shape}")
        app_logger.info(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        app_logger.error(f"Error loading data from {filepath}: {e}")
        raise


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Get comprehensive data summary"""
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
    }
    
    # Add target distribution if stroke column exists
    if 'stroke' in df.columns:
        summary['stroke_distribution'] = df['stroke'].value_counts().to_dict()
        summary['stroke_percentage'] = (df['stroke'].sum() / len(df)) * 100
    
    return summary