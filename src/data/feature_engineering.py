"""
Advanced feature engineering for stroke prediction
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.preprocessing import PolynomialFeatures
from scipy import stats

from ..core.logger import app_logger


class FeatureEngineer:
    """Advanced feature engineering for stroke prediction"""
    
    def __init__(self):
        self.poly_features = None
        self.feature_selector = None
        self.selected_features = None
        self.feature_importance = None
        
    def create_health_risk_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific health risk scores"""
        df = df.copy()
        
        # Cardiovascular Risk Score
        df['cardiovascular_risk'] = (
            df['age'] * 0.1 +
            df['hypertension'] * 2 +
            df['heart_disease'] * 3 +
            df['avg_glucose_level'] * 0.01 +
            df['bmi'] * 0.05
        )
        
        # Metabolic Risk Score
        df['metabolic_risk'] = (
            df['bmi'] * 0.1 +
            df['avg_glucose_level'] * 0.02 +
            (df['age'] > 50).astype(int) * 2
        )
        
        # Lifestyle Risk Score
        lifestyle_risk = 0
        if 'smoking_status_encoded' in df.columns:
            lifestyle_risk += df['smoking_status_encoded'] * 2
        if 'work_type_encoded' in df.columns:
            # Higher risk for sedentary jobs
            lifestyle_risk += (df['work_type_encoded'] == 0).astype(int) * 1
        
        df['lifestyle_risk'] = lifestyle_risk
        
        # Overall Risk Score
        df['overall_risk_score'] = (
            df['cardiovascular_risk'] * 0.4 +
            df['metabolic_risk'] * 0.3 +
            df['lifestyle_risk'] * 0.3
        )
        
        app_logger.info("Created health risk scores")
        return df
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for important variables"""
        df = df.copy()
        
        # Select important numerical features for polynomial expansion
        important_features = ['age', 'bmi', 'avg_glucose_level']
        available_features = [col for col in important_features if col in df.columns]
        
        if len(available_features) > 0:
            poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=True)
            poly_features = poly.fit_transform(df[available_features])
            
            # Create feature names
            feature_names = poly.get_feature_names_out(available_features)
            
            # Add polynomial features to dataframe
            poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
            df = pd.concat([df, poly_df], axis=1)
            
            self.poly_features = poly
            app_logger.info(f"Created {len(feature_names)} polynomial features")
        
        return df
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create statistical features based on distributions"""
        df = df.copy()
        
        # Age-based statistical features
        if 'age' in df.columns:
            df['age_squared'] = df['age'] ** 2
            df['age_log'] = np.log1p(df['age'])
            df['age_sqrt'] = np.sqrt(df['age'])
        
        # BMI-based statistical features
        if 'bmi' in df.columns:
            df['bmi_squared'] = df['bmi'] ** 2
            df['bmi_log'] = np.log1p(df['bmi'])
            df['bmi_sqrt'] = np.sqrt(df['bmi'])
        
        # Glucose-based statistical features
        if 'avg_glucose_level' in df.columns:
            df['glucose_squared'] = df['avg_glucose_level'] ** 2
            df['glucose_log'] = np.log1p(df['avg_glucose_level'])
            df['glucose_sqrt'] = np.sqrt(df['avg_glucose_level'])
        
        app_logger.info("Created statistical features")
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df = df.copy()
        
        # Age interactions
        if 'age' in df.columns:
            if 'hypertension' in df.columns:
                df['age_hypertension'] = df['age'] * df['hypertension']
            if 'heart_disease' in df.columns:
                df['age_heart_disease'] = df['age'] * df['heart_disease']
            if 'bmi' in df.columns:
                df['age_bmi'] = df['age'] * df['bmi']
        
        # Health condition interactions
        if 'hypertension' in df.columns and 'heart_disease' in df.columns:
            df['hypertension_heart_disease'] = df['hypertension'] * df['heart_disease']
        
        # BMI and glucose interaction
        if 'bmi' in df.columns and 'avg_glucose_level' in df.columns:
            df['bmi_glucose'] = df['bmi'] * df['avg_glucose_level']
        
        # Gender-based interactions
        if 'gender' in df.columns:
            gender_encoded = pd.get_dummies(df['gender'], prefix='gender')
            df = pd.concat([df, gender_encoded], axis=1)
            
            # Gender-age interaction
            if 'age' in df.columns:
                for col in gender_encoded.columns:
                    df[f'{col}_age'] = gender_encoded[col] * df['age']
        
        app_logger.info("Created interaction features")
        return df
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features if applicable"""
        df = df.copy()
        
        # Age-based temporal features
        if 'age' in df.columns:
            # Life stage categories
            df['life_stage'] = pd.cut(
                df['age'],
                bins=[0, 18, 30, 45, 60, 75, 100],
                labels=['Child', 'Young Adult', 'Adult', 'Middle Age', 'Senior', 'Elderly']
            )
            
            # Age decade
            df['age_decade'] = (df['age'] // 10) * 10
            
            # Age risk categories
            df['age_risk'] = pd.cut(
                df['age'],
                bins=[0, 30, 50, 70, 100],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
        
        app_logger.info("Created temporal features")
        return df
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, method: str = 'mutual_info', k: int = 20) -> pd.DataFrame:
        """Select most important features using various methods"""
        
        if method == 'mutual_info':
            # Mutual information
            mi_scores = mutual_info_classif(X, y, random_state=42)
            feature_scores = pd.Series(mi_scores, index=X.columns)
            self.feature_importance = feature_scores.sort_values(ascending=False)
            
            # Select top k features
            selected_features = self.feature_importance.head(k).index.tolist()
            
        elif method == 'f_test':
            # F-test
            f_scores, _ = f_classif(X, y)
            feature_scores = pd.Series(f_scores, index=X.columns)
            self.feature_importance = feature_scores.sort_values(ascending=False)
            
            # Select top k features
            selected_features = self.feature_importance.head(k).index.tolist()
            
        elif method == 'selectkbest':
            # SelectKBest
            selector = SelectKBest(score_func=f_classif, k=k)
            X_selected = selector.fit_transform(X, y)
            selected_features = X.columns[selector.get_support()].tolist()
            self.feature_selector = selector
            
        else:
            raise ValueError(f"Unknown feature selection method: {method}")
        
        self.selected_features = selected_features
        X_selected = X[selected_features]
        
        app_logger.info(f"Selected {len(selected_features)} features using {method}")
        app_logger.info(f"Top features: {selected_features[:10]}")
        
        return X_selected
    
    def get_feature_importance(self) -> pd.Series:
        """Get feature importance scores"""
        if self.feature_importance is None:
            app_logger.warning("No feature importance calculated yet")
            return None
        
        return self.feature_importance
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering steps"""
        app_logger.info("Starting comprehensive feature engineering")
        
        # Apply all feature engineering steps
        df = self.create_health_risk_scores(df)
        df = self.create_statistical_features(df)
        df = self.create_interaction_features(df)
        df = self.create_temporal_features(df)
        df = self.create_polynomial_features(df)
        
        app_logger.info(f"Feature engineering completed. Final shape: {df.shape}")
        return df


def analyze_feature_correlations(df: pd.DataFrame, target_col: str = 'stroke') -> Dict[str, Any]:
    """Analyze feature correlations with target"""
    if target_col not in df.columns:
        app_logger.warning(f"Target column '{target_col}' not found")
        return {}
    
    # Calculate correlations with target
    correlations = df.corr()[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    
    # Get highly correlated features
    high_corr = correlations[abs(correlations) > 0.1]
    
    analysis = {
        'correlations': correlations.to_dict(),
        'high_correlations': high_corr.to_dict(),
        'top_positive': correlations.head(5).to_dict(),
        'top_negative': correlations.tail(5).to_dict()
    }
    
    app_logger.info(f"Found {len(high_corr)} features with correlation > 0.1")
    
    return analysis
