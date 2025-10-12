"""
Data processing and preprocessing tests
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.data.preprocessor import StrokeDataPreprocessor, load_stroke_data, get_data_summary
from src.data.feature_engineering import FeatureEngineer, analyze_feature_correlations


@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'id': range(n_samples),
        'age': np.random.normal(50, 15, n_samples),
        'gender': np.random.choice(['Male', 'Female', 'Other'], n_samples),
        'hypertension': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'heart_disease': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'ever_married': np.random.choice(['Yes', 'No'], n_samples),
        'work_type': np.random.choice(['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'], n_samples),
        'residence_type': np.random.choice(['Urban', 'Rural'], n_samples),
        'avg_glucose_level': np.random.normal(100, 30, n_samples),
        'bmi': np.random.normal(25, 5, n_samples),
        'smoking_status': np.random.choice(['never smoked', 'formerly smoked', 'smokes', 'Unknown'], n_samples),
        'stroke': np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_data_with_missing():
    """Create sample data with missing values"""
    df = sample_data()
    
    # Add missing values to BMI
    missing_indices = np.random.choice(df.index, size=10, replace=False)
    df.loc[missing_indices, 'bmi'] = np.nan
    
    return df


class TestDataLoading:
    """Test data loading functions"""
    
    def test_load_stroke_data_success(self, tmp_path):
        """Test successful data loading"""
        # Create a temporary CSV file
        sample_data = pd.DataFrame({
            'id': [1, 2, 3],
            'age': [50, 60, 70],
            'gender': ['Male', 'Female', 'Male'],
            'stroke': [0, 1, 0]
        })
        
        csv_path = tmp_path / "test_data.csv"
        sample_data.to_csv(csv_path, index=False)
        
        # Test loading
        df = load_stroke_data(str(csv_path))
        assert len(df) == 3
        assert list(df.columns) == ['id', 'age', 'gender', 'stroke']
    
    def test_load_stroke_data_file_not_found(self):
        """Test data loading with non-existent file"""
        with pytest.raises(FileNotFoundError):
            load_stroke_data("non_existent_file.csv")
    
    def test_get_data_summary(self, sample_data):
        """Test data summary generation"""
        summary = get_data_summary(sample_data)
        
        assert 'shape' in summary
        assert 'columns' in summary
        assert 'dtypes' in summary
        assert 'missing_values' in summary
        assert 'duplicate_rows' in summary
        assert 'memory_usage' in summary
        
        assert summary['shape'] == sample_data.shape
        assert summary['columns'] == list(sample_data.columns)
        assert summary['duplicate_rows'] == sample_data.duplicated().sum()


class TestDataPreprocessor:
    """Test data preprocessing functionality"""
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization"""
        preprocessor = StrokeDataPreprocessor()
        assert preprocessor.scaler is not None
        assert preprocessor.smote_tomek is not None
        assert not preprocessor.is_fitted
    
    def test_fit_transform_success(self, sample_data):
        """Test successful fit and transform"""
        preprocessor = StrokeDataPreprocessor()
        
        # Remove target column for preprocessing
        X = sample_data.drop('stroke', axis=1)
        y = sample_data['stroke']
        
        X_processed, y_processed = preprocessor.fit_transform(sample_data, 'stroke')
        
        assert X_processed.shape[0] == len(y_processed)
        assert preprocessor.is_fitted
        assert preprocessor.feature_names is not None
        assert len(preprocessor.feature_names) > 0
    
    def test_transform_without_fit(self, sample_data):
        """Test transform without fitting"""
        preprocessor = StrokeDataPreprocessor()
        
        with pytest.raises(ValueError):
            preprocessor.transform(sample_data)
    
    def test_handle_missing_values(self, sample_data_with_missing):
        """Test missing value handling"""
        preprocessor = StrokeDataPreprocessor()
        
        # Check that missing values exist
        assert sample_data_with_missing['bmi'].isnull().sum() > 0
        
        # Process data
        X_processed, y_processed = preprocessor.fit_transform(sample_data_with_missing, 'stroke')
        
        # Check that missing values are handled
        assert not X_processed.isnull().any().any()
    
    def test_class_imbalance_handling(self, sample_data):
        """Test class imbalance handling"""
        preprocessor = StrokeDataPreprocessor()
        
        # Check original class distribution
        original_dist = sample_data['stroke'].value_counts()
        
        X_processed, y_processed = preprocessor.fit_transform(sample_data, 'stroke')
        
        # Check that resampling was applied
        processed_dist = pd.Series(y_processed).value_counts()
        
        # The distribution should be more balanced after SMOTE
        assert abs(processed_dist[0] - processed_dist[1]) < abs(original_dist[0] - original_dist[1])
    
    def test_feature_engineering(self, sample_data):
        """Test feature engineering"""
        preprocessor = StrokeDataPreprocessor()
        
        X_processed, y_processed = preprocessor.fit_transform(sample_data, 'stroke')
        
        # Check that derived features are created
        assert len(X_processed.columns) > len(sample_data.columns) - 1  # More features after engineering
        
        # Check for interaction features
        interaction_features = [col for col in X_processed.columns if '_' in col and any(x in col for x in ['age', 'bmi', 'glucose'])]
        assert len(interaction_features) > 0
    
    def test_save_load_preprocessor(self, sample_data, tmp_path):
        """Test saving and loading preprocessor"""
        preprocessor = StrokeDataPreprocessor()
        preprocessor.fit_transform(sample_data, 'stroke')
        
        # Save preprocessor
        save_path = tmp_path / "preprocessor.pkl"
        preprocessor.save_preprocessor(str(save_path))
        assert save_path.exists()
        
        # Load preprocessor
        new_preprocessor = StrokeDataPreprocessor()
        new_preprocessor.load_preprocessor(str(save_path))
        
        assert new_preprocessor.is_fitted
        assert new_preprocessor.feature_names is not None


class TestFeatureEngineer:
    """Test feature engineering functionality"""
    
    def test_feature_engineer_initialization(self):
        """Test feature engineer initialization"""
        engineer = FeatureEngineer()
        assert engineer.poly_features is None
        assert engineer.feature_selector is None
        assert engineer.selected_features is None
    
    def test_create_health_risk_scores(self, sample_data):
        """Test health risk score creation"""
        engineer = FeatureEngineer()
        df_with_scores = engineer.create_health_risk_scores(sample_data)
        
        # Check that risk score columns are created
        assert 'cardiovascular_risk' in df_with_scores.columns
        assert 'metabolic_risk' in df_with_scores.columns
        assert 'lifestyle_risk' in df_with_scores.columns
        assert 'overall_risk_score' in df_with_scores.columns
        
        # Check that scores are reasonable
        assert df_with_scores['cardiovascular_risk'].min() >= 0
        assert df_with_scores['metabolic_risk'].min() >= 0
        assert df_with_scores['lifestyle_risk'].min() >= 0
    
    def test_create_statistical_features(self, sample_data):
        """Test statistical feature creation"""
        engineer = FeatureEngineer()
        df_with_stats = engineer.create_statistical_features(sample_data)
        
        # Check that statistical features are created
        assert 'age_squared' in df_with_stats.columns
        assert 'age_log' in df_with_stats.columns
        assert 'bmi_squared' in df_with_stats.columns
        assert 'bmi_log' in df_with_stats.columns
    
    def test_create_interaction_features(self, sample_data):
        """Test interaction feature creation"""
        engineer = FeatureEngineer()
        df_with_interactions = engineer.create_interaction_features(sample_data)
        
        # Check that interaction features are created
        interaction_features = [col for col in df_with_interactions.columns if '_' in col]
        assert len(interaction_features) > 0
        
        # Check for specific interactions
        assert 'age_hypertension' in df_with_interactions.columns or 'age_bmi' in df_with_interactions.columns
    
    def test_feature_selection(self, sample_data):
        """Test feature selection"""
        engineer = FeatureEngineer()
        
        # Create features first
        df_with_features = engineer.create_all_features(sample_data)
        
        # Select features
        X = df_with_features.select_dtypes(include=[np.number])
        y = sample_data['stroke']
        
        X_selected = engineer.select_features(X, y, method='mutual_info', k=10)
        
        assert X_selected.shape[1] <= 10
        assert engineer.selected_features is not None
        assert len(engineer.selected_features) <= 10
    
    def test_get_feature_importance(self, sample_data):
        """Test feature importance calculation"""
        engineer = FeatureEngineer()
        
        # Create features and select
        df_with_features = engineer.create_all_features(sample_data)
        X = df_with_features.select_dtypes(include=[np.number])
        y = sample_data['stroke']
        
        engineer.select_features(X, y, method='mutual_info', k=10)
        importance = engineer.get_feature_importance()
        
        assert importance is not None
        assert len(importance) > 0


class TestFeatureCorrelationAnalysis:
    """Test feature correlation analysis"""
    
    def test_analyze_feature_correlations(self, sample_data):
        """Test feature correlation analysis"""
        correlations = analyze_feature_correlations(sample_data, 'stroke')
        
        assert 'correlations' in correlations
        assert 'high_correlations' in correlations
        assert 'top_positive' in correlations
        assert 'top_negative' in correlations
        
        # Check that correlations are calculated
        assert len(correlations['correlations']) > 0
    
    def test_analyze_feature_correlations_no_target(self, sample_data):
        """Test correlation analysis without target column"""
        df_no_target = sample_data.drop('stroke', axis=1)
        correlations = analyze_feature_correlations(df_no_target, 'stroke')
        
        # Should return empty dict when target not found
        assert correlations == {}


class TestDataValidation:
    """Test data validation"""
    
    def test_data_types_validation(self, sample_data):
        """Test data type validation"""
        # Check that numerical columns are numeric
        numerical_cols = ['age', 'avg_glucose_level', 'bmi']
        for col in numerical_cols:
            assert pd.api.types.is_numeric_dtype(sample_data[col])
        
        # Check that categorical columns are object type
        categorical_cols = ['gender', 'work_type', 'smoking_status']
        for col in categorical_cols:
            assert pd.api.types.is_object_dtype(sample_data[col])
    
    def test_data_ranges_validation(self, sample_data):
        """Test data range validation"""
        # Check age range
        assert sample_data['age'].min() >= 0
        assert sample_data['age'].max() <= 120
        
        # Check BMI range
        assert sample_data['bmi'].min() >= 10
        assert sample_data['bmi'].max() <= 100
        
        # Check binary variables
        binary_cols = ['hypertension', 'heart_disease', 'stroke']
        for col in binary_cols:
            assert sample_data[col].isin([0, 1]).all()
    
    def test_missing_values_handling(self, sample_data_with_missing):
        """Test missing values handling"""
        # Check that missing values are identified
        missing_summary = sample_data_with_missing.isnull().sum()
        assert missing_summary['bmi'] > 0
        
        # Test preprocessing with missing values
        preprocessor = StrokeDataPreprocessor()
        X_processed, y_processed = preprocessor.fit_transform(sample_data_with_missing, 'stroke')
        
        # Check that missing values are handled
        assert not X_processed.isnull().any().any()


if __name__ == "__main__":
    pytest.main([__file__])
