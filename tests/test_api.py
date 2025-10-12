"""
API endpoint tests for Stroke Prediction System
"""
import pytest
import requests
from fastapi.testclient import TestClient
import pandas as pd
import numpy as np

from src.api.main import app
from src.api.schemas import StrokeInput, BatchPredictionRequest


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


@pytest.fixture
def sample_patient_data():
    """Sample patient data for testing"""
    return {
        "age": 67,
        "gender": "Male",
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked"
    }


@pytest.fixture
def sample_batch_data():
    """Sample batch data for testing"""
    return [
        {
            "age": 67,
            "gender": "Male",
            "hypertension": 0,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "residence_type": "Urban",
            "avg_glucose_level": 228.69,
            "bmi": 36.6,
            "smoking_status": "formerly smoked"
        },
        {
            "age": 45,
            "gender": "Female",
            "hypertension": 1,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Self-employed",
            "residence_type": "Rural",
            "avg_glucose_level": 150.0,
            "bmi": 28.5,
            "smoking_status": "never smoked"
        }
    ]


class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def test_health_check(self, client):
        """Test health check endpoint"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        assert "version" in data
        assert "uptime" in data


class TestRootEndpoint:
    """Test root endpoint"""
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data


class TestPredictionEndpoint:
    """Test prediction endpoints"""
    
    def test_single_prediction_success(self, client, sample_patient_data):
        """Test successful single prediction"""
        # Note: This test will fail if model is not loaded
        # In a real scenario, you'd mock the model or load a test model
        response = client.post("/api/v1/predict", json=sample_patient_data)
        
        # Check if model is available
        if response.status_code == 503:
            pytest.skip("Model not available for testing")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert "risk_level" in data
        assert "confidence" in data
        
        # Validate data types
        assert isinstance(data["prediction"], int)
        assert isinstance(data["probability"], float)
        assert isinstance(data["risk_level"], str)
        assert isinstance(data["confidence"], float)
        
        # Validate ranges
        assert data["prediction"] in [0, 1]
        assert 0 <= data["probability"] <= 1
        assert data["risk_level"] in ["Low", "Medium", "High"]
        assert 0 <= data["confidence"] <= 1
    
    def test_single_prediction_validation_error(self, client):
        """Test prediction with invalid data"""
        invalid_data = {
            "age": -5,  # Invalid age
            "gender": "Invalid",  # Invalid gender
            "hypertension": 2,  # Invalid hypertension value
            # Missing required fields
        }
        
        response = client.post("/api/v1/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_batch_prediction_success(self, client, sample_batch_data):
        """Test successful batch prediction"""
        batch_request = {
            "data": sample_batch_data,
            "include_explanations": False
        }
        
        response = client.post("/api/v1/predict/batch", json=batch_request)
        
        # Check if model is available
        if response.status_code == 503:
            pytest.skip("Model not available for testing")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "predictions" in data
        assert "total_samples" in data
        assert "processing_time" in data
        
        # Validate predictions
        assert len(data["predictions"]) == len(sample_batch_data)
        assert data["total_samples"] == len(sample_batch_data)
        assert isinstance(data["processing_time"], float)
        
        # Validate each prediction
        for prediction in data["predictions"]:
            assert "prediction" in prediction
            assert "probability" in prediction
            assert "risk_level" in prediction
            assert "confidence" in prediction
    
    def test_batch_prediction_validation_error(self, client):
        """Test batch prediction with invalid data"""
        invalid_batch_request = {
            "data": [
                {
                    "age": -5,  # Invalid data
                    # Missing required fields
                }
            ],
            "include_explanations": False
        }
        
        response = client.post("/api/v1/predict/batch", json=invalid_batch_request)
        assert response.status_code == 422  # Validation error


class TestModelInfoEndpoint:
    """Test model information endpoint"""
    
    def test_model_info_success(self, client):
        """Test successful model info retrieval"""
        response = client.get("/api/v1/model/info")
        
        # Check if model is available
        if response.status_code == 503:
            pytest.skip("Model not available for testing")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "model_name" in data
        assert "model_version" in data
        assert "model_type" in data
        assert "training_date" in data
        assert "performance_metrics" in data
        assert "feature_importance" in data
        
        # Validate performance metrics
        metrics = data["performance_metrics"]
        assert "roc_auc" in metrics
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        
        # Validate metric ranges
        for metric, value in metrics.items():
            assert 0 <= value <= 1, f"{metric} should be between 0 and 1"


class TestMetricsEndpoint:
    """Test metrics endpoint"""
    
    def test_metrics_success(self, client):
        """Test successful metrics retrieval"""
        response = client.get("/api/v1/metrics")
        
        # Check if model is available
        if response.status_code == 503:
            pytest.skip("Model not available for testing")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "model_performance" in data
        assert "api_metrics" in data
        
        # Validate model performance metrics
        model_perf = data["model_performance"]
        assert "roc_auc" in model_perf
        assert "accuracy" in model_perf
        assert "precision" in model_perf
        assert "recall" in model_perf
        assert "f1_score" in model_perf
        
        # Validate API metrics
        api_metrics = data["api_metrics"]
        assert "uptime" in api_metrics
        assert "status" in api_metrics


class TestDataValidation:
    """Test data validation"""
    
    def test_stroke_input_validation(self):
        """Test StrokeInput schema validation"""
        # Valid data
        valid_data = {
            "age": 50,
            "gender": "Male",
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Private",
            "residence_type": "Urban",
            "avg_glucose_level": 100.0,
            "bmi": 25.0,
            "smoking_status": "never smoked"
        }
        
        stroke_input = StrokeInput(**valid_data)
        assert stroke_input.age == 50
        assert stroke_input.gender == "Male"
        assert stroke_input.hypertension == 0
    
    def test_stroke_input_invalid_data(self):
        """Test StrokeInput with invalid data"""
        invalid_data = {
            "age": -5,  # Invalid age
            "gender": "Invalid",  # Invalid gender
            "hypertension": 2,  # Invalid hypertension
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Private",
            "residence_type": "Urban",
            "avg_glucose_level": 100.0,
            "bmi": 25.0,
            "smoking_status": "never smoked"
        }
        
        with pytest.raises(Exception):  # Should raise validation error
            StrokeInput(**invalid_data)


class TestErrorHandling:
    """Test error handling"""
    
    def test_invalid_endpoint(self, client):
        """Test invalid endpoint"""
        response = client.get("/api/v1/invalid")
        assert response.status_code == 404
    
    def test_method_not_allowed(self, client):
        """Test method not allowed"""
        response = client.get("/api/v1/predict")
        assert response.status_code == 405  # Method not allowed
    
    def test_malformed_json(self, client):
        """Test malformed JSON"""
        response = client.post(
            "/api/v1/predict",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422


class TestRateLimiting:
    """Test rate limiting"""
    
    def test_rate_limiting(self, client, sample_patient_data):
        """Test rate limiting functionality"""
        # Make multiple requests quickly
        responses = []
        for _ in range(15):  # Exceed rate limit
            response = client.post("/api/v1/predict", json=sample_patient_data)
            responses.append(response.status_code)
        
        # Should have some rate limited responses
        assert 429 in responses or all(status == 503 for status in responses)


if __name__ == "__main__":
    pytest.main([__file__])
