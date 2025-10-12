"""
Pydantic schemas for API request/response validation
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum


class GenderEnum(str, Enum):
    """Gender enumeration"""
    MALE = "Male"
    FEMALE = "Female"
    OTHER = "Other"


class WorkTypeEnum(str, Enum):
    """Work type enumeration"""
    PRIVATE = "Private"
    SELF_EMPLOYED = "Self-employed"
    GOVT_JOB = "Govt_job"
    CHILDREN = "children"
    NEVER_WORKED = "Never_worked"


class ResidenceTypeEnum(str, Enum):
    """Residence type enumeration"""
    URBAN = "Urban"
    RURAL = "Rural"


class SmokingStatusEnum(str, Enum):
    """Smoking status enumeration"""
    FORMERLY_SMOKED = "formerly smoked"
    SMOKES = "smokes"
    NEVER_SMOKED = "never smoked"
    UNKNOWN = "Unknown"


class StrokeInput(BaseModel):
    """Input schema for stroke prediction"""
    
    # Required fields
    age: float = Field(..., ge=0, le=120, description="Age in years")
    gender: GenderEnum = Field(..., description="Gender")
    hypertension: int = Field(..., ge=0, le=1, description="Hypertension (0=No, 1=Yes)")
    heart_disease: int = Field(..., ge=0, le=1, description="Heart disease (0=No, 1=Yes)")
    ever_married: str = Field(..., description="Ever married (Yes/No)")
    work_type: WorkTypeEnum = Field(..., description="Work type")
    residence_type: ResidenceTypeEnum = Field(..., description="Residence type")
    avg_glucose_level: float = Field(..., ge=0, le=300, description="Average glucose level")
    bmi: float = Field(..., ge=10, le=100, description="Body Mass Index")
    smoking_status: SmokingStatusEnum = Field(..., description="Smoking status")
    
    @validator('ever_married')
    def validate_ever_married(cls, v):
        if v.lower() not in ['yes', 'no']:
            raise ValueError('ever_married must be "Yes" or "No"')
        return v
    
    class Config:
        schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Response schema for stroke prediction"""
    
    prediction: int = Field(..., description="Predicted stroke risk (0=No, 1=Yes)")
    probability: float = Field(..., ge=0, le=1, description="Probability of stroke")
    risk_level: str = Field(..., description="Risk level (Low/Medium/High)")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    explanation: Optional[Dict[str, Any]] = Field(None, description="SHAP explanation")
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": 1,
                "probability": 0.85,
                "risk_level": "High",
                "confidence": 0.92,
                "explanation": {
                    "top_features": [
                        {"feature": "age", "value": 67, "contribution": 0.3},
                        {"feature": "bmi", "value": 36.6, "contribution": 0.25}
                    ]
                }
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions"""
    
    data: List[StrokeInput] = Field(..., description="List of patient data")
    include_explanations: bool = Field(False, description="Include SHAP explanations")
    
    class Config:
        schema_extra = {
            "example": {
                "data": [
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
                    }
                ],
                "include_explanations": False
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions"""
    
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_samples: int = Field(..., description="Total number of samples")
    processing_time: float = Field(..., description="Processing time in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "predictions": [
                    {
                        "prediction": 1,
                        "probability": 0.85,
                        "risk_level": "High",
                        "confidence": 0.92,
                        "explanation": None
                    }
                ],
                "total_samples": 1,
                "processing_time": 0.15
            }
        }


class ModelInfo(BaseModel):
    """Model information schema"""
    
    model_name: str = Field(..., description="Model name")
    model_version: str = Field(..., description="Model version")
    model_type: str = Field(..., description="Model type")
    training_date: str = Field(..., description="Training date")
    performance_metrics: Dict[str, float] = Field(..., description="Model performance metrics")
    feature_importance: List[Dict[str, Any]] = Field(..., description="Feature importance")
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "AutoGluon Ensemble",
                "model_version": "1.0.0",
                "model_type": "TabularPredictor",
                "training_date": "2024-01-15",
                "performance_metrics": {
                    "roc_auc": 0.89,
                    "accuracy": 0.85,
                    "precision": 0.82,
                    "recall": 0.78,
                    "f1_score": 0.80
                },
                "feature_importance": [
                    {"feature": "age", "importance": 0.25},
                    {"feature": "bmi", "importance": 0.20}
                ]
            }
        }


class HealthCheck(BaseModel):
    """Health check response schema"""
    
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")
    uptime: float = Field(..., description="Service uptime in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-15T10:30:00Z",
                "version": "1.0.0",
                "uptime": 3600.5
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema"""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Error details")
    timestamp: str = Field(..., description="Error timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "Validation Error",
                "detail": "Invalid input data",
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }
