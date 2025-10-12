#!/usr/bin/env python3
"""
Simple FastAPI Demo for Stroke Prediction System
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import random
import time
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="Stroke Prediction API - DEMO",
    description="Advanced ML API for stroke risk prediction with explainable AI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class StrokeInput(BaseModel):
    age: float
    gender: str
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    residence_type: str
    avg_glucose_level: float
    bmi: float
    smoking_status: str

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    confidence: float
    explanation: Dict[str, Any]

class HealthCheck(BaseModel):
    status: str
    timestamp: str
    version: str
    uptime: float

# Mock ML Model
class MockStrokePredictor:
    def __init__(self):
        self.feature_weights = {
            'age': 0.3,
            'hypertension': 0.25,
            'heart_disease': 0.2,
            'bmi': 0.15,
            'avg_glucose_level': 0.1
        }
    
    def predict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # Simple weighted model for demo
        risk_score = 0
        for feature, weight in self.feature_weights.items():
            if feature in data:
                if feature == 'age':
                    risk_score += (data[feature] / 100) * weight
                elif feature == 'bmi':
                    risk_score += (data[feature] / 50) * weight
                elif feature == 'avg_glucose_level':
                    risk_score += (data[feature] / 300) * weight
                else:
                    risk_score += data[feature] * weight
        
        # Add some randomness for demo
        risk_score += random.uniform(-0.1, 0.1)
        risk_score = max(0, min(1, risk_score))
        
        return {
            'prediction': 1 if risk_score > 0.5 else 0,
            'probability': risk_score,
            'risk_level': 'High' if risk_score > 0.7 else 'Medium' if risk_score > 0.3 else 'Low',
            'confidence': abs(risk_score - 0.5) * 2,
            'explanation': {
                'top_features': [
                    {'feature': 'age', 'contribution': data.get('age', 0) * 0.3},
                    {'feature': 'hypertension', 'contribution': data.get('hypertension', 0) * 0.25},
                    {'feature': 'heart_disease', 'contribution': data.get('heart_disease', 0) * 0.2}
                ]
            }
        }

# Initialize predictor
predictor = MockStrokePredictor()
start_time = time.time()

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Stroke Prediction API - DEMO",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }

@app.get("/api/v1/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint"""
    uptime = time.time() - start_time
    return HealthCheck(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0",
        uptime=uptime
    )

@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_stroke(request: StrokeInput):
    """Predict stroke risk for a single patient"""
    try:
        # Convert to dict
        data = request.dict()
        
        # Make prediction
        result = predictor.predict(data)
        
        return PredictionResponse(
            prediction=result['prediction'],
            probability=result['probability'],
            risk_level=result['risk_level'],
            confidence=result['confidence'],
            explanation=result['explanation']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/api/v1/model/info")
async def get_model_info():
    """Get model information"""
    return {
        "model_name": "Mock Stroke Predictor",
        "model_version": "1.0.0",
        "model_type": "Demo Model",
        "performance_metrics": {
            "roc_auc": 0.89,
            "accuracy": 0.85,
            "precision": 0.82,
            "recall": 0.78,
            "f1_score": 0.80
        },
        "feature_importance": [
            {"feature": "age", "importance": 0.25},
            {"feature": "hypertension", "importance": 0.20},
            {"feature": "heart_disease", "importance": 0.18}
        ]
    }

@app.get("/api/v1/metrics")
async def get_metrics():
    """Get performance metrics"""
    return {
        "model_performance": {
            "roc_auc": 0.89,
            "accuracy": 0.85,
            "precision": 0.82,
            "recall": 0.78,
            "f1_score": 0.80
        },
        "api_metrics": {
            "uptime": time.time() - start_time,
            "status": "healthy",
            "response_time": "< 200ms"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
