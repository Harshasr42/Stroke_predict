# 🌐 STROKE PREDICTION API
# Production-ready API for stroke prediction

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import List, Optional

# Initialize FastAPI app
app = FastAPI(
    title="Stroke Prediction API",
    description="AI-powered stroke risk assessment for healthcare",
    version="1.0.0"
)

# Load production model and components
try:
    model = joblib.load('production_stroke_model.pkl')
    scaler = joblib.load('production_scaler.pkl')
    features = joblib.load('production_features.pkl')
    
    # Load encoders
    encoders = {}
    encoder_files = [
        'gender', 'ever_married', 'work_type', 'smoking_status'
    ]
    
    for encoder_name in encoder_files:
        try:
            encoders[encoder_name] = joblib.load(f'production_encoders/{encoder_name}_encoder.pkl')
        except:
            print(f"Warning: Could not load {encoder_name}_encoder.pkl")
    
    print("✅ Production model loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Pydantic models for request/response
class PatientData(BaseModel):
    age: int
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
    stroke_probability: float
    stroke_prediction: int
    risk_level: str
    confidence: str
    recommendations: List[str]
    model_info: dict

class HealthCheck(BaseModel):
    status: str
    model_loaded: bool
    version: str

# Health check endpoint
@app.get("/health", response_model=HealthCheck)
async def health_check():
    return HealthCheck(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        version="1.0.0"
    )

# Main prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_stroke(patient: PatientData):
    """
    Predict stroke risk for a patient
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Create risk score
        risk_score = (
            patient.age * 0.1 + 
            patient.hypertension * 10 + 
            patient.heart_disease * 15 + 
            (1 if patient.bmi > 30 else 0) * 5 +
            (1 if patient.avg_glucose_level > 140 else 0) * 8
        )
        
        # Encode categorical variables
        gender_encoded = encoders['gender'].transform([patient.gender])[0]
        married_encoded = encoders['ever_married'].transform([patient.ever_married])[0]
        work_encoded = encoders['work_type'].transform([patient.work_type])[0]
        smoking_encoded = encoders['smoking_status'].transform([patient.smoking_status])[0]
        
        # Create input array
        input_data = np.array([[
            patient.age, patient.hypertension, patient.heart_disease, 
            patient.avg_glucose_level, patient.bmi,
            gender_encoded, married_encoded, work_encoded, smoking_encoded, risk_score
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        probability = model.predict_proba(input_scaled)[0][1]
        prediction = model.predict(input_scaled)[0]
        
        # Determine risk level
        if probability > 0.7:
            risk_level = "VERY HIGH RISK"
        elif probability > 0.5:
            risk_level = "HIGH RISK"
        elif probability > 0.3:
            risk_level = "MODERATE RISK"
        else:
            risk_level = "LOW RISK"
        
        # Generate recommendations
        recommendations = []
        if probability > 0.5:
            recommendations.append("🚨 IMMEDIATE MEDICAL CONSULTATION REQUIRED")
        if patient.age > 65:
            recommendations.append("👴 Regular health checkups recommended for age group")
        if patient.bmi > 30:
            recommendations.append("⚖️ Weight management and diet consultation advised")
        if patient.avg_glucose_level > 140:
            recommendations.append("🍯 Blood sugar monitoring and diabetes management needed")
        if probability > 0.3:
            recommendations.append("💊 Consider preventive medication consultation")
        if not recommendations:
            recommendations.append("✅ Continue regular health monitoring")
        
        return PredictionResponse(
            stroke_probability=round(probability, 4),
            stroke_prediction=int(prediction),
            risk_level=risk_level,
            confidence=f"{probability*100:.1f}%",
            recommendations=recommendations,
            model_info={
                "model_type": "Logistic Regression",
                "features_used": len(features),
                "training_accuracy": "80.04%"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

# Batch prediction endpoint
@app.post("/predict-batch")
async def predict_batch(patients: List[PatientData]):
    """
    Predict stroke risk for multiple patients
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    results = []
    for i, patient in enumerate(patients):
        try:
            prediction = await predict_stroke(patient)
            results.append({
                "patient_id": i,
                "prediction": prediction
            })
        except Exception as e:
            results.append({
                "patient_id": i,
                "error": str(e)
            })
    
    return {"results": results}

# Model info endpoint
@app.get("/model-info")
async def model_info():
    """
    Get information about the trained model
    """
    return {
        "model_type": "Logistic Regression",
        "features": features,
        "feature_count": len(features),
        "training_accuracy": "80.04%",
        "cross_validation_auc": "89.65%",
        "model_version": "1.0.0"
    }

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "Stroke Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict-batch": "/predict-batch",
            "model-info": "/model-info",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Stroke Prediction API...")
    print("📚 API Documentation available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
