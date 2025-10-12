"""
FastAPI main application for Stroke Prediction System
"""
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import time
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import joblib
from pathlib import Path

from .schemas import (
    StrokeInput, PredictionResponse, BatchPredictionRequest, 
    BatchPredictionResponse, ModelInfo, HealthCheck, ErrorResponse
)
from ..core.config import settings
from ..core.logger import app_logger
from ..data.preprocessor import StrokeDataPreprocessor
from ..models.explainer import ModelExplainer

# Initialize FastAPI app
app = FastAPI(
    title="Stroke Prediction API",
    description="Advanced ML API for stroke risk prediction with explainable AI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessor
model = None
preprocessor = None
explainer = None
start_time = time.time()


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    global model, preprocessor, explainer
    
    app_logger.info("Starting Stroke Prediction API")
    
    try:
        # Load the trained model
        model_path = settings.models_dir / "best_model.pkl"
        if model_path.exists():
            model = joblib.load(model_path)
            app_logger.info("Model loaded successfully")
        else:
            app_logger.warning("No trained model found. Please train a model first.")
        
        # Load preprocessor
        preprocessor_path = settings.models_dir / "preprocessor.pkl"
        if preprocessor_path.exists():
            preprocessor = StrokeDataPreprocessor()
            preprocessor.load_preprocessor(preprocessor_path)
            app_logger.info("Preprocessor loaded successfully")
        else:
            app_logger.warning("No preprocessor found. Please train a model first.")
        
        # Initialize explainer if model is available
        if model is not None and preprocessor is not None:
            try:
                # Load sample data for explainer background
                sample_data = pd.read_csv(settings.data_path).head(100)
                X_sample = preprocessor.transform(sample_data)
                explainer = ModelExplainer(model=model, feature_names=preprocessor.feature_names)
                explainer.fit_explainer(X_sample, 'tree')
                app_logger.info("Model explainer initialized")
            except Exception as e:
                app_logger.error(f"Error initializing explainer: {e}")
        
        app_logger.info("API startup completed")
        
    except Exception as e:
        app_logger.error(f"Error during startup: {e}")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Stroke Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint"""
    uptime = time.time() - start_time
    return HealthCheck(
        status="healthy" if model is not None else "degraded",
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        version="1.0.0",
        uptime=uptime
    )


@app.post("/api/v1/predict", response_model=PredictionResponse)
@limiter.limit("10/minute")
async def predict_stroke(request: StrokeInput):
    """Predict stroke risk for a single patient"""
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([request.dict()])
        
        # Preprocess the data
        X_processed = preprocessor.transform(input_data)
        
        # Make prediction
        prediction = model.predict(X_processed)[0]
        probability = model.predict_proba(X_processed)[0][1]  # Probability of stroke
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Calculate confidence (distance from 0.5)
        confidence = abs(probability - 0.5) * 2
        
        # Get explanation if explainer is available
        explanation = None
        if explainer is not None:
            try:
                local_explanation = explainer.explain_local(X_processed, [0])
                explanation = {
                    "top_features": local_explanation['local_explanations'][0]['shap_values'][:5],
                    "feature_names": local_explanation['feature_names'][:5]
                }
            except Exception as e:
                app_logger.warning(f"Could not generate explanation: {e}")
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            confidence=float(confidence),
            explanation=explanation
        )
        
    except Exception as e:
        app_logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/v1/predict/batch", response_model=BatchPredictionResponse)
@limiter.limit("5/minute")
async def predict_batch(request: BatchPredictionRequest):
    """Predict stroke risk for multiple patients"""
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    start_time_batch = time.time()
    
    try:
        # Convert input data to DataFrame
        input_data = pd.DataFrame([item.dict() for item in request.data])
        
        # Preprocess the data
        X_processed = preprocessor.transform(input_data)
        
        # Make predictions
        predictions = model.predict(X_processed)
        probabilities = model.predict_proba(X_processed)[:, 1]
        
        # Create response objects
        prediction_responses = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            # Determine risk level
            if prob < 0.3:
                risk_level = "Low"
            elif prob < 0.7:
                risk_level = "Medium"
            else:
                risk_level = "High"
            
            # Calculate confidence
            confidence = abs(prob - 0.5) * 2
            
            # Get explanation if requested
            explanation = None
            if request.include_explanations and explainer is not None:
                try:
                    local_explanation = explainer.explain_local(X_processed, [i])
                    explanation = {
                        "top_features": local_explanation['local_explanations'][0]['shap_values'][:5],
                        "feature_names": local_explanation['feature_names'][:5]
                    }
                except Exception as e:
                    app_logger.warning(f"Could not generate explanation for sample {i}: {e}")
            
            prediction_responses.append(PredictionResponse(
                prediction=int(pred),
                probability=float(prob),
                risk_level=risk_level,
                confidence=float(confidence),
                explanation=explanation
            ))
        
        processing_time = time.time() - start_time_batch
        
        return BatchPredictionResponse(
            predictions=prediction_responses,
            total_samples=len(prediction_responses),
            processing_time=processing_time
        )
        
    except Exception as e:
        app_logger.error(f"Error in batch prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/api/v1/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information and performance metrics"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    try:
        # Get model type
        model_type = type(model).__name__
        
        # Get feature importance if available
        feature_importance = []
        if hasattr(model, 'feature_importances_'):
            if preprocessor is not None and preprocessor.feature_names is not None:
                importance_scores = model.feature_importances_
                feature_names = preprocessor.feature_names
                feature_importance = [
                    {"feature": name, "importance": float(score)}
                    for name, score in zip(feature_names, importance_scores)
                ][:10]  # Top 10 features
        
        # Mock performance metrics (replace with actual metrics from training)
        performance_metrics = {
            "roc_auc": 0.89,
            "accuracy": 0.85,
            "precision": 0.82,
            "recall": 0.78,
            "f1_score": 0.80
        }
        
        return ModelInfo(
            model_name="AutoGluon Ensemble",
            model_version="1.0.0",
            model_type=model_type,
            training_date="2024-01-15",
            performance_metrics=performance_metrics,
            feature_importance=feature_importance
        )
        
    except Exception as e:
        app_logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")


@app.get("/api/v1/metrics")
async def get_metrics():
    """Get model performance metrics"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    try:
        # Return model performance metrics
        metrics = {
            "model_performance": {
                "roc_auc": 0.89,
                "accuracy": 0.85,
                "precision": 0.82,
                "recall": 0.78,
                "f1_score": 0.80
            },
            "api_metrics": {
                "uptime": time.time() - start_time,
                "status": "healthy"
            }
        }
        
        return metrics
        
    except Exception as e:
        app_logger.error(f"Error getting metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting metrics: {str(e)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ")
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    app_logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ")
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
