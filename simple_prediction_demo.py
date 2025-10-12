# 🎯 SIMPLE STROKE PREDICTION DEMO
# This shows how to use your trained model for predictions

import pandas as pd
import joblib
import numpy as np

print("🔮 STROKE PREDICTION DEMO")
print("=" * 30)

# Load the trained model and components
try:
    model = joblib.load('best_stroke_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✅ Model and scaler loaded successfully!")
except:
    print("❌ Please run ml_training_guide.py first to train the model")
    exit()

# Simple prediction function
def predict_stroke_simple(age, hypertension, heart_disease, avg_glucose_level, bmi):
    """
    Simple stroke prediction using only the most important features
    """
    # Create input data (using only top 5 features)
    input_data = np.array([[age, avg_glucose_level, bmi, hypertension, heart_disease]])
    
    # Scale the features
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    probability = model.predict_proba(input_scaled)[0][1]
    prediction = model.predict(input_scaled)[0]
    
    return {
        'stroke_probability': round(probability, 4),
        'stroke_prediction': int(prediction),
        'risk_level': 'HIGH RISK' if probability > 0.5 else 'LOW RISK',
        'confidence': f"{probability*100:.1f}%"
    }

# Test cases
print("\n🧪 TESTING PREDICTION FUNCTION")
print("-" * 40)

# Test Case 1: High Risk Patient
print("👤 Test Case 1: High Risk Patient")
print("Age: 75, Hypertension: Yes, Heart Disease: Yes, Glucose: 200, BMI: 35")
result1 = predict_stroke_simple(75, 1, 1, 200, 35)
print(f"Result: {result1}")

# Test Case 2: Low Risk Patient  
print("\n👤 Test Case 2: Low Risk Patient")
print("Age: 30, Hypertension: No, Heart Disease: No, Glucose: 90, BMI: 22")
result2 = predict_stroke_simple(30, 0, 0, 90, 22)
print(f"Result: {result2}")

# Test Case 3: Medium Risk Patient
print("\n👤 Test Case 3: Medium Risk Patient")
print("Age: 55, Hypertension: Yes, Heart Disease: No, Glucose: 140, BMI: 28")
result3 = predict_stroke_simple(55, 1, 0, 140, 28)
print(f"Result: {result3}")

print("\n📊 INTERPRETATION GUIDE:")
print("-" * 40)
print("• stroke_probability: Probability of stroke (0-1)")
print("• stroke_prediction: 1 = Stroke likely, 0 = Stroke unlikely")
print("• risk_level: HIGH RISK (>50%) or LOW RISK (<50%)")
print("• confidence: Percentage confidence in prediction")

print("\n🎉 PREDICTION DEMO COMPLETE!")
print("=" * 30)
