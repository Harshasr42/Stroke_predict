# 🧪 TEST YOUR STROKE PREDICTION API
# This script tests your API with real patient data

import requests
import json

# API base URL
API_URL = "http://localhost:8000"

def test_api():
    print("🧪 TESTING STROKE PREDICTION API")
    print("=" * 40)
    
    # Test health check
    print("\n1️⃣ Testing Health Check...")
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"✅ Health check: {response.json()}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return
    
    # Test single prediction
    print("\n2️⃣ Testing Single Prediction...")
    
    # High risk patient
    high_risk_patient = {
        "age": 75,
        "gender": "Male",
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "residence_type": "Urban",
        "avg_glucose_level": 200.0,
        "bmi": 35.0,
        "smoking_status": "smokes"
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=high_risk_patient)
        result = response.json()
        print(f"✅ High risk patient prediction:")
        print(f"   Stroke Probability: {result['stroke_probability']}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Confidence: {result['confidence']}")
        print(f"   Recommendations: {result['recommendations']}")
    except Exception as e:
        print(f"❌ Single prediction failed: {e}")
    
    # Low risk patient
    low_risk_patient = {
        "age": 25,
        "gender": "Female",
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "residence_type": "Rural",
        "avg_glucose_level": 90.0,
        "bmi": 22.0,
        "smoking_status": "never smoked"
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=low_risk_patient)
        result = response.json()
        print(f"\n✅ Low risk patient prediction:")
        print(f"   Stroke Probability: {result['stroke_probability']}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Confidence: {result['confidence']}")
        print(f"   Recommendations: {result['recommendations']}")
    except Exception as e:
        print(f"❌ Low risk prediction failed: {e}")
    
    # Test batch prediction
    print("\n3️⃣ Testing Batch Prediction...")
    
    batch_patients = [
        {
            "age": 55,
            "gender": "Male",
            "hypertension": 1,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Self-employed",
            "residence_type": "Urban",
            "avg_glucose_level": 150.0,
            "bmi": 28.0,
            "smoking_status": "formerly smoked"
        },
        {
            "age": 40,
            "gender": "Female",
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Govt_job",
            "residence_type": "Rural",
            "avg_glucose_level": 110.0,
            "bmi": 25.0,
            "smoking_status": "never smoked"
        }
    ]
    
    try:
        response = requests.post(f"{API_URL}/predict-batch", json=batch_patients)
        results = response.json()
        print(f"✅ Batch prediction results:")
        for result in results['results']:
            if 'prediction' in result:
                pred = result['prediction']
                print(f"   Patient {result['patient_id']}: {pred['risk_level']} ({pred['confidence']})")
            else:
                print(f"   Patient {result['patient_id']}: Error - {result['error']}")
    except Exception as e:
        print(f"❌ Batch prediction failed: {e}")
    
    # Test model info
    print("\n4️⃣ Testing Model Info...")
    try:
        response = requests.get(f"{API_URL}/model-info")
        info = response.json()
        print(f"✅ Model info:")
        print(f"   Model Type: {info['model_type']}")
        print(f"   Features: {info['feature_count']}")
        print(f"   Training Accuracy: {info['training_accuracy']}")
    except Exception as e:
        print(f"❌ Model info failed: {e}")
    
    print("\n🎉 API TESTING COMPLETE!")
    print("=" * 40)

if __name__ == "__main__":
    test_api()
