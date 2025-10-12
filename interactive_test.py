# 🎮 INTERACTIVE STROKE PREDICTION TESTER
# Test your model with your own patient data

import joblib
import numpy as np

print("🎮 INTERACTIVE STROKE PREDICTION TESTER")
print("=" * 50)
print("Test your trained model with real patient data!")
print("=" * 50)

# Load your trained model
try:
    model = joblib.load('production_stroke_model.pkl')
    scaler = joblib.load('production_scaler.pkl')
    
    # Load encoders
    encoders = {}
    encoder_files = [
        'gender_encoder', 'ever_married_encoder', 'work_type_encoder', 
        'smoking_status_encoder'
    ]
    
    for encoder_name in encoder_files:
        encoders[encoder_name] = joblib.load(f'production_encoders/{encoder_name}.pkl')
    
    print("✅ Model loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

def predict_stroke(age, gender, hypertension, heart_disease, ever_married, 
                  work_type, residence_type, avg_glucose_level, bmi, smoking_status):
    """Predict stroke risk for a patient"""
    try:
        # Create risk score
        risk_score = (
            age * 0.1 + 
            hypertension * 10 + 
            heart_disease * 15 + 
            (1 if bmi > 30 else 0) * 5 +
            (1 if avg_glucose_level > 140 else 0) * 8
        )
        
        # Encode categorical variables
        gender_encoded = encoders['gender_encoder'].transform([gender])[0]
        married_encoded = encoders['ever_married_encoder'].transform([ever_married])[0]
        work_encoded = encoders['work_type_encoder'].transform([work_type])[0]
        smoking_encoded = encoders['smoking_status_encoder'].transform([smoking_status])[0]
        
        # Create input array
        input_data = np.array([[
            age, hypertension, heart_disease, avg_glucose_level, bmi,
            gender_encoded, married_encoded, work_encoded, smoking_encoded, risk_score
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        probability = model.predict_proba(input_scaled)[0][1]
        prediction = model.predict(input_scaled)[0]
        
        # Determine risk level
        if probability > 0.7:
            risk_level = "🚨 VERY HIGH RISK"
        elif probability > 0.5:
            risk_level = "⚠️ HIGH RISK"
        elif probability > 0.3:
            risk_level = "⚡ MODERATE RISK"
        else:
            risk_level = "✅ LOW RISK"
        
        return {
            'stroke_probability': round(probability, 4),
            'stroke_prediction': int(prediction),
            'risk_level': risk_level,
            'confidence': f"{probability*100:.1f}%"
        }
    
    except Exception as e:
        return {'error': str(e)}

# Test with predefined cases
print("\n📋 PREDEFINED TEST CASES:")
print("-" * 30)

test_cases = [
    {
        'name': 'High Risk Elderly',
        'data': (75, 'Male', 1, 1, 'Yes', 'Private', 'Urban', 200, 35, 'smokes')
    },
    {
        'name': 'Low Risk Young',
        'data': (25, 'Female', 0, 0, 'No', 'Private', 'Rural', 90, 22, 'never smoked')
    },
    {
        'name': 'Moderate Risk Middle-aged',
        'data': (55, 'Male', 1, 0, 'Yes', 'Self-employed', 'Urban', 150, 28, 'formerly smoked')
    }
]

for i, test_case in enumerate(test_cases, 1):
    print(f"\n{i}. {test_case['name']}:")
    result = predict_stroke(*test_case['data'])
    if 'error' not in result:
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Probability: {result['stroke_probability']} ({result['confidence']})")
    else:
        print(f"   Error: {result['error']}")

# Interactive testing
print("\n🎯 INTERACTIVE TESTING:")
print("-" * 30)
print("Enter patient data to test (or press Enter to skip):")

try:
    # Get user input
    age = input("\nAge: ")
    if age.strip():
        age = int(age)
        gender = input("Gender (Male/Female): ").strip()
        hypertension = int(input("Hypertension (0/1): "))
        heart_disease = int(input("Heart Disease (0/1): "))
        ever_married = input("Ever Married (Yes/No): ").strip()
        work_type = input("Work Type (Private/Govt_job/Self-employed/children/Never_worked): ").strip()
        residence_type = input("Residence Type (Urban/Rural): ").strip()
        avg_glucose_level = float(input("Average Glucose Level: "))
        bmi = float(input("BMI: "))
        smoking_status = input("Smoking Status (smokes/never smoked/formerly smoked): ").strip()
        
        # Make prediction
        result = predict_stroke(
            age, gender, hypertension, heart_disease, ever_married,
            work_type, residence_type, avg_glucose_level, bmi, smoking_status
        )
        
        if 'error' not in result:
            print(f"\n📊 PREDICTION RESULTS:")
            print(f"   Stroke Probability: {result['stroke_probability']}")
            print(f"   Risk Level: {result['risk_level']}")
            print(f"   Confidence: {result['confidence']}")
            
            # Generate recommendations
            recommendations = []
            if result['stroke_probability'] > 0.5:
                recommendations.append("🚨 IMMEDIATE MEDICAL CONSULTATION REQUIRED")
            if age > 65:
                recommendations.append("👴 Regular health checkups recommended for age group")
            if bmi > 30:
                recommendations.append("⚖️ Weight management and diet consultation advised")
            if avg_glucose_level > 140:
                recommendations.append("🍯 Blood sugar monitoring and diabetes management needed")
            if result['stroke_probability'] > 0.3:
                recommendations.append("💊 Consider preventive medication consultation")
            if not recommendations:
                recommendations.append("✅ Continue regular health monitoring")
            
            print(f"\n📋 RECOMMENDATIONS:")
            for rec in recommendations:
                print(f"   • {rec}")
        else:
            print(f"❌ Error: {result['error']}")
    else:
        print("Skipping interactive test...")

except KeyboardInterrupt:
    print("\n\nExiting...")
except Exception as e:
    print(f"\n❌ Error: {e}")

print("\n🎉 TESTING COMPLETE!")
print("Your model is ready for real-world stroke prediction! 🏥✨")
