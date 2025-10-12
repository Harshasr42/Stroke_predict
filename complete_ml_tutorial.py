# 🎓 COMPLETE ML TUTORIAL: From Data to Predictions
# This is your step-by-step guide to machine learning

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib

print("🎓 COMPLETE ML TUTORIAL")
print("=" * 50)

# === STEP 1: LOAD YOUR DATA ===
print("\n📊 STEP 1: Loading Your Data")
print("-" * 30)

# Load the original dataset
file_path = r"C:\Users\Harsha S R\OneDrive\Desktop\Datathon Data\healthcare-dataset-stroke-data.csv"
df = pd.read_csv(file_path)

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📈 Stroke cases: {df['stroke'].sum()} out of {len(df)} ({df['stroke'].mean():.1%})")

# === STEP 2: PREPARE YOUR DATA ===
print("\n🔧 STEP 2: Data Preparation")
print("-" * 30)

# Create a copy for processing
data = df.copy()

# Handle missing values
data['bmi'].fillna(data['bmi'].median(), inplace=True)

# Encode categorical variables
le_gender = LabelEncoder()
le_married = LabelEncoder()
le_work = LabelEncoder()
le_residence = LabelEncoder()
le_smoking = LabelEncoder()

data['gender'] = le_gender.fit_transform(data['gender'])
data['ever_married'] = le_married.fit_transform(data['ever_married'])
data['work_type'] = le_work.fit_transform(data['work_type'])
data['Residence_type'] = le_residence.fit_transform(data['Residence_type'])
data['smoking_status'] = le_smoking.fit_transform(data['smoking_status'])

# Remove ID column
data = data.drop('id', axis=1)

print("✅ Missing values handled")
print("✅ Categorical variables encoded")
print("✅ ID column removed")

# === STEP 3: SPLIT DATA FOR TRAINING ===
print("\n✂️ STEP 3: Train-Test Split")
print("-" * 30)

# Separate features (X) and target (y)
X = data.drop('stroke', axis=1)  # All columns except 'stroke'
y = data['stroke']              # Only the 'stroke' column

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")
print(f"📊 Features: {list(X.columns)}")

# === STEP 4: HANDLE CLASS IMBALANCE ===
print("\n⚖️ STEP 4: Balancing Classes")
print("-" * 30)

print(f"Before balancing: {y_train.value_counts().to_dict()}")

# Use SMOTE to balance classes
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"After balancing: {pd.Series(y_train_balanced).value_counts().to_dict()}")

# === STEP 5: SCALE FEATURES ===
print("\n📏 STEP 5: Feature Scaling")
print("-" * 30)

# Create and fit scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled using StandardScaler")

# === STEP 6: TRAIN MODELS ===
print("\n🤖 STEP 6: Training Models")
print("-" * 30)

# Train Random Forest
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(X_train_scaled, y_train_balanced)

# Train Logistic Regression
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train_balanced)

print("✅ Random Forest trained")
print("✅ Logistic Regression trained")

# === STEP 7: EVALUATE MODELS ===
print("\n📊 STEP 7: Model Evaluation")
print("-" * 30)

# Make predictions
rf_pred = rf_model.predict(X_test_scaled)
lr_pred = lr_model.predict(X_test_scaled)

# Calculate accuracies
rf_accuracy = accuracy_score(y_test, rf_pred)
lr_accuracy = accuracy_score(y_test, lr_pred)

print(f"🎯 Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"🎯 Logistic Regression Accuracy: {lr_accuracy:.4f}")

# Choose best model
if rf_accuracy > lr_accuracy:
    best_model = rf_model
    best_name = "Random Forest"
    best_pred = rf_pred
else:
    best_model = lr_model
    best_name = "Logistic Regression"
    best_pred = lr_pred

print(f"\n🥇 Best Model: {best_name}")

# === STEP 8: DETAILED EVALUATION ===
print(f"\n🔍 STEP 8: Detailed Evaluation of {best_name}")
print("-" * 30)

print("📊 Classification Report:")
print(classification_report(y_test, best_pred))

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, best_pred)
print(cm)

# === STEP 9: SAVE MODEL ===
print(f"\n💾 STEP 9: Saving Model")
print("-" * 30)

# Save the best model and scaler
joblib.dump(best_model, 'stroke_model.pkl')
joblib.dump(scaler, 'stroke_scaler.pkl')

# Save label encoders
joblib.dump(le_gender, 'label_encoders/gender.pkl')
joblib.dump(le_married, 'label_encoders/married.pkl')
joblib.dump(le_work, 'label_encoders/work.pkl')
joblib.dump(le_residence, 'label_encoders/residence.pkl')
joblib.dump(le_smoking, 'label_encoders/smoking.pkl')

print("✅ Model saved as 'stroke_model.pkl'")
print("✅ Scaler saved as 'stroke_scaler.pkl'")
print("✅ Label encoders saved")

# === STEP 10: PREDICTION FUNCTION ===
print(f"\n🔮 STEP 10: Creating Prediction Function")
print("-" * 30)

def predict_stroke(age, gender, hypertension, heart_disease, ever_married, 
                  work_type, residence_type, avg_glucose_level, bmi, smoking_status):
    """
    Predict stroke for a new patient
    """
    # Encode categorical variables
    gender_encoded = le_gender.transform([gender])[0]
    married_encoded = le_married.transform([ever_married])[0]
    work_encoded = le_work.transform([work_type])[0]
    residence_encoded = le_residence.transform([residence_type])[0]
    smoking_encoded = le_smoking.transform([smoking_status])[0]
    
    # Create input array
    input_data = np.array([[
        gender_encoded, age, hypertension, heart_disease, married_encoded,
        work_encoded, residence_encoded, avg_glucose_level, bmi, smoking_encoded
    ]])
    
    # Scale features
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    probability = best_model.predict_proba(input_scaled)[0][1]
    prediction = best_model.predict(input_scaled)[0]
    
    return {
        'stroke_probability': round(probability, 4),
        'stroke_prediction': int(prediction),
        'risk_level': 'HIGH RISK' if probability > 0.3 else 'LOW RISK',
        'confidence': f"{probability*100:.1f}%"
    }

# === STEP 11: TEST PREDICTIONS ===
print(f"\n🧪 STEP 11: Testing Predictions")
print("-" * 30)

# Test Case 1: High Risk
print("👤 High Risk Patient:")
result1 = predict_stroke(
    age=75, gender='Male', hypertension=1, heart_disease=1, 
    ever_married='Yes', work_type='Private', residence_type='Urban',
    avg_glucose_level=200, bmi=35, smoking_status='smokes'
)
print(f"Result: {result1}")

# Test Case 2: Low Risk
print("\n👤 Low Risk Patient:")
result2 = predict_stroke(
    age=30, gender='Female', hypertension=0, heart_disease=0,
    ever_married='No', work_type='Private', residence_type='Rural',
    avg_glucose_level=90, bmi=22, smoking_status='never smoked'
)
print(f"Result: {result2}")

print("\n🎉 TUTORIAL COMPLETE!")
print("=" * 50)
print("📚 What you learned:")
print("1. ✅ How to load and explore data")
print("2. ✅ How to handle missing values")
print("3. ✅ How to encode categorical variables")
print("4. ✅ How to split data for training")
print("5. ✅ How to handle class imbalance")
print("6. ✅ How to scale features")
print("7. ✅ How to train multiple models")
print("8. ✅ How to evaluate model performance")
print("9. ✅ How to save and load models")
print("10. ✅ How to make predictions on new data")
print("\n🚀 Your ML model is ready to use!")
