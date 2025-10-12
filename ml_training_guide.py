# 🚀 COMPLETE ML TRAINING GUIDE FOR STROKE PREDICTION
# This script teaches you how to train ML models step by step

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("🔹 STROKE PREDICTION ML TRAINING GUIDE 🔹")
print("=" * 50)

# === STEP 1: Load and Analyze Data ===
print("\n📊 STEP 1: Loading and Analyzing Data")
print("-" * 40)

# Load the original dataset (not the cleaned one that lost stroke cases)
file_path = r"C:\Users\Harsha S R\OneDrive\Desktop\Datathon Data\healthcare-dataset-stroke-data.csv"
df = pd.read_csv(file_path)

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📈 Target distribution:")
print(df['stroke'].value_counts())
print(f"📊 Stroke rate: {df['stroke'].mean():.2%}")

# === STEP 2: Data Preprocessing ===
print("\n🔧 STEP 2: Data Preprocessing")
print("-" * 40)

# Create a copy for processing
df_processed = df.copy()

# Handle missing values in BMI
df_processed['bmi'].fillna(df_processed['bmi'].median(), inplace=True)

# Encode categorical variables
le_gender = LabelEncoder()
le_married = LabelEncoder()
le_work = LabelEncoder()
le_residence = LabelEncoder()
le_smoking = LabelEncoder()

df_processed['gender'] = le_gender.fit_transform(df_processed['gender'])
df_processed['ever_married'] = le_married.fit_transform(df_processed['ever_married'])
df_processed['work_type'] = le_work.fit_transform(df_processed['work_type'])
df_processed['Residence_type'] = le_residence.fit_transform(df_processed['Residence_type'])
df_processed['smoking_status'] = le_smoking.fit_transform(df_processed['smoking_status'])

# Remove ID column
df_processed = df_processed.drop('id', axis=1)

print("✅ Categorical variables encoded")
print("✅ Missing values handled")
print("✅ ID column removed")

# === STEP 3: Feature Selection and Preparation ===
print("\n🎯 STEP 3: Feature Selection")
print("-" * 40)

# Separate features and target
X = df_processed.drop('stroke', axis=1)
y = df_processed['stroke']

print(f"📊 Features: {list(X.columns)}")
print(f"📊 Feature count: {X.shape[1]}")
print(f"📊 Target distribution: {y.value_counts().to_dict()}")

# === STEP 4: Train-Test Split ===
print("\n✂️ STEP 4: Train-Test Split")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")
print(f"📊 Training stroke rate: {y_train.mean():.2%}")
print(f"📊 Test stroke rate: {y_test.mean():.2%}")

# === STEP 5: Handle Class Imbalance ===
print("\n⚖️ STEP 5: Handling Class Imbalance")
print("-" * 40)

# Apply SMOTE to balance the classes
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"📊 Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"📊 After SMOTE: {pd.Series(y_train_balanced).value_counts().to_dict()}")

# === STEP 6: Feature Scaling ===
print("\n📏 STEP 6: Feature Scaling")
print("-" * 40)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled using StandardScaler")

# === STEP 7: Train Multiple Models ===
print("\n🤖 STEP 7: Training Multiple ML Models")
print("-" * 40)

# Define models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(random_state=42, probability=True)
}

# Train and evaluate models
results = {}
for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    # Train model
    model.fit(X_train_scaled, y_train_balanced)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    auc_score = roc_auc_score(y_test, y_pred_proba)
    results[name] = {
        'model': model,
        'auc': auc_score,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    print(f"✅ {name} - AUC Score: {auc_score:.4f}")

# === STEP 8: Model Comparison ===
print("\n📊 STEP 8: Model Comparison")
print("-" * 40)

# Sort models by AUC score
sorted_results = sorted(results.items(), key=lambda x: x[1]['auc'], reverse=True)

print("🏆 Model Performance Ranking:")
for i, (name, result) in enumerate(sorted_results, 1):
    print(f"{i}. {name}: {result['auc']:.4f}")

# Get best model
best_model_name, best_model_result = sorted_results[0]
best_model = best_model_result['model']

print(f"\n🥇 Best Model: {best_model_name}")

# === STEP 9: Detailed Evaluation of Best Model ===
print(f"\n🔍 STEP 9: Detailed Evaluation of {best_model_name}")
print("-" * 40)

y_pred_best = best_model_result['predictions']
y_pred_proba_best = best_model_result['probabilities']

print("📊 Classification Report:")
print(classification_report(y_test, y_pred_best))

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)

# === STEP 10: Feature Importance (for tree-based models) ===
if hasattr(best_model, 'feature_importances_'):
    print(f"\n🎯 STEP 10: Feature Importance for {best_model_name}")
    print("-" * 40)
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("📊 Feature Importance:")
    print(feature_importance)

# === STEP 11: Cross-Validation ===
print(f"\n🔄 STEP 11: Cross-Validation for {best_model_name}")
print("-" * 40)

cv_scores = cross_val_score(best_model, X_train_scaled, y_train_balanced, cv=5, scoring='roc_auc')
print(f"📊 Cross-Validation AUC Scores: {cv_scores}")
print(f"📊 Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# === STEP 12: Save the Model ===
print(f"\n💾 STEP 12: Saving the Best Model")
print("-" * 40)

import joblib

# Save the model and scaler
joblib.dump(best_model, 'best_stroke_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_gender, 'label_encoders/gender_encoder.pkl')
joblib.dump(le_married, 'label_encoders/married_encoder.pkl')
joblib.dump(le_work, 'label_encoders/work_encoder.pkl')
joblib.dump(le_residence, 'label_encoders/residence_encoder.pkl')
joblib.dump(le_smoking, 'label_encoders/smoking_encoder.pkl')

print("✅ Model saved as 'best_stroke_model.pkl'")
print("✅ Scaler saved as 'scaler.pkl'")
print("✅ Label encoders saved in 'label_encoders/' folder")

# === STEP 13: Create Prediction Function ===
print(f"\n🔮 STEP 13: Creating Prediction Function")
print("-" * 40)

def predict_stroke(age, hypertension, heart_disease, ever_married, work_type, 
                   residence_type, avg_glucose_level, bmi, smoking_status, gender):
    """
    Predict stroke probability for a new patient
    """
    # Create input dataframe
    input_data = pd.DataFrame({
        'age': [age],
        'hypertension': [hypertension],
        'heart_disease': [heart_disease],
        'ever_married': [ever_married],
        'work_type': [work_type],
        'Residence_type': [residence_type],
        'avg_glucose_level': [avg_glucose_level],
        'bmi': [bmi],
        'smoking_status': [smoking_status],
        'gender': [gender]
    })
    
    # Encode categorical variables
    input_data['gender'] = le_gender.transform(input_data['gender'])
    input_data['ever_married'] = le_married.transform(input_data['ever_married'])
    input_data['work_type'] = le_work.transform(input_data['work_type'])
    input_data['Residence_type'] = le_residence.transform(input_data['Residence_type'])
    input_data['smoking_status'] = le_smoking.transform(input_data['smoking_status'])
    
    # Scale features
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    probability = best_model.predict_proba(input_scaled)[0][1]
    prediction = best_model.predict(input_scaled)[0]
    
    return {
        'stroke_probability': probability,
        'stroke_prediction': prediction,
        'risk_level': 'High' if probability > 0.5 else 'Low'
    }

# Test the prediction function
print("🧪 Testing prediction function...")
test_prediction = predict_stroke(
    age=65, hypertension=1, heart_disease=1, ever_married='Yes',
    work_type='Private', residence_type='Urban', avg_glucose_level=150,
    bmi=30, smoking_status='smokes', gender='Male'
)

print(f"📊 Test Prediction: {test_prediction}")

print("\n🎉 ML TRAINING COMPLETE!")
print("=" * 50)
print("📚 What you learned:")
print("1. ✅ Data preprocessing and handling missing values")
print("2. ✅ Categorical variable encoding")
print("3. ✅ Train-test split and stratification")
print("4. ✅ Handling class imbalance with SMOTE")
print("5. ✅ Feature scaling")
print("6. ✅ Training multiple ML models")
print("7. ✅ Model evaluation and comparison")
print("8. ✅ Cross-validation")
print("9. ✅ Model saving and loading")
print("10. ✅ Creating prediction functions")
print("\n🚀 Your model is ready for deployment!")
