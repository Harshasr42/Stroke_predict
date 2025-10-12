# 🚀 PRODUCTION MODEL TRAINING FOR REAL DATA
# This script trains your model with real data and prepares it for deployment

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("🚀 PRODUCTION MODEL TRAINING")
print("=" * 50)

# === STEP 1: LOAD REAL DATA ===
print("\n📊 STEP 1: Loading Real Healthcare Data")
print("-" * 40)

file_path = r"C:\Users\Harsha S R\OneDrive\Desktop\Datathon Data\healthcare-dataset-stroke-data.csv"
df = pd.read_csv(file_path)

print(f"✅ Real dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📈 Stroke cases: {df['stroke'].sum()} out of {len(df)} ({df['stroke'].mean():.2%})")

# === STEP 2: ADVANCED DATA PREPROCESSING ===
print("\n🔧 STEP 2: Advanced Data Preprocessing")
print("-" * 40)

# Create a copy for processing
data = df.copy()

# Handle missing values intelligently
print("🔍 Analyzing missing values...")
missing_data = data.isnull().sum()
print(missing_data[missing_data > 0])

# Fill BMI with median (more robust than mean for medical data)
data['bmi'].fillna(data['bmi'].median(), inplace=True)

# Create new features for better prediction
print("🎯 Creating advanced features...")

# Age groups
data['age_group'] = pd.cut(data['age'], bins=[0, 30, 50, 70, 100], labels=['Young', 'Middle', 'Senior', 'Elderly'])

# BMI categories
data['bmi_category'] = pd.cut(data['bmi'], bins=[0, 18.5, 25, 30, 100], labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

# Glucose level categories
data['glucose_category'] = pd.cut(data['avg_glucose_level'], bins=[0, 100, 140, 200, 1000], labels=['Normal', 'Pre-diabetes', 'Diabetes', 'Severe'])

# Risk score (simple composite score)
data['risk_score'] = (
    data['age'] * 0.1 + 
    data['hypertension'] * 10 + 
    data['heart_disease'] * 15 + 
    (data['bmi'] > 30).astype(int) * 5 +
    (data['avg_glucose_level'] > 140).astype(int) * 8
)

print("✅ Advanced features created")

# === STEP 3: ENCODE CATEGORICAL VARIABLES ===
print("\n🏷️ STEP 3: Encoding Categorical Variables")
print("-" * 40)

# Create label encoders for all categorical variables
encoders = {}
categorical_columns = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status', 
                       'age_group', 'bmi_category', 'glucose_category']

for col in categorical_columns:
    if col in data.columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        encoders[col] = le
        print(f"✅ {col} encoded")

# Remove ID column
data = data.drop('id', axis=1)

# === STEP 4: FEATURE SELECTION ===
print("\n🎯 STEP 4: Feature Selection")
print("-" * 40)

# Select the most important features
selected_features = [
    'age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi',
    'gender', 'ever_married', 'work_type', 'smoking_status', 'risk_score'
]

# Check which features are available
available_features = [col for col in selected_features if col in data.columns]
print(f"📊 Selected features: {available_features}")

X = data[available_features]
y = data['stroke']

print(f"📊 Final feature count: {X.shape[1]}")
print(f"📊 Target distribution: {y.value_counts().to_dict()}")

# === STEP 5: TRAIN-TEST SPLIT ===
print("\n✂️ STEP 5: Train-Test Split")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")
print(f"📊 Training stroke rate: {y_train.mean():.2%}")

# === STEP 6: HANDLE CLASS IMBALANCE ===
print("\n⚖️ STEP 6: Advanced Class Balancing")
print("-" * 40)

print(f"Before balancing: {y_train.value_counts().to_dict()}")

# Use SMOTE for oversampling
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"After SMOTE: {pd.Series(y_train_balanced).value_counts().to_dict()}")

# === STEP 7: FEATURE SCALING ===
print("\n📏 STEP 7: Feature Scaling")
print("-" * 40)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled using StandardScaler")

# === STEP 8: TRAIN MULTIPLE MODELS WITH HYPERPARAMETER TUNING ===
print("\n🤖 STEP 8: Advanced Model Training")
print("-" * 40)

# Define models with hyperparameter grids
models = {
    'Random Forest': {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
    },
    'Gradient Boosting': {
        'model': GradientBoostingClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5]
        }
    },
    'Logistic Regression': {
        'model': LogisticRegression(random_state=42, max_iter=1000),
        'params': {
            'C': [0.1, 1, 10],
            'penalty': ['l1', 'l2']
        }
    }
}

# Train and tune models
best_models = {}
for name, config in models.items():
    print(f"\n🔄 Training and tuning {name}...")
    
    # Grid search for hyperparameter tuning
    grid_search = GridSearchCV(
        config['model'], config['params'], 
        cv=3, scoring='roc_auc', n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train_balanced)
    
    # Get best model
    best_model = grid_search.best_estimator_
    
    # Make predictions
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    auc_score = roc_auc_score(y_test, y_pred_proba)
    accuracy = (y_pred == y_test).mean()
    
    best_models[name] = {
        'model': best_model,
        'auc': auc_score,
        'accuracy': accuracy,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'best_params': grid_search.best_params_
    }
    
    print(f"✅ {name} - AUC: {auc_score:.4f}, Accuracy: {accuracy:.4f}")
    print(f"   Best params: {grid_search.best_params_}")

# === STEP 9: MODEL COMPARISON ===
print("\n📊 STEP 9: Model Comparison")
print("-" * 40)

# Sort models by AUC score
sorted_models = sorted(best_models.items(), key=lambda x: x[1]['auc'], reverse=True)

print("🏆 Model Performance Ranking:")
for i, (name, result) in enumerate(sorted_models, 1):
    print(f"{i}. {name}: AUC={result['auc']:.4f}, Accuracy={result['accuracy']:.4f}")

# Get best model
best_model_name, best_model_result = sorted_models[0]
best_model = best_model_result['model']

print(f"\n🥇 Best Model: {best_model_name}")

# === STEP 10: DETAILED EVALUATION ===
print(f"\n🔍 STEP 10: Detailed Evaluation of {best_model_name}")
print("-" * 40)

y_pred_best = best_model_result['predictions']
y_pred_proba_best = best_model_result['probabilities']

print("📊 Classification Report:")
print(classification_report(y_test, y_pred_best))

print("\n📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)

# === STEP 11: CROSS-VALIDATION ===
print(f"\n🔄 STEP 11: Cross-Validation for {best_model_name}")
print("-" * 40)

cv_scores = cross_val_score(best_model, X_train_scaled, y_train_balanced, cv=5, scoring='roc_auc')
print(f"📊 Cross-Validation AUC Scores: {cv_scores}")
print(f"📊 Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# === STEP 12: FEATURE IMPORTANCE ===
if hasattr(best_model, 'feature_importances_'):
    print(f"\n🎯 STEP 12: Feature Importance for {best_model_name}")
    print("-" * 40)
    
    feature_importance = pd.DataFrame({
        'feature': available_features,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("📊 Feature Importance:")
    print(feature_importance)

# === STEP 13: SAVE PRODUCTION MODEL ===
print(f"\n💾 STEP 13: Saving Production Model")
print("-" * 40)

# Save the best model and scaler
joblib.dump(best_model, 'production_stroke_model.pkl')
joblib.dump(scaler, 'production_scaler.pkl')

# Save all encoders
for col, encoder in encoders.items():
    joblib.dump(encoder, f'production_encoders/{col}_encoder.pkl')

# Save feature list
joblib.dump(available_features, 'production_features.pkl')

print("✅ Production model saved as 'production_stroke_model.pkl'")
print("✅ Production scaler saved as 'production_scaler.pkl'")
print("✅ Production encoders saved in 'production_encoders/' folder")
print("✅ Feature list saved as 'production_features.pkl'")

# === STEP 14: CREATE PRODUCTION PREDICTION FUNCTION ===
print(f"\n🔮 STEP 14: Creating Production Prediction Function")
print("-" * 40)

def predict_stroke_production(age, gender, hypertension, heart_disease, ever_married, 
                             work_type, residence_type, avg_glucose_level, bmi, smoking_status):
    """
    Production-ready stroke prediction function
    """
    try:
        # Create risk score
        risk_score = age * 0.1 + hypertension * 10 + heart_disease * 15 + (bmi > 30) * 5 + (avg_glucose_level > 140) * 8
        
        # Encode categorical variables
        gender_encoded = encoders['gender'].transform([gender])[0]
        married_encoded = encoders['ever_married'].transform([ever_married])[0]
        work_encoded = encoders['work_type'].transform([work_type])[0]
        smoking_encoded = encoders['smoking_status'].transform([smoking_status])[0]
        
        # Create input array
        input_data = np.array([[
            age, hypertension, heart_disease, avg_glucose_level, bmi,
            gender_encoded, married_encoded, work_encoded, smoking_encoded, risk_score
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        probability = best_model.predict_proba(input_scaled)[0][1]
        prediction = best_model.predict(input_scaled)[0]
        
        # Determine risk level
        if probability > 0.7:
            risk_level = "VERY HIGH RISK"
        elif probability > 0.5:
            risk_level = "HIGH RISK"
        elif probability > 0.3:
            risk_level = "MODERATE RISK"
        else:
            risk_level = "LOW RISK"
        
        return {
            'stroke_probability': round(probability, 4),
            'stroke_prediction': int(prediction),
            'risk_level': risk_level,
            'confidence': f"{probability*100:.1f}%",
            'recommendation': get_recommendation(probability, age, bmi, avg_glucose_level)
        }
    
    except Exception as e:
        return {
            'error': f"Prediction failed: {str(e)}",
            'stroke_probability': 0.0,
            'stroke_prediction': 0,
            'risk_level': 'UNKNOWN',
            'confidence': '0.0%'
        }

def get_recommendation(probability, age, bmi, glucose):
    """Generate medical recommendations based on prediction"""
    recommendations = []
    
    if probability > 0.5:
        recommendations.append("🚨 IMMEDIATE MEDICAL CONSULTATION REQUIRED")
    
    if age > 65:
        recommendations.append("👴 Regular health checkups recommended for age group")
    
    if bmi > 30:
        recommendations.append("⚖️ Weight management and diet consultation advised")
    
    if glucose > 140:
        recommendations.append("🍯 Blood sugar monitoring and diabetes management needed")
    
    if probability > 0.3:
        recommendations.append("💊 Consider preventive medication consultation")
    
    return recommendations if recommendations else ["✅ Continue regular health monitoring"]

# === STEP 15: TEST PRODUCTION PREDICTIONS ===
print(f"\n🧪 STEP 15: Testing Production Predictions")
print("-" * 40)

# Test cases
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

for test_case in test_cases:
    print(f"\n👤 {test_case['name']}:")
    result = predict_stroke_production(*test_case['data'])
    print(f"Result: {result}")

print("\n🎉 PRODUCTION MODEL TRAINING COMPLETE!")
print("=" * 50)
print("📚 Your production model includes:")
print("1. ✅ Advanced feature engineering")
print("2. ✅ Hyperparameter tuning")
print("3. ✅ Multiple algorithm comparison")
print("4. ✅ Cross-validation")
print("5. ✅ Production-ready prediction function")
print("6. ✅ Medical recommendations")
print("7. ✅ Error handling")
print("\n🚀 Your model is ready for real-world deployment!")
