# 📚 MANUAL MODEL TRAINING GUIDE
## Step-by-Step Guide to Train Your Model with Real Data

---

## 🎯 **OVERVIEW**
This guide will teach you how to manually train your stroke prediction model with any real dataset. No coding required - just follow the steps!

---

## 📁 **STEP 1: PREPARE YOUR DATASET**

### **1.1 Where to Put Your Dataset**
```
📂 Your Project Folder Structure:
├── 📁 datathon/
│   ├── 📁 data/
│   │   ├── 📁 raw/           ← PUT YOUR NEW DATASET HERE
│   │   └── 📁 processed/
│   ├── 📁 notebooks/
│   ├── 📁 src/
│   └── 📁 saved_models/
```

### **1.2 Dataset Requirements**
Your dataset should have these columns (or similar):
- ✅ **Patient ID** (optional)
- ✅ **Age** (numeric)
- ✅ **Gender** (Male/Female)
- ✅ **Hypertension** (0/1 or Yes/No)
- ✅ **Heart Disease** (0/1 or Yes/No)
- ✅ **Ever Married** (Yes/No)
- ✅ **Work Type** (Private/Govt_job/Self-employed/etc.)
- ✅ **Residence Type** (Urban/Rural)
- ✅ **Average Glucose Level** (numeric)
- ✅ **BMI** (numeric)
- ✅ **Smoking Status** (smokes/never smoked/formerly smoked)
- ✅ **Stroke** (0/1 or Yes/No) ← **TARGET COLUMN**

### **1.3 Supported File Formats**
- ✅ **CSV files** (.csv) - Recommended
- ✅ **Excel files** (.xlsx, .xls)
- ✅ **Text files** (.txt) with comma separation

---

## 🔧 **STEP 2: DATA PREPARATION**

### **2.1 Check Your Data**
1. **Open your dataset** in Excel or any spreadsheet program
2. **Check the first few rows** - make sure data looks correct
3. **Count missing values** - look for empty cells
4. **Check data types** - numbers should be numbers, text should be text

### **2.2 Handle Missing Values**
**For Numeric Columns (Age, BMI, Glucose):**
- If missing values < 10% → Replace with median
- If missing values > 10% → Consider removing the column

**For Text Columns (Gender, Work Type, etc.):**
- If missing values < 5% → Replace with most common value
- If missing values > 5% → Consider removing the column

### **2.3 Data Cleaning Checklist**
- [ ] Remove duplicate rows
- [ ] Fix spelling errors in text columns
- [ ] Convert Yes/No to 1/0 for binary columns
- [ ] Check for impossible values (negative age, BMI > 100, etc.)
- [ ] Make sure target column (Stroke) has both 0 and 1 values

---

## 🎯 **STEP 3: UNDERSTAND YOUR DATA**

### **3.1 Basic Statistics**
Calculate these for your dataset:
- **Total number of patients**: _______
- **Number of stroke cases**: _______
- **Stroke rate**: (stroke cases / total patients) × 100 = _______%
- **Average age**: _______
- **Most common gender**: _______
- **Most common work type**: _______

### **3.2 Data Quality Check**
- [ ] Do you have at least 1000 patients?
- [ ] Do you have at least 50 stroke cases?
- [ ] Is your stroke rate between 1% and 20%?
- [ ] Are there any obvious errors in the data?

---

## 🤖 **STEP 4: TRAIN YOUR MODEL**

### **4.1 Open Python Environment**
1. **Open Command Prompt** (Windows) or Terminal (Mac/Linux)
2. **Navigate to your project folder**:
   ```bash
   cd C:\Users\Harsha S R\OneDrive\Desktop\datathon
   ```

### **4.2 Install Required Packages**
Run these commands one by one:
```bash
pip install pandas
pip install numpy
pip install scikit-learn
pip install imbalanced-learn
pip install joblib
```

### **4.3 Create Training Script**
Create a new file called `train_my_model.py` and copy this code:

```python
# MANUAL MODEL TRAINING SCRIPT
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib

print("🚀 TRAINING YOUR MODEL WITH REAL DATA")
print("=" * 50)

# STEP 1: Load your dataset
print("\n📊 STEP 1: Loading Your Dataset")
print("-" * 30)

# CHANGE THIS PATH TO YOUR DATASET
file_path = "data/raw/your_dataset.csv"  # ← CHANGE THIS
df = pd.read_csv(file_path)

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📈 Stroke cases: {df['stroke'].sum()} out of {len(df)} ({df['stroke'].mean():.2%})")

# STEP 2: Data preprocessing
print("\n🔧 STEP 2: Data Preprocessing")
print("-" * 30)

# Handle missing values
df['bmi'].fillna(df['bmi'].median(), inplace=True)

# Encode categorical variables
le_gender = LabelEncoder()
le_married = LabelEncoder()
le_work = LabelEncoder()
le_residence = LabelEncoder()
le_smoking = LabelEncoder()

df['gender'] = le_gender.fit_transform(df['gender'])
df['ever_married'] = le_married.fit_transform(df['ever_married'])
df['work_type'] = le_work.fit_transform(df['work_type'])
df['Residence_type'] = le_residence.fit_transform(df['Residence_type'])
df['smoking_status'] = le_smoking.fit_transform(df['smoking_status'])

# Remove ID column if exists
if 'id' in df.columns:
    df = df.drop('id', axis=1)

print("✅ Data preprocessing completed")

# STEP 3: Prepare features and target
print("\n🎯 STEP 3: Preparing Features")
print("-" * 30)

X = df.drop('stroke', axis=1)
y = df['stroke']

print(f"📊 Features: {list(X.columns)}")
print(f"📊 Target distribution: {y.value_counts().to_dict()}")

# STEP 4: Split data
print("\n✂️ STEP 4: Train-Test Split")
print("-" * 30)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")

# STEP 5: Handle class imbalance
print("\n⚖️ STEP 5: Balancing Classes")
print("-" * 30)

print(f"Before balancing: {y_train.value_counts().to_dict()}")

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"After balancing: {pd.Series(y_train_balanced).value_counts().to_dict()}")

# STEP 6: Scale features
print("\n📏 STEP 6: Feature Scaling")
print("-" * 30)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

print("✅ Features scaled")

# STEP 7: Train models
print("\n🤖 STEP 7: Training Models")
print("-" * 30)

# Train Random Forest
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(X_train_scaled, y_train_balanced)

# Train Logistic Regression
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train_balanced)

print("✅ Models trained")

# STEP 8: Evaluate models
print("\n📊 STEP 8: Model Evaluation")
print("-" * 30)

# Random Forest
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)

# Logistic Regression
lr_pred = lr_model.predict(X_test_scaled)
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

# STEP 9: Detailed evaluation
print(f"\n🔍 STEP 9: Detailed Evaluation")
print("-" * 30)

print("📊 Classification Report:")
print(classification_report(y_test, best_pred))

# STEP 10: Save model
print(f"\n💾 STEP 10: Saving Model")
print("-" * 30)

# Save the best model and scaler
joblib.dump(best_model, 'my_trained_model.pkl')
joblib.dump(scaler, 'my_scaler.pkl')

# Save encoders
joblib.dump(le_gender, 'my_encoders/gender_encoder.pkl')
joblib.dump(le_married, 'my_encoders/married_encoder.pkl')
joblib.dump(le_work, 'my_encoders/work_encoder.pkl')
joblib.dump(le_residence, 'my_encoders/residence_encoder.pkl')
joblib.dump(le_smoking, 'my_encoders/smoking_encoder.pkl')

print("✅ Model saved as 'my_trained_model.pkl'")
print("✅ Scaler saved as 'my_scaler.pkl'")
print("✅ Encoders saved in 'my_encoders/' folder")

print("\n🎉 TRAINING COMPLETE!")
print("=" * 50)
```

### **4.4 Modify the Script**
1. **Change the file path** on line 15 to your dataset location
2. **Save the file** as `train_my_model.py`

### **4.5 Create Encoders Folder**
```bash
mkdir my_encoders
```

### **4.6 Run the Training**
```bash
python train_my_model.py
```

---

## 📊 **STEP 5: UNDERSTAND YOUR RESULTS**

### **5.1 What to Look For**
After training, you'll see:
- **Dataset size**: How many patients you used
- **Stroke rate**: Percentage of stroke cases
- **Model accuracy**: How well your model performs
- **Best algorithm**: Which model worked best

### **5.2 Good Results Mean:**
- ✅ **Accuracy > 70%** - Your model is working
- ✅ **Both models trained** - No errors occurred
- ✅ **Files saved** - Model is ready to use

### **5.3 If You Get Errors:**
- **File not found**: Check your dataset path
- **Missing columns**: Make sure your dataset has all required columns
- **Memory error**: Try with a smaller dataset first

---

## 🔮 **STEP 6: USE YOUR TRAINED MODEL**

### **6.1 Create Prediction Script**
Create a file called `predict_stroke.py`:

```python
# PREDICTION SCRIPT
import joblib
import numpy as np

# Load your trained model
model = joblib.load('my_trained_model.pkl')
scaler = joblib.load('my_scaler.pkl')

# Load encoders
le_gender = joblib.load('my_encoders/gender_encoder.pkl')
le_married = joblib.load('my_encoders/married_encoder.pkl')
le_work = joblib.load('my_encoders/work_encoder.pkl')
le_residence = joblib.load('my_encoders/residence_encoder.pkl')
le_smoking = joblib.load('my_encoders/smoking_encoder.pkl')

def predict_stroke(age, gender, hypertension, heart_disease, ever_married, 
                  work_type, residence_type, avg_glucose_level, bmi, smoking_status):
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
    probability = model.predict_proba(input_scaled)[0][1]
    prediction = model.predict(input_scaled)[0]
    
    return {
        'stroke_probability': round(probability, 4),
        'stroke_prediction': int(prediction),
        'risk_level': 'HIGH RISK' if probability > 0.5 else 'LOW RISK'
    }

# Test with a patient
result = predict_stroke(
    age=65, gender='Male', hypertension=1, heart_disease=1,
    ever_married='Yes', work_type='Private', residence_type='Urban',
    avg_glucose_level=180, bmi=30, smoking_status='smokes'
)

print(f"Stroke Risk: {result['risk_level']}")
print(f"Probability: {result['stroke_probability']}")
```

### **6.2 Test Your Model**
```bash
python predict_stroke.py
```

---

## 📁 **STEP 7: FILE ORGANIZATION**

### **7.1 Your Final Folder Structure**
```
📂 datathon/
├── 📁 data/
│   ├── 📁 raw/
│   │   └── 📄 your_dataset.csv
│   └── 📁 processed/
├── 📁 my_encoders/
│   ├── 📄 gender_encoder.pkl
│   ├── 📄 married_encoder.pkl
│   ├── 📄 work_encoder.pkl
│   ├── 📄 residence_encoder.pkl
│   └── 📄 smoking_encoder.pkl
├── 📄 my_trained_model.pkl
├── 📄 my_scaler.pkl
├── 📄 train_my_model.py
└── 📄 predict_stroke.py
```

---

## 🎯 **STEP 8: TROUBLESHOOTING**

### **8.1 Common Issues**

**❌ "File not found" error:**
- Check your dataset path in the script
- Make sure the file exists in the correct location

**❌ "Column not found" error:**
- Check your dataset column names
- Make sure they match the expected names

**❌ "Memory error":**
- Try with a smaller dataset first
- Close other programs to free up memory

**❌ "Model accuracy is low":**
- Check your data quality
- Make sure you have enough stroke cases
- Try different algorithms

### **8.2 Getting Help**
1. **Check the error message** - it usually tells you what's wrong
2. **Verify your data** - make sure it's clean and complete
3. **Start small** - test with a small dataset first
4. **Check file paths** - make sure all paths are correct

---

## 🎉 **SUCCESS CHECKLIST**

After following this guide, you should have:

- [ ] ✅ **Your dataset** in the `data/raw/` folder
- [ ] ✅ **Trained model** saved as `my_trained_model.pkl`
- [ ] ✅ **Scaler** saved as `my_scaler.pkl`
- [ ] ✅ **Encoders** saved in `my_encoders/` folder
- [ ] ✅ **Training script** that works with your data
- [ ] ✅ **Prediction script** that makes predictions
- [ ] ✅ **Model accuracy** above 70%

---

## 🚀 **NEXT STEPS**

Once your model is trained:

1. **Test with real patients** - Use your prediction script
2. **Improve the model** - Try with more data
3. **Deploy to production** - Use the API scripts
4. **Monitor performance** - Check accuracy regularly
5. **Retrain periodically** - Update with new data

---

## 📞 **NEED HELP?**

If you get stuck:
1. **Check the error message** carefully
2. **Verify your data format** matches requirements
3. **Start with a small test dataset** first
4. **Make sure all file paths are correct**

**Your model is now ready to predict stroke risk in real patients!** 🏥✨
