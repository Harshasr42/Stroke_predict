# Stroke prediction · ML demo

An educational Streamlit project for exploring a logistic-regression classifier on a historical dataset. The dashboard supports single-row and CSV examples and shows model metrics. This is not a clinically validated tool. Do not use outputs for care decisions, and use synthetic or de-identified examples rather than uploading identifiable information.

## 🚀 Quick Start

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run integrated_streamlit_app.py
```

## 📊 Repository-reported model metrics

These figures are historical project results, not independent or clinical validation.

- **Accuracy**: 80%
- **ROC-AUC**: 0.90
- **Features**: 10 clinical and demographic variables
- **Training Data**: 5,110 patient records

## 🔧 Technical Details

- **Framework**: Streamlit
- **ML Model**: Logistic Regression
- **Features**: Age, Gender, Hypertension, Heart Disease, BMI, Glucose, etc.
- **Run locally**: Streamlit

## 📁 Project Structure

```
📂 stroke-prediction/
├── 📄 integrated_streamlit_app.py    # Main Streamlit app
├── 📄 production_stroke_model.pkl     # Trained ML model
├── 📄 production_scaler.pkl           # Feature scaler
├── 📄 production_features.pkl         # Feature list
├── 📁 production_encoders/            # Label encoders
├── 📄 requirements.txt                # Dependencies
└── 📄 README.md                      # This file
```

## 🎯 Usage

1. **Single Prediction**: Try a synthetic example in the form
2. **Batch Processing**: Upload a CSV of synthetic or de-identified examples
3. **Analytics**: Explore dataset insights and patterns
4. **Model Info**: View performance metrics and feature importance

## 🏥 Medical Disclaimer

This system is developed for educational and research purposes. 
It should not be used as a substitute for professional medical advice, 
diagnosis, or treatment. Always consult with qualified healthcare 
professionals for medical decisions.

## 📞 Support

For technical support or questions, please contact the development team.
