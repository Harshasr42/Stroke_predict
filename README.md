# 🧠 Stroke Prediction System

AI-powered stroke risk assessment using machine learning for healthcare professionals.

## 🎯 Features

- **🤖 Real-time Predictions**: Instant stroke risk assessment
- **📊 Interactive Dashboard**: Beautiful visualizations and analytics
- **📁 Batch Processing**: Handle multiple patients simultaneously
- **💡 Health Recommendations**: Actionable medical advice
- **🎯 Model Performance**: Built-in analytics and metrics

## 🚀 Quick Start

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run integrated_streamlit_app.py
```

### Deployment
This app is deployed on Streamlit Community Cloud and accessible at:
**https://yourusername-stroke-prediction-app.streamlit.app/**

## 📊 Model Performance

- **Accuracy**: 80%
- **ROC-AUC**: 0.90
- **Features**: 10 clinical and demographic variables
- **Training Data**: 5,110 patient records

## 🔧 Technical Details

- **Framework**: Streamlit
- **ML Model**: Logistic Regression
- **Features**: Age, Gender, Hypertension, Heart Disease, BMI, Glucose, etc.
- **Deployment**: Streamlit Community Cloud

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

1. **Single Prediction**: Enter patient data in the form
2. **Batch Processing**: Upload CSV files with multiple patients
3. **Analytics**: Explore dataset insights and patterns
4. **Model Info**: View performance metrics and feature importance

## 🏥 Medical Disclaimer

This system is developed for educational and research purposes. 
It should not be used as a substitute for professional medical advice, 
diagnosis, or treatment. Always consult with qualified healthcare 
professionals for medical decisions.

## 📞 Support

For technical support or questions, please contact the development team.

---

**Built with ❤️ for healthcare professionals**