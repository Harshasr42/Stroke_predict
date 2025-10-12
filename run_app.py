# 🚀 RUN YOUR INTEGRATED STROKE PREDICTION APP
# This script starts your Streamlit app with the trained ML model

import subprocess
import sys
import os

def check_model_files():
    """Check if all required model files exist"""
    required_files = [
        'production_stroke_model.pkl',
        'production_scaler.pkl',
        'production_features.pkl'
    ]
    
    required_dirs = [
        'production_encoders'
    ]
    
    missing_files = []
    missing_dirs = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    for dir in required_dirs:
        if not os.path.exists(dir):
            missing_dirs.append(dir)
    
    if missing_files or missing_dirs:
        print("❌ Missing required files/directories:")
        for file in missing_files:
            print(f"   - {file}")
        for dir in missing_dirs:
            print(f"   - {dir}")
        print("\nPlease run the model training first!")
        return False
    
    return True

def install_requirements():
    """Install required packages"""
    packages = [
        'streamlit',
        'pandas',
        'numpy',
        'plotly',
        'scikit-learn',
        'joblib'
    ]
    
    print("📦 Installing required packages...")
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")

def run_streamlit_app():
    """Run the Streamlit app"""
    print("🚀 Starting Streamlit app...")
    print("📱 Your app will open in your default browser")
    print("🔗 URL: http://localhost:8501")
    print("\n" + "="*50)
    
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'integrated_streamlit_app.py',
            '--server.port', '8501',
            '--server.address', 'localhost'
        ])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error running app: {e}")

def main():
    print("🧠 STROKE PREDICTION APP LAUNCHER")
    print("=" * 40)
    
    # Check if model files exist
    if not check_model_files():
        print("\n💡 To train your model, run:")
        print("   python production_model_training.py")
        return
    
    print("✅ All model files found!")
    
    # Install requirements
    install_requirements()
    
    # Run the app
    run_streamlit_app()

if __name__ == "__main__":
    main()
