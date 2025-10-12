#!/usr/bin/env python3
"""
Complete Stroke Prediction System Startup Script
"""
import os
import sys
import subprocess
import time
from pathlib import Path

def print_banner():
    """Print system banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║        🧠 STROKE PREDICTION SYSTEM - IBM DATATHON           ║
    ║                                                              ║
    ║        Advanced ML-powered stroke risk prediction            ║
    ║        with explainable AI and production-ready API         ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_requirements():
    """Check if requirements are installed"""
    print("🔍 Checking requirements...")
    
    try:
        import pandas
        import numpy
        import sklearn
        import fastapi
        import streamlit
        print("✅ Core dependencies found")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

def setup_directories():
    """Create necessary directories"""
    print("📁 Setting up directories...")
    
    directories = [
        "data/raw",
        "data/processed", 
        "saved_models",
        "logs",
        "notebooks",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   Created: {directory}")
    
    print("✅ Directories created")

def download_data():
    """Download or create sample data"""
    print("📊 Setting up data...")
    
    data_path = Path("data/raw/healthcare-dataset-stroke-data.csv")
    
    if data_path.exists():
        print("✅ Data file already exists")
        return True
    
    try:
        # Try to run the download script
        result = subprocess.run([sys.executable, "scripts/download_data.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Data downloaded/created successfully")
            return True
        else:
            print(f"❌ Error downloading data: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error running download script: {e}")
        return False

def train_model():
    """Train the ML model"""
    print("🤖 Training ML model...")
    
    model_path = Path("saved_models/best_model.pkl")
    
    if model_path.exists():
        print("✅ Model already exists")
        return True
    
    try:
        # Run training script
        result = subprocess.run([sys.executable, "scripts/train_model.py"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Model trained successfully")
            return True
        else:
            print(f"❌ Error training model: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error running training script: {e}")
        return False

def start_services():
    """Start the API and dashboard services"""
    print("🚀 Starting services...")
    
    print("\n" + "="*60)
    print("🎯 SYSTEM READY!")
    print("="*60)
    print("\n📊 Access Points:")
    print("   • API Documentation: http://localhost:8000/docs")
    print("   • Streamlit Dashboard: http://localhost:8501")
    print("   • API Health Check: http://localhost:8000/api/v1/health")
    print("\n🔧 Quick Commands:")
    print("   • Start API: python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000")
    print("   • Start Dashboard: streamlit run src/dashboard/app.py --server.port 8501")
    print("   • Docker: docker-compose up --build")
    print("\n📚 Documentation:")
    print("   • README.md - Complete setup guide")
    print("   • notebooks/ - EDA and analysis notebooks")
    print("   • tests/ - Test suite")
    print("\n" + "="*60)

def main():
    """Main startup function"""
    print_banner()
    
    print("🚀 Initializing Stroke Prediction System...")
    print("="*60)
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Please install requirements first:")
        print("   pip install -r requirements.txt")
        return
    
    # Setup directories
    setup_directories()
    
    # Download data
    if not download_data():
        print("\n⚠️  Data setup failed, but you can continue with sample data")
    
    # Train model
    if not train_model():
        print("\n⚠️  Model training failed, but you can train manually later")
    
    # Start services
    start_services()
    
    print("\n🎉 Setup completed! The system is ready to use.")
    print("\n💡 Next steps:")
    print("   1. Start the API: python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000")
    print("   2. Start the dashboard: streamlit run src/dashboard/app.py --server.port 8501")
    print("   3. Or use Docker: docker-compose up --build")

if __name__ == "__main__":
    main()
