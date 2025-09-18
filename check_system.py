#!/usr/bin/env python3
"""
System Health Check for Video Anomaly Detection
Kiểm tra tình trạng hệ thống và dependencies
"""

import sys
import os
import subprocess
from pathlib import Path

def check_python_version():
    """Kiểm tra phiên bản Python"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("   ✅ Python version OK")
        return True
    else:
        print("   ❌ Python 3.8+ required")
        return False

def check_virtual_env():
    """Kiểm tra virtual environment"""
    print("\n🏠 Checking virtual environment...")
    venv_path = Path.home() / "yolo_venv"
    
    if venv_path.exists():
        print(f"   ✅ Virtual environment found: {venv_path}")
        return True
    else:
        print(f"   ❌ Virtual environment not found: {venv_path}")
        return False

def check_dependencies():
    """Kiểm tra các dependencies chính"""
    print("\n📦 Checking dependencies...")
    
    required_packages = [
        'torch',
        'cv2',
        'ultralytics',
        'numpy',
        'fastapi',
        'uvicorn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
                print(f"   ✅ OpenCV {cv2.__version__}")
            elif package == 'torch':
                import torch
                print(f"   ✅ PyTorch {torch.__version__}")
            elif package == 'ultralytics':
                import ultralytics
                print(f"   ✅ Ultralytics")
            elif package == 'numpy':
                import numpy
                print(f"   ✅ NumPy {numpy.__version__}")
            elif package == 'fastapi':
                import fastapi
                print(f"   ✅ FastAPI")
            elif package == 'uvicorn':
                import uvicorn
                print(f"   ✅ Uvicorn")
        except ImportError:
            print(f"   ❌ {package} not found")
            missing_packages.append(package)
    
    return len(missing_packages) == 0

def check_project_structure():
    """Kiểm tra cấu trúc project"""
    print("\n📁 Checking project structure...")
    
    required_files = [
        'src/main.py',
        'src/api/main.py',
        'run_api.py',
        'run_video.py',
        'requirements.txt',
        'HUONG_DAN_SU_DUNG.md'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} missing")
            missing_files.append(file_path)
    
    return len(missing_files) == 0

def check_camera():
    """Kiểm tra camera"""
    print("\n📹 Checking camera access...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            print("   ✅ Camera accessible")
            cap.release()
            return True
        else:
            print("   ⚠️  Camera not accessible (normal if no webcam)")
            return False
    except Exception as e:
        print(f"   ❌ Camera check failed: {e}")
        return False

def check_gpu():
    """Kiểm tra GPU support"""
    print("\n🎮 Checking GPU support...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ CUDA available: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("   ⚠️  CUDA not available (using CPU)")
            return False
    except Exception as e:
        print(f"   ❌ GPU check failed: {e}")
        return False

def run_quick_test():
    """Chạy test nhanh"""
    print("\n🧪 Running quick test...")
    
    try:
        # Add src to path
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        
        from main import VideoAnomalyDetector
        
        # Initialize detector
        detector = VideoAnomalyDetector()
        print("   ✅ VideoAnomalyDetector initialized successfully")
        
        return True
    except Exception as e:
        print(f"   ❌ Quick test failed: {e}")
        return False

def main():
    """Main health check function"""
    print("🎯 Video Anomaly Detection System - Health Check")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Virtual Environment", check_virtual_env),
        ("Dependencies", check_dependencies),
        ("Project Structure", check_project_structure),
        ("Camera Access", check_camera),
        ("GPU Support", check_gpu),
        ("Quick Test", run_quick_test)
    ]
    
    results = {}
    
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"   ❌ {check_name} check failed: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 HEALTH CHECK SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(checks)
    
    for check_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{check_name:20} : {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 System is ready to use!")
        print("\nNext steps:")
        print("1. Run: ./start.sh")
        print("2. Or: python run_api.py")
    elif passed >= total - 2:
        print("⚠️  System mostly ready, minor issues detected")
        print("You can still use the system with limited functionality")
    else:
        print("❌ System has significant issues")
        print("Please check the failed items above")
    
    return passed >= total - 2

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
