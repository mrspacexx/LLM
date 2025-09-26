#!/usr/bin/env python3
"""
Environment setup and verification script.
Checks if all required packages are installed and working correctly.
"""

import sys
import subprocess
import importlib
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False
    else:
        print("✅ Python version is compatible")
        return True

def check_package(package_name, import_name=None):
    """Check if a package is installed and can be imported."""
    if import_name is None:
        import_name = package_name
    
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {package_name}: {version}")
        return True
    except ImportError:
        print(f"❌ {package_name}: Not installed")
        return False

def check_cuda():
    """Check CUDA availability."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠️ CUDA not available, will use CPU")
            return False
    except ImportError:
        print("❌ PyTorch not installed")
        return False

def install_requirements():
    """Install requirements from requirements.txt."""
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    print("Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def main():
    """Main setup function."""
    print("Foreo LLM Project - Environment Setup")
    print("="*40)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Check if requirements need to be installed
    required_packages = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("sacrebleu", "sacrebleu"),
        ("sentencepiece", "sentencepiece"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("tqdm", "tqdm"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
    ]
    
    missing_packages = []
    for package_name, import_name in required_packages:
        if not check_package(package_name, import_name):
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Installing requirements...")
        if install_requirements():
            print("\nRe-checking packages...")
            for package_name, import_name in required_packages:
                check_package(package_name, import_name)
        else:
            print("❌ Failed to install requirements")
            return
    
    # Check CUDA
    print("\nChecking CUDA availability...")
    check_cuda()
    
    # Test basic functionality
    print("\nTesting basic functionality...")
    try:
        from transformers import MarianMTModel, MarianTokenizer
        print("✅ Transformers library working")
        
        from datasets import load_dataset
        print("✅ Datasets library working")
        
        from peft import LoraConfig
        print("✅ PEFT library working")
        
        from sacrebleu import BLEU
        print("✅ SacreBLEU library working")
        
    except Exception as e:
        print(f"❌ Error testing functionality: {e}")
        return
    
    print("\n" + "="*40)
    print("✅ Environment setup complete!")
    print("You can now run the project scripts.")
    print("="*40)

if __name__ == "__main__":
    main()
