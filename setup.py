#!/usr/bin/env python3
"""
Quick Start Script for Underwater Domain Awareness System
Automated setup and basic testing
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def print_banner():
    """Print project banner"""
    print("=" * 80)
    print("🌊 AI-POWERED UNDERWATER DOMAIN AWARENESS SYSTEM")
    print("   National Level Grand AI Challenge")
    print("=" * 80)

def check_python_version():
    """Check Python version compatibility"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def check_dependencies():
    """Check if key dependencies are available"""
    required_packages = [
        'torch', 'torchvision', 'numpy', 'opencv-python', 
        'librosa', 'matplotlib', 'streamlit', 'pandas'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Not installed")
            missing_packages.append(package)
    
    return missing_packages

def create_directory_structure():
    """Create required directory structure"""
    directories = [
        'data/images/train',
        'data/images/val', 
        'data/images/test',
        'data/audio',
        'data/annotations',
        'checkpoints',
        'logs',
        'results',
        'models'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")

def create_sample_data():
    """Create sample data for testing"""
    try:
        # Add src to path
        sys.path.append('src')
        from data_loader import create_sample_data
        
        sample_coco, sample_audio_labels = create_sample_data()
        
        # Save sample annotations
        with open('data/annotations/sample_coco.json', 'w') as f:
            json.dump(sample_coco, f, indent=2)
        
        sample_audio_labels.to_csv('data/annotations/sample_audio_labels.csv', index=False)
        
        print("✅ Sample data created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error creating sample data: {e}")
        return False

def test_model_imports():
    """Test if models can be imported"""
    try:
        sys.path.append('src')
        
        # Test detection models
        from model_detection import create_detection_model
        print("✅ Detection models import successful")
        
        # Test acoustic models  
        from model_acoustic import create_acoustic_model
        print("✅ Acoustic models import successful")
        
        # Test data loader
        from data_loader import UnderwaterImageDataset, AcousticDataset
        print("✅ Data loaders import successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Model import error: {e}")
        return False

def run_basic_model_test():
    """Run basic model creation test"""
    try:
        sys.path.append('src')
        import torch
        from model_detection import create_detection_model
        from model_acoustic import create_acoustic_model
        
        print("\n🧪 Running basic model tests...")
        
        # Test detection model creation
        print("  Testing Faster R-CNN creation...")
        detection_model = create_detection_model(
            model_type="faster_rcnn",
            num_classes=11,
            pretrained=False
        )
        print("  ✅ Faster R-CNN created successfully")
        
        # Test acoustic model creation
        print("  Testing CNN acoustic model creation...")
        acoustic_model = create_acoustic_model(
            model_type="cnn",
            input_shape=(128, 216),
            num_classes=5
        )
        print("  ✅ CNN acoustic model created successfully")
        
        # Test forward pass
        print("  Testing forward passes...")
        
        # Detection model forward pass
        detection_model.eval()
        with torch.no_grad():
            test_images = [torch.randn(3, 640, 640)]
            det_output = detection_model(test_images)
        print("  ✅ Detection model forward pass successful")
        
        # Acoustic model forward pass
        acoustic_model.eval()
        with torch.no_grad():
            test_spectrogram = torch.randn(1, 1, 128, 216)
            acou_output = acoustic_model(test_spectrogram)
        print("  ✅ Acoustic model forward pass successful")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Model test error: {e}")
        return False

def check_streamlit():
    """Check if Streamlit dashboard can be launched"""
    try:
        import streamlit
        print("✅ Streamlit available - Dashboard ready")
        print("   To launch dashboard: streamlit run src/dashboard.py")
        return True
    except ImportError:
        print("❌ Streamlit not available")
        return False

def print_usage_instructions():
    """Print usage instructions"""
    print("\n" + "=" * 80)
    print("🚀 SYSTEM READY! Quick Start Commands:")
    print("=" * 80)
    
    print("\n📊 Launch Interactive Dashboard:")
    print("   streamlit run src/dashboard.py")
    
    print("\n🎯 Train Object Detection Model:")
    print("   python src/train.py --task detection --config configs/detection_config.yaml")
    
    print("\n🔊 Train Acoustic Model:")
    print("   python src/train.py --task acoustic --config configs/acoustic_config.yaml")
    
    print("\n📈 Evaluate Models:")
    print("   python src/evaluate.py --detection_model path/to/model.pt --acoustic_model path/to/model.pth")
    
    print("\n🎥 Real-time Inference:")
    print("   python src/inference.py --mode detection --detection_model path/to/model.pt")
    print("   python src/inference.py --mode acoustic --acoustic_model path/to/model.pth")
    print("   python src/inference.py --mode integrated --detection_model path/to/det.pt --acoustic_model path/to/acou.pth")
    
    print("\n🧪 Run Tests:")
    print("   python tests/test_system.py")
    
    print("\n📚 Documentation:")
    print("   See README.md for complete documentation")

def main():
    """Main setup function"""
    print_banner()
    
    # System checks
    print("\n🔍 System Checks:")
    if not check_python_version():
        sys.exit(1)
    
    # Check dependencies
    print("\n📦 Checking Dependencies:")
    missing = check_dependencies()
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        install = input("\nInstall missing packages now? (y/n): ").lower().strip()
        if install == 'y':
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        else:
            print("Please install missing packages before continuing.")
            sys.exit(1)
    
    # Create directories
    print("\n📁 Creating Directory Structure:")
    create_directory_structure()
    
    # Create sample data
    print("\n🗂️  Creating Sample Data:")
    create_sample_data()
    
    # Test imports
    print("\n📥 Testing Module Imports:")
    if not test_model_imports():
        print("Please check your installation.")
        sys.exit(1)
    
    # Run basic tests
    if not run_basic_model_test():
        print("Basic model tests failed. Check your installation.")
        sys.exit(1)
    
    # Check Streamlit
    print("\n🌐 Checking Dashboard:")
    check_streamlit()
    
    # Print usage
    print_usage_instructions()
    
    print("\n" + "=" * 80)
    print("✅ SETUP COMPLETE! System is ready for the AI Grand Challenge!")
    print("=" * 80)

if __name__ == "__main__":
    main()