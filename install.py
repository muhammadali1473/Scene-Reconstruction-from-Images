#!/usr/bin/env python3
"""
Installation script for Scene Image project.
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("Installing Scene Image dependencies...")
    
    # Core requirements
    requirements = [
        "torch>=1.10.0",
        "torchvision>=0.11.0", 
        "opencv-python>=4.5.0",
        "opencv-contrib-python>=4.5.0",
        "numpy>=1.20.0",
        "open3d>=0.15.0",
        "tqdm>=4.60.0",
        "matplotlib>=3.4.0",
        "scipy>=1.7.0",
        "scikit-image>=0.18.0",
        "jupyter>=1.0.0",
        "ipywidgets>=7.6.0",
        "plotly>=5.0.0",
        "pandas>=1.3.0",
        "pillow>=8.3.0",
        "trimesh>=3.9.0",
        "pyrender>=0.1.45",
        "imageio>=2.9.0",
        "imageio-ffmpeg>=0.4.5",
        "scikit-learn>=1.0.0"
    ]
    
    for package in requirements:
        print(f"Installing {package}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False
    
    return True

def create_directories():
    """Create necessary directories."""
    print("\nCreating project directories...")
    
    directories = [
        "data/input_images",
        "data/output", 
        "docs",
        "notebooks"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created {directory}")

def main():
    """Main installation function."""
    print("=" * 50)
    print("Scene Image Installation")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        print("\n❌ Installation failed. Please check your Python environment.")
        return False
    
    # Create directories
    create_directories()
    
    print("\n" + "=" * 50)
    print("✅ Installation completed successfully!")
    print("=" * 50)
    
    print("\nNext steps:")
    print("1. Add your images to data/input_images/")
    print("2. Run: python test_installation.py to verify installation")
    print("3. Run: python src/pipeline.py --input data/input_images --output data/output")
    print("4. Or open notebooks/demo.ipynb for interactive usage")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 