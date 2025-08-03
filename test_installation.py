#!/usr/bin/env python3
"""
Test script to verify Scene Image project installation.
"""

import sys
import os
import traceback

def test_imports():
    """Test if all required libraries can be imported."""
    print("Testing library imports...")
    
    # Core libraries
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import torch
        print("✅ PyTorch imported successfully")
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import torchvision
        print("✅ TorchVision imported successfully")
    except ImportError as e:
        print(f"❌ TorchVision import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✅ Matplotlib imported successfully")
    except ImportError as e:
        print(f"❌ Matplotlib import failed: {e}")
        return False
    
    try:
        import plotly.graph_objects as go
        print("✅ Plotly imported successfully")
    except ImportError as e:
        print(f"❌ Plotly import failed: {e}")
        return False
    
    try:
        import trimesh
        print("✅ Trimesh imported successfully")
    except ImportError as e:
        print(f"❌ Trimesh import failed: {e}")
        return False
    
    try:
        import scipy
        print("✅ SciPy imported successfully")
    except ImportError as e:
        print(f"❌ SciPy import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✅ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"❌ Scikit-learn import failed: {e}")
        return False
    
    try:
        import imageio
        print("✅ ImageIO imported successfully")
    except ImportError as e:
        print(f"❌ ImageIO import failed: {e}")
        return False
    
    try:
        import pyrender
        print("✅ PyRender imported successfully")
    except ImportError as e:
        print(f"❌ PyRender import failed: {e}")
        return False
    
    # Note: Open3D is optional for this version
    try:
        import open3d
        print("✅ Open3D imported successfully (optional)")
    except ImportError:
        print("⚠️  Open3D not available (optional dependency)")
    
    return True

def test_project_modules():
    """Test if project modules can be imported."""
    print("\nTesting project module imports...")
    
    # Add src to path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        from utils.config import Config
        print("✅ Config module imported successfully")
    except ImportError as e:
        print(f"❌ Config module import failed: {e}")
        return False
    
    try:
        from utils.image_processing import ImageProcessor
        print("✅ ImageProcessor module imported successfully")
    except ImportError as e:
        print(f"❌ ImageProcessor module import failed: {e}")
        return False
    
    try:
        from utils.visualization import Visualizer
        print("✅ Visualizer module imported successfully")
    except ImportError as e:
        print(f"❌ Visualizer module import failed: {e}")
        return False
    
    try:
        from camera_pose_estimation.jam_estimator import JAMEstimator
        print("✅ JAMEstimator module imported successfully")
    except ImportError as e:
        print(f"❌ JAMEstimator module import failed: {e}")
        return False
    
    try:
        from gaussian_splatting.point_cloud import PointCloudGenerator
        print("✅ PointCloudGenerator module imported successfully")
    except ImportError as e:
        print(f"❌ PointCloudGenerator module import failed: {e}")
        return False
    
    try:
        from mesh_conversion.mesh_generator import MeshGenerator
        print("✅ MeshGenerator module imported successfully")
    except ImportError as e:
        print(f"❌ MeshGenerator module import failed: {e}")
        return False
    
    try:
        from mesh_conversion.texture_mapping import TextureMapper
        print("✅ TextureMapper module imported successfully")
    except ImportError as e:
        print(f"❌ TextureMapper module import failed: {e}")
        return False
    
    try:
        from gaussian_splatting.splatting import GaussianSplatting
        print("✅ GaussianSplatting module imported successfully")
    except ImportError as e:
        print(f"❌ GaussianSplatting module import failed: {e}")
        return False
    
    try:
        from pipeline import SceneReconstructionPipeline
        print("✅ SceneReconstructionPipeline module imported successfully")
    except ImportError as e:
        print(f"❌ SceneReconstructionPipeline module import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality of key components."""
    print("\nTesting basic functionality...")
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        from utils.config import Config
        config = Config()
        print("✅ Config initialization successful")
    except Exception as e:
        print(f"❌ Config initialization failed: {e}")
        return False
    
    try:
        from utils.image_processing import ImageProcessor
        processor = ImageProcessor(config.__dict__)
        print("✅ ImageProcessor initialization successful")
    except Exception as e:
        print(f"❌ ImageProcessor initialization failed: {e}")
        return False
    
    try:
        from utils.visualization import Visualizer
        visualizer = Visualizer(config.__dict__)
        print("✅ Visualizer initialization successful")
    except Exception as e:
        print(f"❌ Visualizer initialization failed: {e}")
        return False
    
    try:
        from gaussian_splatting.point_cloud import PointCloudGenerator
        pc_generator = PointCloudGenerator(config.__dict__)
        print("✅ PointCloudGenerator initialization successful")
    except Exception as e:
        print(f"❌ PointCloudGenerator initialization failed: {e}")
        return False
    
    return True

def create_sample_data():
    """Create sample input data for testing."""
    print("\nCreating sample input data...")
    
    import numpy as np
    import cv2
    
    # Create sample directory structure
    os.makedirs("data/input_images", exist_ok=True)
    os.makedirs("data/output", exist_ok=True)
    
    # Create a sample image
    sample_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.imwrite("data/input_images/sample.jpg", sample_image)
    
    print("✅ Sample data created successfully")
    return True

def main():
    """Main test function."""
    print("=" * 50)
    print("Scene Image Project Installation Test")
    print("=" * 50)
    
    success = True
    
    # Test library imports
    if not test_imports():
        success = False
    
    # Test project modules
    if not test_project_modules():
        success = False
    
    # Test basic functionality
    if not test_basic_functionality():
        success = False
    
    # Create sample data
    if not create_sample_data():
        success = False
    
    print("\n" + "=" * 50)
    if success:
        print("✅ All tests passed! Scene Image project is ready to use.")
        print("\nNext steps:")
        print("1. Place your images in the 'data/input_images' folder")
        print("2. Run: python src/pipeline.py --input data/input_images --output data/output")
        print("3. Or use the Jupyter notebooks in the 'notebooks' folder")
    else:
        print("❌ Some tests failed. Please check the error messages above.")
        print("\nTroubleshooting:")
        print("1. Make sure all dependencies are installed: python install.py")
        print("2. Check if you have the correct Python version (3.8+)")
        print("3. Try reinstalling problematic packages")
    
    print("=" * 50)
    
    return success

if __name__ == "__main__":
    main() 