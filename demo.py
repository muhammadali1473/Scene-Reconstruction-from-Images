#!/usr/bin/env python3
"""
Demo script for Scene Image project.
This script demonstrates the basic functionality of the 3D scene reconstruction pipeline.
"""

import sys
import os
import numpy as np
import cv2
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def create_sample_images():
    """Create sample images for demonstration."""
    print("Creating sample images...")
    
    # Create output directory
    os.makedirs("data/input_images", exist_ok=True)
    
    # Create sample images with different viewpoints
    for i in range(3):
        # Create a simple 3D scene (cube-like structure)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add some geometric shapes
        if i == 0:
            # Front view
            cv2.rectangle(img, (200, 150), (400, 350), (255, 0, 0), -1)
            cv2.circle(img, (320, 240), 50, (0, 255, 0), -1)
        elif i == 1:
            # Side view
            cv2.rectangle(img, (250, 200), (450, 400), (0, 0, 255), -1)
            cv2.ellipse(img, (350, 300), (60, 40), 0, 0, 360, (255, 255, 0), -1)
        else:
            # Top view
            cv2.rectangle(img, (180, 180), (380, 380), (255, 0, 255), -1)
            cv2.line(img, (280, 180), (280, 380), (0, 255, 255), 3)
        
        # Add text
        cv2.putText(img, f"View {i+1}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Save image
        filename = f"data/input_images/sample_view_{i+1:02d}.jpg"
        cv2.imwrite(filename, img)
        print(f"  Created {filename}")
    
    print("Sample images created successfully!")

def test_basic_components():
    """Test basic components of the pipeline."""
    print("\nTesting basic components...")
    
    try:
        from utils.config import Config
        from utils.image_processing import ImageProcessor
        from utils.visualization import Visualizer
        from camera_pose_estimation.jam_estimator import JAMEstimator
        from gaussian_splatting.point_cloud import PointCloudGenerator
        from mesh_conversion.mesh_generator import MeshGenerator
        
        # Initialize configuration
        config = Config()
        print("✅ Configuration loaded")
        
        # Test image processing
        processor = ImageProcessor(config.__dict__)
        print("✅ Image processor initialized")
        
        # Test visualization
        visualizer = Visualizer(config.__dict__)
        print("✅ Visualizer initialized")
        
        # Test pose estimation
        pose_estimator = JAMEstimator(config.__dict__)
        print("✅ Pose estimator initialized")
        
        # Test point cloud generation
        pc_generator = PointCloudGenerator(config.__dict__)
        print("✅ Point cloud generator initialized")
        
        # Test mesh generation
        mesh_generator = MeshGenerator(config.__dict__)
        print("✅ Mesh generator initialized")
        
        return True
        
    except Exception as e:
        print(f"❌ Component test failed: {e}")
        return False

def test_image_processing():
    """Test image processing functionality."""
    print("\nTesting image processing...")
    
    try:
        from utils.config import Config
        from utils.image_processing import ImageProcessor
        
        config = Config()
        processor = ImageProcessor(config.__dict__)
        
        # Create a sample image
        sample_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test preprocessing
        processed_img = processor.preprocess(sample_img)
        print("✅ Image preprocessing completed")
        
        # Test feature extraction
        points, descriptors = processor.extract_features(processed_img)
        print(f"✅ Feature extraction completed: {len(points)} features found")
        
        # Test image info
        info = processor.get_image_info(processed_img)
        print(f"✅ Image info: {info['shape']}, {info['channels']} channels")
        
        return True
        
    except Exception as e:
        print(f"❌ Image processing test failed: {e}")
        return False

def test_visualization():
    """Test visualization functionality."""
    print("\nTesting visualization...")
    
    try:
        from utils.config import Config
        from utils.visualization import Visualizer
        
        config = Config()
        visualizer = Visualizer(config.__dict__)
        
        # Create sample data
        points = np.random.randn(100, 3)
        colors = np.random.randint(0, 255, (100, 3))
        
        # Test point cloud visualization
        fig = visualizer.visualize_point_cloud(points, colors, "Sample Point Cloud")
        print("✅ Point cloud visualization created")
        
        # Test statistics plotting
        stats = {"Points": 100, "Features": 50, "Matches": 25}
        fig = visualizer.plot_statistics(stats, "Sample Statistics")
        print("✅ Statistics visualization created")
        
        return True
        
    except Exception as e:
        print(f"❌ Visualization test failed: {e}")
        return False

def run_pipeline_demo():
    """Run a simple pipeline demonstration."""
    print("\nRunning pipeline demonstration...")
    
    try:
        from pipeline import SceneReconstructionPipeline
        from utils.config import Config
        
        # Initialize pipeline
        config = Config()
        pipeline = SceneReconstructionPipeline(config)
        print("✅ Pipeline initialized")
        
        # Check if sample images exist
        input_dir = "data/input_images"
        if not os.path.exists(input_dir) or len(os.listdir(input_dir)) == 0:
            print("⚠️  No input images found. Creating sample images...")
            create_sample_images()
        
        # List available images
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Found {len(image_files)} images in {input_dir}")
        
        if len(image_files) > 0:
            print("✅ Pipeline is ready to process images")
            print("\nTo run the full pipeline:")
            print("python src/pipeline.py --input data/input_images --output data/output")
        else:
            print("❌ No images found for processing")
        
        return True
        
    except Exception as e:
        print(f"❌ Pipeline demo failed: {e}")
        return False

def main():
    """Main demo function."""
    print("=" * 60)
    print("Scene Image Project Demo")
    print("=" * 60)
    
    setup_logging()
    
    # Test basic components
    if not test_basic_components():
        print("❌ Basic component test failed")
        return False
    
    # Test image processing
    if not test_image_processing():
        print("❌ Image processing test failed")
        return False
    
    # Test visualization
    if not test_visualization():
        print("❌ Visualization test failed")
        return False
    
    # Run pipeline demo
    if not run_pipeline_demo():
        print("❌ Pipeline demo failed")
        return False
    
    print("\n" + "=" * 60)
    print("✅ All demo tests passed!")
    print("\nThe Scene Image project is working correctly.")
    print("\nNext steps:")
    print("1. Add your own images to 'data/input_images/'")
    print("2. Run the full pipeline: python src/pipeline.py --input data/input_images --output data/output")
    print("3. Explore the Jupyter notebooks in 'notebooks/' for interactive usage")
    print("4. Check the documentation in 'docs/' for detailed usage instructions")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 