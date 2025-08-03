# Scene Image Setup Guide

This guide will help you set up and run the Scene Image 3D reconstruction pipeline.

## Prerequisites

### System Requirements

- **Operating System**: Windows 10/11, macOS 10.14+, or Ubuntu 18.04+
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB free space
- **GPU**: CUDA-compatible GPU recommended (NVIDIA GTX 1060 or better)

### Software Dependencies

- **Conda** or **Miniconda** (recommended)
- **Git** for version control
- **Visual Studio Code** or similar IDE (optional)

## Installation Methods

### Method 1: Using Conda (Recommended)

1. **Install Miniconda** (if not already installed):
   ```bash
   # Download and install Miniconda from:
   # https://docs.conda.io/en/latest/miniconda.html
   ```

2. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/scene-image.git
   cd scene-image
   ```

3. **Create and activate the environment**:
   ```bash
   conda env create -f environment.yml
   conda activate scene_image
   ```

4. **Verify installation**:
   ```bash
   python -c "import torch; import opencv; import numpy; print('Installation successful!')"
   ```

### Method 2: Using pip

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/scene-image.git
   cd scene-image
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv scene_image_env
   
   # On Windows:
   scene_image_env\Scripts\activate
   
   # On macOS/Linux:
   source scene_image_env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r src/requirements.txt
   ```

4. **Install additional packages**:
   ```bash
   pip install opencv-contrib-python trimesh pyrender imageio imageio-ffmpeg
   ```

### Method 3: Docker (Advanced)

1. **Build Docker image**:
   ```bash
   docker build -t scene-image .
   ```

2. **Run container**:
   ```bash
   docker run -it --gpus all -v $(pwd):/workspace scene-image
   ```

## Configuration

### Basic Configuration

The pipeline uses a configuration system that can be customized for your needs:

```python
from src.utils.config import Config

# Create custom configuration
config = Config()
config.max_images = 50  # Process up to 50 images
config.max_points = 100000  # Limit point cloud size
config.use_gpu = True  # Use GPU acceleration
config.log_level = "INFO"  # Set logging level
```

### Environment-Specific Configurations

```python
from src.utils.config import get_config_for_environment

# Development environment (faster processing, more logging)
dev_config = get_config_for_environment("development")

# Production environment (higher quality, less logging)
prod_config = get_config_for_environment("production")
```

## Quick Start

### 1. Prepare Your Images

1. **Create input directory**:
   ```bash
   mkdir -p data/input_images
   ```

2. **Add your images**:
   - Supported formats: JPG, PNG, BMP, TIFF
   - Recommended: 10-50 images with good overlap
   - Resolution: 1920x1080 or higher
   - Quality: Sharp, well-lit images

3. **Image requirements**:
   - Capture from multiple viewpoints
   - Ensure 60-80% overlap between consecutive images
   - Include texture-rich surfaces
   - Avoid motion blur and poor lighting

### 2. Run the Pipeline

#### Command Line Interface

```bash
# Basic usage
python src/pipeline.py --input data/input_images --output data/output

# With custom configuration
python src/pipeline.py --input data/input_images --output data/output --config my_config.json --verbose
```

#### Python API

```python
from src.pipeline import SceneReconstructionPipeline
from src.utils.config import Config

# Initialize pipeline
config = Config()
pipeline = SceneReconstructionPipeline(config)

# Process images
success = pipeline.process_images("data/input_images", "data/output")

if success:
    print("✅ Reconstruction completed successfully!")
else:
    print("❌ Reconstruction failed!")
```

#### Jupyter Notebook

```python
# Open notebooks/demo.ipynb in Jupyter
jupyter notebook notebooks/demo.ipynb
```

### 3. View Results

After processing, you'll find the following outputs in `data/output/`:

- `point_cloud.ply` - 3D point cloud
- `mesh.obj` - 3D mesh model
- `textured_mesh.obj` - Textured 3D mesh
- `camera_poses.npy` - Camera trajectory
- `point_cloud_visualization.png` - Point cloud visualization
- `mesh_visualization.png` - Mesh visualization
- `camera_trajectory.png` - Camera trajectory plot

## Troubleshooting

### Common Issues

#### 1. CUDA/GPU Issues

**Problem**: CUDA not available or GPU memory errors

**Solutions**:
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Use CPU only
config.use_gpu = False

# Reduce memory usage
config.max_points = 50000
config.max_images = 20
```

#### 2. Memory Issues

**Problem**: Out of memory errors

**Solutions**:
```python
# Reduce processing parameters
config.max_points = 25000
config.max_images = 10
config.texture_resolution = 1024
```

#### 3. No Images Found

**Problem**: Pipeline reports no images found

**Solutions**:
```bash
# Check image formats
ls data/input_images/*.jpg
ls data/input_images/*.png

# Ensure images are readable
python -c "import cv2; img = cv2.imread('data/input_images/your_image.jpg'); print(img is not None)"
```

#### 4. Poor Reconstruction Quality

**Problem**: Low-quality 3D reconstruction

**Solutions**:
- Increase image overlap (80% recommended)
- Use higher resolution images
- Ensure good lighting conditions
- Include more texture-rich surfaces
- Avoid reflective or transparent surfaces

### Performance Optimization

#### For Large Datasets

```python
# Optimize for large datasets
config.max_images = 100
config.max_points = 200000
config.num_threads = 8
config.memory_limit = 16384  # 16GB
```

#### For Real-time Processing

```python
# Optimize for speed
config.max_images = 5
config.max_points = 10000
config.mesh_resolution = 0.02
config.texture_resolution = 512
```

## Advanced Configuration

### Custom Configuration File

Create a JSON configuration file:

```json
{
  "max_images": 50,
  "max_points": 100000,
  "use_gpu": true,
  "feature_detector": "SIFT",
  "max_features": 5000,
  "min_matches": 10,
  "point_cloud_density": 0.01,
  "mesh_resolution": 0.01,
  "texture_resolution": 2048,
  "log_level": "INFO"
}
```

Use the configuration:

```bash
python src/pipeline.py --input data/input_images --output data/output --config my_config.json
```

### Environment Variables

Set environment variables for customization:

```bash
export SCENE_IMAGE_MAX_POINTS=100000
export SCENE_IMAGE_USE_GPU=true
export SCENE_IMAGE_LOG_LEVEL=INFO
```

## Integration

### With Other Tools

#### Blender Integration

```python
# Export for Blender
import bpy
bpy.ops.import_scene.obj(filepath="data/output/mesh.obj")
```

#### Unity Integration

```python
# Export for Unity
mesh.export("data/output/mesh.fbx")
```

#### WebGL Integration

```python
# Export for web viewing
mesh.export("data/output/mesh.gltf")
```

### API Integration

```python
# Use as a library
from src.pipeline import SceneReconstructionPipeline

class MyApplication:
    def __init__(self):
        self.pipeline = SceneReconstructionPipeline()
    
    def process_scene(self, image_paths):
        return self.pipeline.process_images(image_paths, "output/")
```

## Support

### Getting Help

1. **Check the documentation**: Read this guide and the README
2. **Search issues**: Look for similar problems in the GitHub issues
3. **Create an issue**: Report bugs or request features
4. **Join discussions**: Participate in GitHub discussions

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Reporting Bugs

When reporting bugs, please include:

- Operating system and version
- Python version
- Error messages and stack traces
- Sample images (if possible)
- Configuration used

## License

This project is licensed under the MIT License. See the LICENSE file for details.
