# Scene Image - 3D Scene Reconstruction

A comprehensive 3D scene reconstruction pipeline that processes images to create 3D models using camera pose estimation, Gaussian splatting, and mesh conversion techniques.

## Features

- **Camera Pose Estimation**: Estimate camera positions from image sequences
- **Gaussian Splatting**: Advanced 3D point cloud generation
- **Mesh Conversion**: Convert point clouds to textured 3D meshes
- **Visualization**: Interactive 3D visualization tools
- **Pipeline Integration**: Complete end-to-end processing workflow

## Project Structure

```
Scene_Image/
├── data/
│   ├── input_images/     # Input images for processing
│   └── output/           # Generated 3D models and results
├── docs/
│   ├── setup_guide.md    # Installation and setup instructions
│   └── workflow.md       # Processing workflow documentation
├── notebooks/
│   ├── demo.ipynb        # Interactive demo notebook
│   └── visualization.ipynb # Visualization examples
├── src/
│   ├── camera_pose_estimation/  # Camera pose estimation modules
│   ├── gaussian_splatting/      # Gaussian splatting implementation
│   ├── mesh_conversion/         # Mesh generation and conversion
│   ├── utils/                   # Utility functions
│   ├── pipeline.py              # Main processing pipeline
│   └── requirements.txt         # Python dependencies
└── environment.yml              # Conda environment
```

## Installation

### Option 1: Using Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate scene_image
```

### Option 2: Using pip

```bash
pip install -r src/requirements.txt
```

## Quick Start

1. **Setup Environment**:
   ```bash
   conda env create -f environment.yml
   conda activate scene_image
   ```

2. **Add Images**: Place your input images in `data/input_images/`

3. **Run Demo**: 
   ```bash
   python src/pipeline.py
   ```

4. **Interactive Demo**: Open `notebooks/demo.ipynb` in Jupyter

## Usage

### Command Line Interface

```bash
python src/pipeline.py --input data/input_images/ --output data/output/
```

### Python API

```python
from src.pipeline import SceneReconstructionPipeline

pipeline = SceneReconstructionPipeline()
pipeline.process_images("data/input_images/", "data/output/")
```

### Jupyter Notebook

Open `notebooks/demo.ipynb` for interactive exploration and visualization.

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- 10GB+ free disk space

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Support

For issues and questions, please open an issue on GitHub.
