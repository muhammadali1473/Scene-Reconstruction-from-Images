#!/usr/bin/env python3
"""
Main pipeline for Scene Image 3D reconstruction.
"""

import os
import sys
import logging
import argparse
from typing import List, Dict, Any, Optional
import numpy as np
import cv2

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from utils.config import Config
from utils.image_processing import ImageProcessor
from utils.visualization import Visualizer
from camera_pose_estimation.jam_estimator import JAMEstimator
from gaussian_splatting.point_cloud import PointCloudGenerator
from gaussian_splatting.splatting import GaussianSplatting
from mesh_conversion.mesh_generator import MeshGenerator
from mesh_conversion.texture_mapping import TextureMapper

class SceneReconstructionPipeline:
    """
    Main pipeline for 3D scene reconstruction from images.
    """
    
    def __init__(self, config: Config):
        """Initialize the reconstruction pipeline."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.image_processor = ImageProcessor(config.to_dict())
        self.visualizer = Visualizer(config.to_dict())
        self.pose_estimator = JAMEstimator(config.to_dict())
        self.point_cloud_generator = PointCloudGenerator(config.to_dict())
        self.splatting = GaussianSplatting(config.to_dict())
        self.mesh_generator = MeshGenerator(config.to_dict())
        self.texture_mapper = TextureMapper(config.to_dict())
        
        self.logger.info("Scene reconstruction pipeline initialized")
    
    def process_images(self, input_dir: str, output_dir: str) -> Dict[str, Any]:
        """
        Process images through the complete reconstruction pipeline.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save output results
            
        Returns:
            Dictionary containing all reconstruction results
        """
        self.logger.info(f"Starting reconstruction from {input_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load and preprocess images
        images = self._load_images(input_dir)
        if not images:
            self.logger.error("No images found or loaded")
            return {}
        
        self.logger.info(f"Loaded {len(images)} images")
        
        # Process images
        processed_images = []
        for i, img in enumerate(images):
            processed = self.image_processor.preprocess(img)
            processed_images.append(processed)
            self.logger.info(f"Processed image {i+1}/{len(images)}")
        
        # Estimate camera poses
        camera_poses = self.pose_estimator.estimate_camera_poses(processed_images)
        if not camera_poses:
            self.logger.error("Failed to estimate camera poses")
            return {}
        
        self.logger.info(f"Estimated poses for {len(camera_poses)} cameras")
        
        # Generate point cloud
        point_cloud = self.point_cloud_generator.generate_point_cloud(processed_images, camera_poses)
        if len(point_cloud["points"]) == 0:
            self.logger.error("Failed to generate point cloud")
            return {}
        
        self.logger.info(f"Generated point cloud with {len(point_cloud['points'])} points")
        
        # Generate Gaussian splatting representation
        splat_result = self.splatting.generate_splatting(point_cloud)
        if not splat_result:
            self.logger.error("Failed to generate Gaussian splatting")
            return {}
        
        self.logger.info("Generated Gaussian splatting representation")
        
        # Generate mesh
        mesh = self.mesh_generator.generate_mesh_from_point_cloud(point_cloud)
        if len(mesh["vertices"]) == 0:
            self.logger.error("Failed to generate mesh")
            return {}
        
        self.logger.info(f"Generated mesh with {len(mesh['vertices'])} vertices")
        
        # Apply texture mapping
        textured_mesh = self.texture_mapper.apply_textures(mesh, processed_images, camera_poses)
        if not textured_mesh:
            self.logger.error("Failed to apply texture mapping")
            return {}
        
        self.logger.info("Applied texture mapping")
        
        # Save results
        results = self._save_results(output_dir, {
            'point_cloud': point_cloud,
            'splat_result': splat_result,
            'mesh': textured_mesh,
            'camera_poses': camera_poses,
            'images': processed_images
        })
        
        # Generate visualizations
        self._generate_visualizations(output_dir, results)
        
        self.logger.info("Reconstruction pipeline completed successfully")
        return results
    
    def _load_images(self, input_dir: str) -> List[np.ndarray]:
        """Load images from directory."""
        if not os.path.exists(input_dir):
            self.logger.error(f"Input directory does not exist: {input_dir}")
            return []
        
        # Get image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(input_dir) 
                             if f.lower().endswith(ext)])
        
        if not image_files:
            self.logger.error(f"No image files found in {input_dir}")
            return []
        
        # Sort files for consistent ordering
        image_files.sort()
        
        # Load images
        images = []
        for filename in image_files:
            filepath = os.path.join(input_dir, filename)
            try:
                img = cv2.imread(filepath)
                if img is not None:
                    images.append(img)
                    self.logger.debug(f"Loaded image: {filename}")
                else:
                    self.logger.warning(f"Failed to load image: {filename}")
            except Exception as e:
                self.logger.error(f"Error loading image {filename}: {e}")
        
        return images
    
    def _save_results(self, output_dir: str, results: Dict[str, Any]) -> Dict[str, Any]:
        """Save reconstruction results to files."""
        saved_files = {}
        
        try:
            # Save point cloud
            if results.get('point_cloud'):
                pc_file = os.path.join(output_dir, 'point_cloud.txt')
                if self.point_cloud_generator.save_point_cloud(results['point_cloud'], pc_file):
                    saved_files['point_cloud'] = pc_file
            
            # Save mesh
            if results.get('mesh'):
                mesh_file = os.path.join(output_dir, f'mesh.{self.config.output_format}')
                if self.mesh_generator.save_mesh(results['mesh'], mesh_file):
                    saved_files['mesh'] = mesh_file
            
            # Save camera poses
            if results.get('camera_poses'):
                poses_file = os.path.join(output_dir, 'camera_poses.npy')
                if self.pose_estimator.save_poses(results['camera_poses'], poses_file):
                    saved_files['camera_poses'] = poses_file
            
            # Save splatting result
            if results.get('splat_result'):
                splat_file = os.path.join(output_dir, 'splat_result.npz')
                if self.splatting.save_splatting(results['splat_result'], splat_file):
                    saved_files['splat_result'] = splat_file
            
            self.logger.info(f"Saved {len(saved_files)} result files to {output_dir}")
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
        
        return saved_files
    
    def _generate_visualizations(self, output_dir: str, results: Dict[str, Any]):
        """Generate visualization plots."""
        try:
            # Create visualizations directory
            viz_dir = os.path.join(output_dir, 'visualizations')
            os.makedirs(viz_dir, exist_ok=True)
            
            # Point cloud visualization
            if results.get('point_cloud'):
                pc_viz_file = os.path.join(viz_dir, 'point_cloud.html')
                fig = self.visualizer.visualize_point_cloud(
                    results['point_cloud']['points'],
                    results['point_cloud']['colors'],
                    "Reconstructed Point Cloud"
                )
                self.visualizer.save_visualization(fig, pc_viz_file)
            
            # Mesh visualization
            if results.get('mesh'):
                mesh_viz_file = os.path.join(viz_dir, 'mesh.html')
                fig = self.visualizer.visualize_mesh(
                    results['mesh']['vertices'],
                    results['mesh']['faces'],
                    results['mesh'].get('colors'),
                    "Reconstructed Mesh"
                )
                self.visualizer.save_visualization(fig, mesh_viz_file)
            
            # Camera trajectory visualization
            if results.get('camera_poses'):
                trajectory_viz_file = os.path.join(viz_dir, 'camera_trajectory.html')
                fig = self.visualizer.visualize_camera_trajectory(
                    results['camera_poses'],
                    "Camera Trajectory"
                )
                self.visualizer.save_visualization(fig, trajectory_viz_file)
            
            # Dashboard
            dashboard_file = os.path.join(viz_dir, 'dashboard.html')
            fig = self.visualizer.create_dashboard(
                point_cloud=results.get('point_cloud'),
                mesh=results.get('mesh'),
                camera_poses=results.get('camera_poses'),
                images=results.get('images')
            )
            self.visualizer.save_visualization(fig, dashboard_file)
            
            self.logger.info(f"Generated visualizations in {viz_dir}")
            
        except Exception as e:
            self.logger.error(f"Error generating visualizations: {e}")

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Scene Image 3D Reconstruction Pipeline")
    parser.add_argument("--input", required=True, help="Input directory containing images")
    parser.add_argument("--output", required=True, help="Output directory for results")
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument("--environment", default="default", 
                       choices=["default", "fast", "high_quality", "debug"],
                       help="Configuration environment")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    if args.config:
        config = Config.load(args.config)
    else:
        config = Config.get_config_for_environment(args.environment)
    
    # Validate configuration
    if not config.validate():
        logging.error("Invalid configuration")
        return 1
    
    # Create and run pipeline
    pipeline = SceneReconstructionPipeline(config)
    
    try:
        results = pipeline.process_images(args.input, args.output)
        if results:
            logging.info("Pipeline completed successfully")
            return 0
        else:
            logging.error("Pipeline failed")
            return 1
    except Exception as e:
        logging.error(f"Pipeline error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
