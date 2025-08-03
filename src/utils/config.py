"""
Configuration management for Scene Image project.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List, Tuple
import logging

@dataclass
class Config:
    """
    Configuration class for Scene Image pipeline.
    """
    
    # Image processing parameters
    image_size: Tuple[int, int] = (640, 480)
    enhance_contrast: bool = True
    reduce_noise: bool = True
    feature_type: str = 'SIFT'
    max_features: int = 2000
    match_ratio: float = 0.7
    
    # Camera pose estimation parameters
    feature_detector: str = 'SIFT'
    min_matches: int = 8
    ransac_threshold: float = 5.0
    bundle_adjustment: bool = True
    
    # Point cloud parameters
    max_points: int = 100000
    outlier_removal: bool = True
    dbscan_eps: float = 0.1
    dbscan_min_samples: int = 5
    
    # Gaussian splatting parameters
    num_gaussians: int = 10000
    learning_rate: float = 0.001
    num_iterations: int = 1000
    render_resolution: Tuple[int, int] = (512, 512)
    
    # Mesh generation parameters
    poisson_depth: int = 8
    ball_radius: float = 0.1
    alpha_value: float = 0.5
    simplify_target: float = 0.5
    repair_mesh: bool = True
    
    # Texture mapping parameters
    texture_resolution: int = 1024
    uv_mapping: bool = True
    seamless_textures: bool = True
    
    # Visualization parameters
    point_size: int = 2
    line_width: int = 1
    figure_size: Tuple[int, int] = (800, 600)
    save_visualizations: bool = True
    
    # Output parameters
    output_format: str = 'obj'
    save_point_cloud: bool = True
    save_mesh: bool = True
    save_textures: bool = True
    
    # Performance parameters
    num_threads: int = 4
    use_gpu: bool = False
    memory_limit: int = 8192  # MB
    
    # Logging parameters
    log_level: str = 'INFO'
    log_file: Optional[str] = None
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with default."""
        return getattr(self, key, default)
    
    def __getitem__(self, key: str) -> Any:
        """Support dictionary-style access."""
        return getattr(self, key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Support dictionary-style assignment."""
        setattr(self, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        for key, value in updates.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def save(self, filepath: str) -> bool:
        """Save configuration to JSON file."""
        try:
            with open(filepath, 'w') as f:
                json.dump(self.to_dict(), f, indent=2)
            return True
        except Exception as e:
            logging.error(f"Failed to save config: {e}")
            return False
    
    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            return cls(**data)
        except Exception as e:
            logging.error(f"Failed to load config: {e}")
            return cls()
    
    @classmethod
    def get_config_for_environment(cls, environment: str = 'default') -> 'Config':
        """Get predefined configuration for different environments."""
        configs = {
            'default': cls(),
            'fast': cls(
                max_features=1000,
                num_gaussians=5000,
                num_iterations=500,
                render_resolution=(256, 256),
                texture_resolution=512
            ),
            'high_quality': cls(
                max_features=5000,
                num_gaussians=20000,
                num_iterations=2000,
                render_resolution=(1024, 1024),
                texture_resolution=2048,
                poisson_depth=10
            ),
            'debug': cls(
                max_features=500,
                num_gaussians=1000,
                num_iterations=100,
                render_resolution=(128, 128),
                log_level='DEBUG'
            )
        }
        
        return configs.get(environment, configs['default'])
    
    def validate(self) -> bool:
        """Validate configuration parameters."""
        errors = []
        
        # Check image size
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            errors.append("Image size must be positive")
        
        # Check feature parameters
        if self.max_features <= 0:
            errors.append("Max features must be positive")
        
        if not 0 < self.match_ratio < 1:
            errors.append("Match ratio must be between 0 and 1")
        
        # Check point cloud parameters
        if self.max_points <= 0:
            errors.append("Max points must be positive")
        
        # Check splatting parameters
        if self.num_gaussians <= 0:
            errors.append("Number of gaussians must be positive")
        
        if self.learning_rate <= 0:
            errors.append("Learning rate must be positive")
        
        if self.num_iterations <= 0:
            errors.append("Number of iterations must be positive")
        
        # Check mesh parameters
        if self.poisson_depth <= 0:
            errors.append("Poisson depth must be positive")
        
        if not 0 < self.simplify_target < 1:
            errors.append("Simplify target must be between 0 and 1")
        
        # Check performance parameters
        if self.num_threads <= 0:
            errors.append("Number of threads must be positive")
        
        if self.memory_limit <= 0:
            errors.append("Memory limit must be positive")
        
        if errors:
            for error in errors:
                logging.error(f"Configuration error: {error}")
            return False
        
        return True
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the configuration."""
        return {
            'image_processing': {
                'image_size': self.image_size,
                'feature_type': self.feature_type,
                'max_features': self.max_features
            },
            'pose_estimation': {
                'feature_detector': self.feature_detector,
                'min_matches': self.min_matches,
                'ransac_threshold': self.ransac_threshold
            },
            'point_cloud': {
                'max_points': self.max_points,
                'outlier_removal': self.outlier_removal
            },
            'gaussian_splatting': {
                'num_gaussians': self.num_gaussians,
                'num_iterations': self.num_iterations,
                'render_resolution': self.render_resolution
            },
            'mesh_generation': {
                'poisson_depth': self.poisson_depth,
                'simplify_target': self.simplify_target,
                'repair_mesh': self.repair_mesh
            },
            'performance': {
                'num_threads': self.num_threads,
                'use_gpu': self.use_gpu,
                'memory_limit': self.memory_limit
            }
        }
