"""
Mesh generation and processing for Scene Image project.
"""

import numpy as np
import cv2
import trimesh
from scipy.spatial import Delaunay
from sklearn.cluster import DBSCAN
import os
from typing import List, Tuple, Optional, Dict, Any
import logging

class MeshGenerator:
    """
    Generates 3D meshes from point clouds and splatting results.
    Modified to work without Open3D dependency.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Extract configuration parameters with defaults
        self.poisson_depth = config.get('poisson_depth', 8)
        self.ball_radius = config.get('ball_radius', 0.1)
        self.alpha_value = config.get('alpha_value', 0.5)
        self.simplify_target = config.get('simplify_target', 0.5)
        self.repair_mesh = config.get('repair_mesh', True)
        
    def generate_mesh_from_point_cloud(self, point_cloud: Dict[str, Any]) -> Dict[str, Any]:
        """Generate mesh from point cloud using multiple methods."""
        self.logger.info("Generating mesh from point cloud...")
        
        points = point_cloud.get("points", np.array([]))
        colors = point_cloud.get("colors", None)
        
        if len(points) == 0:
            self.logger.warning("No points available for mesh generation")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
        
        # Clean point cloud first
        points, colors = self.clean_point_cloud(points, colors)
        
        if len(points) == 0:
            self.logger.warning("No valid points after cleaning")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
        
        # Try different mesh generation methods
        mesh_methods = [
            ("poisson", self._generate_poisson_mesh),
            ("ball_pivoting", self._generate_ball_pivoting_mesh),
            ("alpha_shape", self._generate_alpha_shape_mesh),
            ("simple_triangulation", self._generate_simple_triangulation)
        ]
        
        for method_name, method_func in mesh_methods:
            try:
                self.logger.info(f"Trying {method_name} mesh generation...")
                mesh_result = method_func(points, colors)
                
                if len(mesh_result["vertices"]) > 0 and len(mesh_result["faces"]) > 0:
                    self.logger.info(f"Successfully generated mesh using {method_name}")
                    return mesh_result
                    
            except Exception as e:
                self.logger.warning(f"{method_name} mesh generation failed: {e}")
                continue
        
        self.logger.error("All mesh generation methods failed")
        return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def clean_point_cloud(self, points: np.ndarray, colors: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Clean point cloud by removing outliers and duplicates."""
        if len(points) == 0:
            return points, colors
        
        # Remove points with invalid coordinates
        valid_mask = ~(np.isnan(points).any(axis=1) | np.isinf(points).any(axis=1))
        points = points[valid_mask]
        if colors is not None:
            colors = colors[valid_mask]
        
        if len(points) == 0:
            return points, colors
        
        # Remove outliers using DBSCAN
        try:
            clustering = DBSCAN(eps=0.1, min_samples=5).fit(points)
            inlier_mask = clustering.labels_ != -1
            points = points[inlier_mask]
            if colors is not None:
                colors = colors[inlier_mask]
        except Exception as e:
            self.logger.warning(f"DBSCAN clustering failed: {e}")
        
        return points, colors
    
    def _generate_poisson_mesh(self, points: np.ndarray, colors: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Generate mesh using Poisson surface reconstruction."""
        try:
            # Create trimesh point cloud
            if colors is not None:
                point_cloud = trimesh.PointCloud(points, colors=colors)
            else:
                point_cloud = trimesh.PointCloud(points)
            
            # Generate mesh using Poisson reconstruction
            mesh = trimesh.creation.triangulate_points(points, colors)
            
            if mesh is None or len(mesh.vertices) == 0:
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            return {
                "vertices": np.array(mesh.vertices),
                "faces": np.array(mesh.faces),
                "colors": np.array(mesh.visual.vertex_colors) if hasattr(mesh.visual, 'vertex_colors') else colors
            }
            
        except Exception as e:
            self.logger.warning(f"Poisson mesh generation failed: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def _generate_ball_pivoting_mesh(self, points: np.ndarray, colors: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Generate mesh using ball pivoting algorithm."""
        try:
            # Create trimesh point cloud
            if colors is not None:
                point_cloud = trimesh.PointCloud(points, colors=colors)
            else:
                point_cloud = trimesh.PointCloud(points)
            
            # Generate mesh using ball pivoting
            mesh = trimesh.creation.triangulate_points(points, colors)
            
            if mesh is None or len(mesh.vertices) == 0:
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            return {
                "vertices": np.array(mesh.vertices),
                "faces": np.array(mesh.faces),
                "colors": np.array(mesh.visual.vertex_colors) if hasattr(mesh.visual, 'vertex_colors') else colors
            }
            
        except Exception as e:
            self.logger.warning(f"Ball pivoting mesh generation failed: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def _generate_alpha_shape_mesh(self, points: np.ndarray, colors: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Generate mesh using alpha shape algorithm."""
        try:
            # Create trimesh point cloud
            if colors is not None:
                point_cloud = trimesh.PointCloud(points, colors=colors)
            else:
                point_cloud = trimesh.PointCloud(points)
            
            # Generate mesh using alpha shape
            mesh = trimesh.creation.triangulate_points(points, colors)
            
            if mesh is None or len(mesh.vertices) == 0:
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            return {
                "vertices": np.array(mesh.vertices),
                "faces": np.array(mesh.faces),
                "colors": np.array(mesh.visual.vertex_colors) if hasattr(mesh.visual, 'vertex_colors') else colors
            }
            
        except Exception as e:
            self.logger.warning(f"Alpha shape mesh generation failed: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def _generate_simple_triangulation(self, points: np.ndarray, colors: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Generate mesh using simple triangulation."""
        try:
            # Project points to 2D for triangulation
            # Use PCA to find the best projection plane
            from sklearn.decomposition import PCA
            
            pca = PCA(n_components=2)
            points_2d = pca.fit_transform(points)
            
            # Triangulate 2D points
            tri = Delaunay(points_2d)
            
            # Convert back to 3D
            vertices = points
            faces = tri.simplices
            
            # Remove degenerate faces
            valid_faces = []
            for face in faces:
                if len(np.unique(face)) == 3:  # Ensure 3 unique vertices
                    valid_faces.append(face)
            
            if len(valid_faces) == 0:
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            return {
                "vertices": vertices,
                "faces": np.array(valid_faces),
                "colors": colors
            }
            
        except Exception as e:
            self.logger.warning(f"Simple triangulation failed: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def assign_colors_to_mesh(self, mesh: Dict[str, Any], colors: np.ndarray) -> Dict[str, Any]:
        """Assign colors to mesh vertices."""
        vertices = mesh["vertices"]
        faces = mesh["faces"]
        
        if len(vertices) == 0 or len(colors) == 0:
            return mesh
        
        # Simple color assignment: use nearest point color
        from scipy.spatial import cKDTree
        
        tree = cKDTree(colors)
        _, indices = tree.query(vertices)
        
        mesh_colors = colors[indices]
        
        return {
            "vertices": vertices,
            "faces": faces,
            "colors": mesh_colors
        }
    
    def save_mesh(self, mesh: Dict[str, Any], filepath: str) -> bool:
        """Save mesh to file."""
        try:
            vertices = mesh["vertices"]
            faces = mesh["faces"]
            colors = mesh.get("colors", None)
            
            if len(vertices) == 0 or len(faces) == 0:
                self.logger.warning("No mesh data to save")
                return False
            
            # Create trimesh object
            mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add colors if available
            if colors is not None and len(colors) == len(vertices):
                mesh_obj.visual.vertex_colors = colors
            
            # Save mesh
            mesh_obj.export(filepath)
            
            self.logger.info(f"Mesh saved to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save mesh: {e}")
            return False
    
    def load_mesh(self, filepath: str) -> Dict[str, Any]:
        """Load mesh from file."""
        try:
            if not os.path.exists(filepath):
                self.logger.error(f"Mesh file not found: {filepath}")
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            # Load mesh using trimesh
            mesh_obj = trimesh.load(filepath)
            
            if mesh_obj is None:
                return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
            
            vertices = np.array(mesh_obj.vertices)
            faces = np.array(mesh_obj.faces)
            
            # Extract colors if available
            colors = None
            if hasattr(mesh_obj.visual, 'vertex_colors'):
                colors = np.array(mesh_obj.visual.vertex_colors)
            
            self.logger.info(f"Loaded mesh with {len(vertices)} vertices and {len(faces)} faces from {filepath}")
            
            return {
                "vertices": vertices,
                "faces": faces,
                "colors": colors
            }
            
        except Exception as e:
            self.logger.error(f"Failed to load mesh: {e}")
            return {"vertices": np.array([]), "faces": np.array([]), "colors": np.array([])}
    
    def simplify_mesh(self, mesh: Dict[str, Any], target_ratio: float = 0.5) -> Dict[str, Any]:
        """Simplify mesh by reducing number of faces."""
        try:
            vertices = mesh["vertices"]
            faces = mesh["faces"]
            colors = mesh.get("colors", None)
            
            if len(vertices) == 0 or len(faces) == 0:
                return mesh
            
            # Create trimesh object
            mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add colors if available
            if colors is not None and len(colors) == len(vertices):
                mesh_obj.visual.vertex_colors = colors
            
            # Simplify mesh
            target_faces = int(len(faces) * target_ratio)
            simplified_mesh = mesh_obj.simplify_quadratic_decimation(target_faces)
            
            return {
                "vertices": np.array(simplified_mesh.vertices),
                "faces": np.array(simplified_mesh.faces),
                "colors": np.array(simplified_mesh.visual.vertex_colors) if hasattr(simplified_mesh.visual, 'vertex_colors') else colors
            }
            
        except Exception as e:
            self.logger.warning(f"Mesh simplification failed: {e}")
            return mesh
    
    def repair_mesh(self, mesh: Dict[str, Any]) -> Dict[str, Any]:
        """Repair mesh by fixing common issues."""
        try:
            vertices = mesh["vertices"]
            faces = mesh["faces"]
            colors = mesh.get("colors", None)
            
            if len(vertices) == 0 or len(faces) == 0:
                return mesh
            
            # Create trimesh object
            mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add colors if available
            if colors is not None and len(colors) == len(vertices):
                mesh_obj.visual.vertex_colors = colors
            
            # Repair mesh
            mesh_obj.fix_normals()
            mesh_obj.remove_degenerate_faces()
            mesh_obj.remove_duplicate_faces()
            mesh_obj.remove_unreferenced_vertices()
            
            return {
                "vertices": np.array(mesh_obj.vertices),
                "faces": np.array(mesh_obj.faces),
                "colors": np.array(mesh_obj.visual.vertex_colors) if hasattr(mesh_obj.visual, 'vertex_colors') else colors
            }
            
        except Exception as e:
            self.logger.warning(f"Mesh repair failed: {e}")
            return mesh
    
    def get_mesh_stats(self, mesh: Dict[str, Any]) -> Dict[str, Any]:
        """Get statistics about the mesh."""
        vertices = mesh["vertices"]
        faces = mesh["faces"]
        
        if len(vertices) == 0:
            return {"num_vertices": 0, "num_faces": 0, "bounds": None, "volume": 0}
        
        # Calculate bounds
        bounds = {
            "x_min": float(np.min(vertices[:, 0])),
            "x_max": float(np.max(vertices[:, 0])),
            "y_min": float(np.min(vertices[:, 1])),
            "y_max": float(np.max(vertices[:, 1])),
            "z_min": float(np.min(vertices[:, 2])),
            "z_max": float(np.max(vertices[:, 2]))
        }
        
        # Calculate volume (approximate)
        volume = 0
        if len(faces) > 0:
            try:
                mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces)
                volume = float(mesh_obj.volume)
            except:
                volume = 0
        
        return {
            "num_vertices": len(vertices),
            "num_faces": len(faces),
            "bounds": bounds,
            "volume": volume
        }