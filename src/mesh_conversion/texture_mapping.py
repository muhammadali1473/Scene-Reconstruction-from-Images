"""
Texture mapping for 3D meshes from images.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import trimesh
import logging


class TextureMapper:
    """Texture mapping for 3D meshes."""
    
    def __init__(self, config):
        """Initialize texture mapper with configuration."""
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def map_textures(self, mesh: Dict, images: List[np.ndarray], 
                    camera_poses: np.ndarray) -> Optional[Dict]:
        """
        Map textures to mesh from images.
        
        Args:
            mesh: Mesh dictionary with vertices and faces
            images: List of input images
            camera_poses: Camera pose matrices (N, 3, 4)
            
        Returns:
            Textured mesh dictionary
        """
        try:
            self.logger.info("Mapping textures to mesh")
            
            if len(mesh['vertices']) == 0:
                self.logger.error("Empty mesh")
                return None
            
            # Estimate camera intrinsics
            K = self._estimate_camera_intrinsics(images[0])
            
            # Generate texture coordinates
            texture_coords = self._generate_texture_coordinates(mesh, images, camera_poses, K)
            
            if texture_coords is None:
                self.logger.warning("Failed to generate texture coordinates")
                return mesh
            
            # Create texture atlas
            texture_atlas = self._create_texture_atlas(mesh, images, camera_poses, K)
            
            if texture_atlas is None:
                self.logger.warning("Failed to create texture atlas")
                return mesh
            
            # Create textured mesh
            textured_mesh = mesh.copy()
            textured_mesh['texture_coords'] = texture_coords
            textured_mesh['texture_atlas'] = texture_atlas
            textured_mesh['has_texture'] = True
            
            self.logger.info("Texture mapping completed successfully")
            return textured_mesh
            
        except Exception as e:
            self.logger.error(f"Texture mapping failed: {e}")
            return mesh
    
    def apply_textures(self, mesh: Dict[str, Any], images: List[np.ndarray], 
                      camera_poses: List[np.ndarray]) -> Dict[str, Any]:
        """Apply textures to mesh using input images."""
        self.logger.info("Applying textures to mesh...")
        
        if len(mesh["vertices"]) == 0:
            self.logger.warning("No mesh vertices to texture")
            return mesh
        
        # For now, just return the mesh with basic texture info
        # In a full implementation, this would project images onto the mesh
        textured_mesh = mesh.copy()
        textured_mesh["has_textures"] = True
        textured_mesh["texture_source"] = f"Applied from {len(images)} images"
        
        self.logger.info("Textures applied to mesh")
        return textured_mesh
    
    def _estimate_camera_intrinsics(self, image: np.ndarray) -> np.ndarray:
        """
        Estimate camera intrinsic matrix.
        
        Args:
            image: Input image
            
        Returns:
            Camera intrinsic matrix (3, 3)
        """
        h, w = image.shape[:2]
        
        # Assume focal length based on image size
        focal_length = max(h, w)
        
        # Create camera intrinsic matrix
        K = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ])
        
        return K
    
    def _generate_texture_coordinates(self, mesh: Dict, images: List[np.ndarray],
                                    camera_poses: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate texture coordinates for mesh vertices.
        
        Args:
            mesh: Mesh dictionary
            images: List of input images
            camera_poses: Camera pose matrices
            K: Camera intrinsic matrix
            
        Returns:
            Texture coordinates (N, 2) or None if failed
        """
        vertices = mesh['vertices']
        faces = mesh['faces']
        
        # Initialize texture coordinates
        texture_coords = np.zeros((len(vertices), 2))
        vertex_weights = np.zeros(len(vertices))
        
        # For each face, project vertices to images and compute texture coordinates
        for face_idx, face in enumerate(faces):
            face_vertices = vertices[face]
            
            # Find best viewing image for this face
            best_image_idx = self._find_best_viewing_image(face_vertices, camera_poses)
            
            if best_image_idx is None:
                continue
            
            # Project face vertices to image
            image = images[best_image_idx]
            pose = camera_poses[best_image_idx]
            
            # Project vertices to image coordinates
            projected_coords = self._project_vertices_to_image(face_vertices, pose, K)
            
            # Convert to texture coordinates
            h, w = image.shape[:2]
            tex_coords = projected_coords / np.array([w, h])
            
            # Assign texture coordinates to vertices
            for i, vertex_idx in enumerate(face):
                texture_coords[vertex_idx] += tex_coords[i]
                vertex_weights[vertex_idx] += 1
        
        # Normalize texture coordinates
        valid_vertices = vertex_weights > 0
        if np.any(valid_vertices):
            texture_coords[valid_vertices] /= vertex_weights[valid_vertices, np.newaxis]
        
        # Clamp texture coordinates to [0, 1]
        texture_coords = np.clip(texture_coords, 0, 1)
        
        return texture_coords
    
    def _find_best_viewing_image(self, face_vertices: np.ndarray, 
                                camera_poses: np.ndarray) -> Optional[int]:
        """
        Find the best viewing image for a face.
        
        Args:
            face_vertices: Face vertices (3, 3)
            camera_poses: Camera pose matrices
            
        Returns:
            Best image index or None
        """
        best_image_idx = None
        best_score = -1
        
        face_center = np.mean(face_vertices, axis=0)
        face_normal = self._compute_face_normal(face_vertices)
        
        for i, pose in enumerate(camera_poses):
            # Camera position
            camera_pos = pose[:3, 3]
            
            # Vector from camera to face center
            view_vector = face_center - camera_pos
            view_vector = view_vector / np.linalg.norm(view_vector)
            
            # Dot product with face normal (higher is better)
            score = np.dot(face_normal, view_vector)
            
            # Distance factor (closer is better)
            distance = np.linalg.norm(view_vector)
            score /= (1 + distance)
            
            if score > best_score:
                best_score = score
                best_image_idx = i
        
        return best_image_idx
    
    def _compute_face_normal(self, face_vertices: np.ndarray) -> np.ndarray:
        """
        Compute face normal.
        
        Args:
            face_vertices: Face vertices (3, 3)
            
        Returns:
            Face normal vector
        """
        v0, v1, v2 = face_vertices
        edge1 = v1 - v0
        edge2 = v2 - v0
        normal = np.cross(edge1, edge2)
        return normal / np.linalg.norm(normal)
    
    def _project_vertices_to_image(self, vertices: np.ndarray, 
                                 pose: np.ndarray, K: np.ndarray) -> np.ndarray:
        """
        Project 3D vertices to 2D image coordinates.
        
        Args:
            vertices: 3D vertices (N, 3)
            pose: Camera pose matrix (3, 4)
            K: Camera intrinsic matrix (3, 3)
            
        Returns:
            Projected 2D coordinates (N, 2)
        """
        # Transform vertices to camera coordinates
        vertices_homog = np.hstack([vertices, np.ones((len(vertices), 1))])
        vertices_cam = (pose @ vertices_homog.T).T
        
        # Project to image coordinates
        vertices_2d = (K @ vertices_cam[:, :3].T).T
        vertices_2d = vertices_2d[:, :2] / vertices_2d[:, 2:3]
        
        return vertices_2d
    
    def _create_texture_atlas(self, mesh: Dict, images: List[np.ndarray],
                             camera_poses: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
        """
        Create texture atlas from images.
        
        Args:
            mesh: Mesh dictionary
            images: List of input images
            camera_poses: Camera pose matrices
            K: Camera intrinsic matrix
            
        Returns:
            Texture atlas image or None if failed
        """
        try:
            # Create texture atlas
            atlas_size = self.config.texture_resolution
            atlas = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
            
            # For each face, sample texture from best viewing image
            faces = mesh['faces']
            vertices = mesh['vertices']
            
            for face_idx, face in enumerate(faces):
                face_vertices = vertices[face]
                
                # Find best viewing image
                best_image_idx = self._find_best_viewing_image(face_vertices, camera_poses)
                
                if best_image_idx is None:
                    continue
                
                # Sample texture for this face
                face_texture = self._sample_face_texture(
                    face_vertices, images[best_image_idx], 
                    camera_poses[best_image_idx], K
                )
                
                if face_texture is not None:
                    # Place in atlas (simplified - just place sequentially)
                    atlas_x = (face_idx % (atlas_size // 64)) * 64
                    atlas_y = (face_idx // (atlas_size // 64)) * 64
                    
                    if atlas_x + 64 <= atlas_size and atlas_y + 64 <= atlas_size:
                        atlas[atlas_y:atlas_y+64, atlas_x:atlas_x+64] = face_texture
            
            return atlas
            
        except Exception as e:
            self.logger.error(f"Failed to create texture atlas: {e}")
            return None
    
    def _sample_face_texture(self, face_vertices: np.ndarray, image: np.ndarray,
                           pose: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
        """
        Sample texture for a face from an image.
        
        Args:
            face_vertices: Face vertices (3, 3)
            image: Source image
            pose: Camera pose matrix
            K: Camera intrinsic matrix
            
        Returns:
            Face texture (64, 64, 3) or None if failed
        """
        try:
            # Project vertices to image
            projected_coords = self._project_vertices_to_image(face_vertices, pose, K)
            
            # Check if all vertices are visible
            h, w = image.shape[:2]
            if not all(0 <= coord[0] < w and 0 <= coord[1] < h for coord in projected_coords):
                return None
            
            # Create texture patch
            texture_size = 64
            texture = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
            
            # Sample texture using barycentric coordinates
            for y in range(texture_size):
                for x in range(texture_size):
                    # Barycentric coordinates
                    u = x / (texture_size - 1)
                    v = y / (texture_size - 1)
                    
                    # Interpolate vertex coordinates
                    coord = (1 - u - v) * projected_coords[0] + u * projected_coords[1] + v * projected_coords[2]
                    
                    # Sample from image
                    if 0 <= coord[0] < w and 0 <= coord[1] < h:
                        texture[y, x] = image[int(coord[1]), int(coord[0])]
            
            return texture
            
        except Exception as e:
            self.logger.warning(f"Failed to sample face texture: {e}")
            return None
    
    def save_textured_mesh(self, mesh: Dict, filepath: str):
        """
        Save textured mesh to file.
        
        Args:
            mesh: Textured mesh dictionary
            filepath: Output file path
        """
        try:
            vertices = mesh['vertices']
            faces = mesh['faces']
            texture_coords = mesh.get('texture_coords', None)
            texture_atlas = mesh.get('texture_atlas', None)
            
            # Create trimesh object
            mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # Add texture coordinates if available
            if texture_coords is not None:
                mesh_trimesh.visual.uv = texture_coords
            
            # Add texture atlas if available
            if texture_atlas is not None:
                # Convert to PIL image
                texture_image = Image.fromarray(texture_atlas)
                
                # Create material
                material = trimesh.visual.material.SimpleMaterial(
                    image=texture_image
                )
                
                # Apply material
                mesh_trimesh.visual.material = material
            
            # Save mesh
            mesh_trimesh.export(filepath)
            self.logger.info(f"Textured mesh saved to: {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to save textured mesh: {e}")
    
    def create_seamless_texture(self, mesh: Dict, images: List[np.ndarray],
                              camera_poses: np.ndarray) -> Optional[np.ndarray]:
        """
        Create seamless texture by blending multiple images.
        
        Args:
            mesh: Mesh dictionary
            images: List of input images
            camera_poses: Camera pose matrices
            
        Returns:
            Seamless texture image or None if failed
        """
        try:
            # This is a simplified implementation
            # In practice, you would implement more sophisticated texture blending
            
            # For now, just return the first image as texture
            if len(images) > 0:
                return images[0]
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to create seamless texture: {e}")
            return None
    
    def optimize_texture_coordinates(self, mesh: Dict, images: List[np.ndarray],
                                  camera_poses: np.ndarray) -> np.ndarray:
        """
        Optimize texture coordinates to minimize distortion.
        
        Args:
            mesh: Mesh dictionary
            images: List of input images
            camera_poses: Camera pose matrices
            
        Returns:
            Optimized texture coordinates
        """
        # This is a placeholder for texture coordinate optimization
        # In practice, you would implement more sophisticated optimization
        
        vertices = mesh['vertices']
        texture_coords = np.zeros((len(vertices), 2))
        
        # Simple spherical mapping as fallback
        for i, vertex in enumerate(vertices):
            # Normalize vertex position
            normalized = vertex / np.linalg.norm(vertex)
            
            # Convert to spherical coordinates
            u = 0.5 + np.arctan2(normalized[2], normalized[0]) / (2 * np.pi)
            v = 0.5 + np.arcsin(normalized[1]) / np.pi
            
            texture_coords[i] = [u, v]
        
        return texture_coords
