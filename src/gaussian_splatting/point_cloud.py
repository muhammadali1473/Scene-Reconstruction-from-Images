"""
Point cloud generation and processing for Gaussian splatting.
"""

import numpy as np
import cv2
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
import os
import json
from typing import List, Tuple, Optional, Dict, Any
import logging


class PointCloudGenerator:
    """
    Generates 3D point clouds from images and estimated camera poses.
    Modified to work without Open3D dependency.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def estimate_camera_intrinsics(self, images: List[np.ndarray]) -> np.ndarray:
        """Estimate camera intrinsics from images."""
        # Simple estimation based on image dimensions
        if not images:
            return np.eye(3)
        
        height, width = images[0].shape[:2]
        fx = fy = max(width, height) * 0.8  # Approximate focal length
        cx, cy = width / 2, height / 2
        
        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract SIFT features from image."""
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        
        if keypoints is None:
            return np.array([]), np.array([])
        
        points = np.array([kp.pt for kp in keypoints])
        return points, descriptors
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Match features between two images."""
        if len(desc1) == 0 or len(desc2) == 0:
            return []
        
        matcher = cv2.BFMatcher()
        matches = matcher.knnMatch(desc1, desc2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        return good_matches
    
    def triangulate_points(self, points1: np.ndarray, points2: np.ndarray, 
                          P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
        """Triangulate 3D points from 2D correspondences and camera matrices."""
        if len(points1) < 8:
            return np.array([])
        
        # Normalize points
        points1_norm = cv2.undistortPoints(points1.reshape(-1, 1, 2), 
                                          np.eye(3), None).reshape(-1, 2)
        points2_norm = cv2.undistortPoints(points2.reshape(-1, 1, 2), 
                                          np.eye(3), None).reshape(-1, 2)
        
        # Triangulate
        points_4d = cv2.triangulatePoints(P1[:3], P2[:3], 
                                         points1_norm.T, points2_norm.T)
        points_3d = points_4d[:3] / points_4d[3]
        
        return points_3d.T
    
    def generate_point_cloud(self, images: List[np.ndarray], 
                           camera_poses: List[np.ndarray]) -> Dict[str, Any]:
        """Generate 3D point cloud from images and camera poses."""
        self.logger.info("Generating point cloud from images and camera poses...")
        
        if len(images) < 2:
            self.logger.warning("Need at least 2 images for point cloud generation")
            return {"points": np.array([]), "colors": np.array([])}
        
        # Estimate camera intrinsics
        K = self.estimate_camera_intrinsics(images)
        
        all_points = []
        all_colors = []
        
        # Process image pairs
        for i in range(len(images) - 1):
            img1, img2 = images[i], images[i + 1]
            pose1, pose2 = camera_poses[i], camera_poses[i + 1]
            
            # Extract features
            points1, desc1 = self.extract_features(img1)
            points2, desc2 = self.extract_features(img2)
            
            if len(points1) == 0 or len(points2) == 0:
                continue
            
            # Match features
            matches = self.match_features(desc1, desc2)
            
            if len(matches) < 8:
                continue
            
            # Get matched points
            matched_points1 = np.array([points1[match.queryIdx] for match in matches])
            matched_points2 = np.array([points2[match.trainIdx] for match in matches])
            
            # Get colors for matched points
            colors1 = np.array([img1[int(pt[1]), int(pt[0])] for pt in matched_points1])
            
            # Triangulate points
            P1 = K @ pose1[:3]
            P2 = K @ pose2[:3]
            
            points_3d = self.triangulate_points(matched_points1, matched_points2, P1, P2)
            
            if len(points_3d) > 0:
                all_points.append(points_3d)
                all_colors.append(colors1)
        
        if not all_points:
            self.logger.warning("No 3D points generated")
            return {"points": np.array([]), "colors": np.array([])}
        
        # Combine all points
        points = np.vstack(all_points)
        colors = np.vstack(all_colors)
        
        # Clean point cloud
        points, colors = self.clean_point_cloud(points, colors)
        
        self.logger.info(f"Generated point cloud with {len(points)} points")
        
        return {
            "points": points,
            "colors": colors,
            "camera_intrinsics": K
        }
    
    def clean_point_cloud(self, points: np.ndarray, colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Clean the point cloud by removing outliers and duplicates."""
        if len(points) == 0:
            return points, colors
        
        # Remove points with invalid coordinates
        valid_mask = ~(np.isnan(points).any(axis=1) | np.isinf(points).any(axis=1))
        points = points[valid_mask]
        colors = colors[valid_mask]
        
        if len(points) == 0:
            return points, colors
        
        # Remove outliers using DBSCAN
        try:
            clustering = DBSCAN(eps=0.1, min_samples=5).fit(points)
            inlier_mask = clustering.labels_ != -1
            points = points[inlier_mask]
            colors = colors[inlier_mask]
        except Exception as e:
            self.logger.warning(f"DBSCAN clustering failed: {e}")
        
        # Remove duplicate points
        if len(points) > 0:
            tree = cKDTree(points)
            unique_indices = []
            for i, point in enumerate(points):
                neighbors = tree.query_ball_point(point, 0.01)
                if not any(j < i for j in neighbors):
                    unique_indices.append(i)
            
            points = points[unique_indices]
            colors = colors[unique_indices]
        
        return points, colors
    
    def save_point_cloud(self, point_cloud: Dict[str, Any], filepath: str) -> bool:
        """Save point cloud to file."""
        try:
            points = point_cloud["points"]
            colors = point_cloud["colors"]
            
            if len(points) == 0:
                self.logger.warning("No points to save")
                return False
            
            # Save as simple text file
            data = np.column_stack([points, colors])
            np.savetxt(filepath, data, fmt='%.6f', 
                      header='X Y Z R G B', comments='')
            
            self.logger.info(f"Point cloud saved to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save point cloud: {e}")
            return False
    
    def load_point_cloud(self, filepath: str) -> Dict[str, Any]:
        """Load point cloud from file."""
        try:
            if not os.path.exists(filepath):
                self.logger.error(f"Point cloud file not found: {filepath}")
                return {"points": np.array([]), "colors": np.array([])}
            
            data = np.loadtxt(filepath, skiprows=1)
            points = data[:, :3]
            colors = data[:, 3:6].astype(np.uint8)
            
            self.logger.info(f"Loaded point cloud with {len(points)} points from {filepath}")
            return {"points": points, "colors": colors}
            
        except Exception as e:
            self.logger.error(f"Failed to load point cloud: {e}")
            return {"points": np.array([]), "colors": np.array([])}
    
    def get_point_cloud_stats(self, point_cloud: Dict[str, Any]) -> Dict[str, Any]:
        """Get statistics about the point cloud."""
        points = point_cloud["points"]
        
        if len(points) == 0:
            return {"num_points": 0, "bounds": None, "density": 0}
        
        bounds = {
            "x_min": float(np.min(points[:, 0])),
            "x_max": float(np.max(points[:, 0])),
            "y_min": float(np.min(points[:, 1])),
            "y_max": float(np.max(points[:, 1])),
            "z_min": float(np.min(points[:, 2])),
            "z_max": float(np.max(points[:, 2]))
        }
        
        # Estimate density
        volume = (bounds["x_max"] - bounds["x_min"]) * \
                 (bounds["y_max"] - bounds["y_min"]) * \
                 (bounds["z_max"] - bounds["z_min"])
        density = len(points) / max(volume, 1e-6)
        
        return {
            "num_points": len(points),
            "bounds": bounds,
            "density": density
        }
