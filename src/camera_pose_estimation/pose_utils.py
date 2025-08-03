"""
Utility functions for camera pose operations and transformations.
"""

import numpy as np
from typing import List, Tuple, Optional
import cv2
from scipy.spatial.transform import Rotation


class PoseUtils:
    """Utility functions for camera pose operations."""
    
    def __init__(self, config):
        """Initialize pose utilities with configuration."""
        self.config = config
    
    def rotation_matrix_to_euler(self, R: np.ndarray) -> np.ndarray:
        """
        Convert rotation matrix to Euler angles (ZYX convention).
        
        Args:
            R: Rotation matrix (3, 3)
            
        Returns:
            Euler angles in radians (roll, pitch, yaw)
        """
        return Rotation.from_matrix(R).as_euler('zyx')
    
    def euler_to_rotation_matrix(self, euler: np.ndarray) -> np.ndarray:
        """
        Convert Euler angles to rotation matrix (ZYX convention).
        
        Args:
            euler: Euler angles in radians (roll, pitch, yaw)
            
        Returns:
            Rotation matrix (3, 3)
        """
        return Rotation.from_euler('zyx', euler).as_matrix()
    
    def quaternion_to_rotation_matrix(self, quat: np.ndarray) -> np.ndarray:
        """
        Convert quaternion to rotation matrix.
        
        Args:
            quat: Quaternion (w, x, y, z)
            
        Returns:
            Rotation matrix (3, 3)
        """
        return Rotation.from_quat(quat[1:]).as_matrix()
    
    def rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """
        Convert rotation matrix to quaternion.
        
        Args:
            R: Rotation matrix (3, 3)
            
        Returns:
            Quaternion (w, x, y, z)
        """
        quat = Rotation.from_matrix(R).as_quat()
        return np.array([quat[3], quat[0], quat[1], quat[2]])  # (w, x, y, z)
    
    def compose_pose(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Compose rotation and translation into pose matrix.
        
        Args:
            R: Rotation matrix (3, 3)
            t: Translation vector (3,)
            
        Returns:
            Pose matrix (3, 4)
        """
        pose = np.eye(3, 4)
        pose[:3, :3] = R
        pose[:3, 3] = t
        return pose
    
    def decompose_pose(self, pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decompose pose matrix into rotation and translation.
        
        Args:
            pose: Pose matrix (3, 4)
            
        Returns:
            Tuple of (rotation_matrix, translation_vector)
        """
        R = pose[:3, :3]
        t = pose[:3, 3]
        return R, t
    
    def invert_pose(self, pose: np.ndarray) -> np.ndarray:
        """
        Invert pose matrix.
        
        Args:
            pose: Pose matrix (3, 4)
            
        Returns:
            Inverted pose matrix (3, 4)
        """
        R = pose[:3, :3]
        t = pose[:3, 3]
        
        R_inv = R.T
        t_inv = -R.T @ t
        
        return self.compose_pose(R_inv, t_inv)
    
    def relative_pose(self, pose1: np.ndarray, pose2: np.ndarray) -> np.ndarray:
        """
        Compute relative pose between two poses.
        
        Args:
            pose1: First pose matrix (3, 4)
            pose2: Second pose matrix (3, 4)
            
        Returns:
            Relative pose matrix (3, 4)
        """
        pose1_inv = self.invert_pose(pose1)
        return pose2 @ pose1_inv
    
    def transform_points(self, points: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """
        Transform 3D points using pose matrix.
        
        Args:
            points: 3D points (N, 3)
            pose: Pose matrix (3, 4)
            
        Returns:
            Transformed points (N, 3)
        """
        # Add homogeneous coordinate
        points_homog = np.hstack([points, np.ones((points.shape[0], 1))])
        
        # Transform points
        transformed = (pose @ points_homog.T).T
        
        return transformed[:, :3]
    
    def project_points(self, points_3d: np.ndarray, pose: np.ndarray, 
                      K: np.ndarray) -> np.ndarray:
        """
        Project 3D points to 2D image coordinates.
        
        Args:
            points_3d: 3D points (N, 3)
            pose: Camera pose matrix (3, 4)
            K: Camera intrinsic matrix (3, 3)
            
        Returns:
            Projected 2D points (N, 2)
        """
        # Transform points to camera coordinates
        points_cam = self.transform_points(points_3d, pose)
        
        # Project to image coordinates
        points_homog = points_cam / points_cam[:, 2:3]
        points_2d = (K @ points_homog.T).T
        
        return points_2d[:, :2]
    
    def triangulate_points(self, points1: np.ndarray, points2: np.ndarray,
                          pose1: np.ndarray, pose2: np.ndarray, 
                          K: np.ndarray) -> np.ndarray:
        """
        Triangulate 3D points from 2D correspondences.
        
        Args:
            points1: 2D points in first image (N, 2)
            points2: 2D points in second image (N, 2)
            pose1: First camera pose (3, 4)
            pose2: Second camera pose (3, 4)
            K: Camera intrinsic matrix (3, 3)
            
        Returns:
            Triangulated 3D points (N, 3)
        """
        # Convert to homogeneous coordinates
        points1_homog = np.hstack([points1, np.ones((points1.shape[0], 1))])
        points2_homog = np.hstack([points2, np.ones((points2.shape[0], 1))])
        
        # Normalize by intrinsic matrix
        K_inv = np.linalg.inv(K)
        points1_norm = (K_inv @ points1_homog.T).T
        points2_norm = (K_inv @ points2_homog.T).T
        
        # Create projection matrices
        P1 = pose1
        P2 = pose2
        
        # Triangulate points
        points_3d = cv2.triangulatePoints(P1, P2, 
                                         points1_norm[:, :2].T, 
                                         points2_norm[:, :2].T)
        
        # Convert to homogeneous coordinates
        points_3d = points_3d.T
        points_3d = points_3d[:, :3] / points_3d[:, 3:4]
        
        return points_3d
    
    def compute_epipolar_error(self, points1: np.ndarray, points2: np.ndarray,
                              F: np.ndarray) -> np.ndarray:
        """
        Compute epipolar error for fundamental matrix evaluation.
        
        Args:
            points1: 2D points in first image (N, 2)
            points2: 2D points in second image (N, 2)
            F: Fundamental matrix (3, 3)
            
        Returns:
            Epipolar errors (N,)
        """
        # Convert to homogeneous coordinates
        points1_homog = np.hstack([points1, np.ones((points1.shape[0], 1))])
        points2_homog = np.hstack([points2, np.ones((points2.shape[0], 1))])
        
        # Compute epipolar lines
        lines2 = (F @ points1_homog.T).T
        lines1 = (F.T @ points2_homog.T).T
        
        # Compute distances to epipolar lines
        distances1 = np.abs(np.sum(points1_homog * lines1, axis=1)) / np.sqrt(lines1[:, 0]**2 + lines1[:, 1]**2)
        distances2 = np.abs(np.sum(points2_homog * lines2, axis=1)) / np.sqrt(lines2[:, 0]**2 + lines2[:, 1]**2)
        
        return (distances1 + distances2) / 2
    
    def normalize_poses(self, poses: np.ndarray) -> np.ndarray:
        """
        Normalize camera poses to have reasonable scale.
        
        Args:
            poses: Camera pose matrices (N, 3, 4)
            
        Returns:
            Normalized camera poses (N, 3, 4)
        """
        # Extract translations
        translations = poses[:, :3, 3]
        
        # Compute scale factor
        distances = np.linalg.norm(translations[1:] - translations[:-1], axis=1)
        if len(distances) > 0:
            scale = np.median(distances)
            if scale > 0:
                poses[:, :3, 3] /= scale
        
        return poses
    
    def align_poses(self, poses1: np.ndarray, poses2: np.ndarray) -> np.ndarray:
        """
        Align two sets of poses using Procrustes analysis.
        
        Args:
            poses1: First set of poses (N, 3, 4)
            poses2: Second set of poses (N, 3, 4)
            
        Returns:
            Transformation matrix to align poses2 to poses1
        """
        # Extract positions
        positions1 = poses1[:, :3, 3]
        positions2 = poses2[:, :3, 3]
        
        # Center points
        center1 = np.mean(positions1, axis=0)
        center2 = np.mean(positions2, axis=0)
        
        positions1_centered = positions1 - center1
        positions2_centered = positions2 - center2
        
        # Compute transformation using SVD
        H = positions2_centered.T @ positions1_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Ensure proper rotation matrix
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        # Compute translation
        t = center1 - R @ center2
        
        # Create transformation matrix
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t
        
        return transform
    
    def interpolate_pose(self, pose1: np.ndarray, pose2: np.ndarray, 
                        t: float) -> np.ndarray:
        """
        Interpolate between two poses.
        
        Args:
            pose1: First pose matrix (3, 4)
            pose2: Second pose matrix (3, 4)
            t: Interpolation parameter (0 to 1)
            
        Returns:
            Interpolated pose matrix (3, 4)
        """
        # Extract rotation and translation
        R1, t1 = self.decompose_pose(pose1)
        R2, t2 = self.decompose_pose(pose2)
        
        # Interpolate rotation using SLERP
        quat1 = self.rotation_matrix_to_quaternion(R1)
        quat2 = self.rotation_matrix_to_quaternion(R2)
        
        # Normalize quaternions
        quat1 = quat1 / np.linalg.norm(quat1)
        quat2 = quat2 / np.linalg.norm(quat2)
        
        # Ensure shortest path
        if np.dot(quat1, quat2) < 0:
            quat2 = -quat2
        
        # SLERP interpolation
        angle = np.arccos(np.clip(np.dot(quat1, quat2), -1, 1))
        if angle < 1e-6:
            quat_interp = quat1
        else:
            sin_angle = np.sin(angle)
            quat_interp = (np.sin((1-t)*angle) * quat1 + np.sin(t*angle) * quat2) / sin_angle
        
        R_interp = self.quaternion_to_rotation_matrix(quat_interp)
        
        # Interpolate translation
        t_interp = (1-t) * t1 + t * t2
        
        return self.compose_pose(R_interp, t_interp)
    
    def smooth_poses(self, poses: np.ndarray, window_size: int = 5) -> np.ndarray:
        """
        Smooth camera poses using moving average.
        
        Args:
            poses: Camera pose matrices (N, 3, 4)
            window_size: Size of smoothing window
            
        Returns:
            Smoothed camera poses (N, 3, 4)
        """
        n_poses = len(poses)
        smoothed_poses = poses.copy()
        
        for i in range(n_poses):
            # Define window
            start = max(0, i - window_size // 2)
            end = min(n_poses, i + window_size // 2 + 1)
            
            # Average poses in window
            window_poses = poses[start:end]
            
            # Average rotation (using quaternions)
            quats = []
            for pose in window_poses:
                R = pose[:3, :3]
                quat = self.rotation_matrix_to_quaternion(R)
                quats.append(quat)
            
            quats = np.array(quats)
            quat_avg = np.mean(quats, axis=0)
            quat_avg = quat_avg / np.linalg.norm(quat_avg)
            R_avg = self.quaternion_to_rotation_matrix(quat_avg)
            
            # Average translation
            t_avg = np.mean([pose[:3, 3] for pose in window_poses], axis=0)
            
            smoothed_poses[i] = self.compose_pose(R_avg, t_avg)
        
        return smoothed_poses
