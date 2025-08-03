"""
Camera pose estimation using JAM (Joint Alignment and Matching) approach.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
import logging

class JAMEstimator:
    """
    Camera pose estimation using feature-based approach.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Extract configuration parameters with defaults
        self.feature_detector = config.get('feature_detector', 'SIFT')
        self.max_features = config.get('max_features', 2000)
        self.match_ratio = config.get('match_ratio', 0.7)
        self.min_matches = config.get('min_matches', 8)
        self.ransac_threshold = config.get('ransac_threshold', 5.0)
        
    def estimate_camera_poses(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Estimate camera poses from a sequence of images."""
        self.logger.info("Estimating camera poses from images...")
        
        if len(images) < 2:
            self.logger.warning("Need at least 2 images for pose estimation")
            return []
        
        # Initialize camera poses (first camera at origin)
        camera_poses = [np.eye(4)]
        
        # Process image pairs sequentially
        for i in range(len(images) - 1):
            img1, img2 = images[i], images[i + 1]
            
            # Estimate relative pose between consecutive images
            relative_pose = self.estimate_relative_pose(img1, img2)
            
            if relative_pose is not None:
                # Compose with previous pose
                if i == 0:
                    camera_poses.append(relative_pose)
                else:
                    new_pose = camera_poses[-1] @ relative_pose
                    camera_poses.append(new_pose)
            else:
                # If pose estimation fails, use identity
                self.logger.warning(f"Pose estimation failed for images {i} and {i+1}")
                camera_poses.append(camera_poses[-1])
        
        self.logger.info(f"Estimated poses for {len(camera_poses)} cameras")
        return camera_poses
    
    def estimate_relative_pose(self, img1: np.ndarray, img2: np.ndarray) -> Optional[np.ndarray]:
        """Estimate relative pose between two images."""
        # Extract features
        keypoints1, descriptors1 = self.extract_features(img1)
        keypoints2, descriptors2 = self.extract_features(img2)
        
        if len(keypoints1) < self.min_matches or len(keypoints2) < self.min_matches:
            self.logger.warning("Insufficient features for pose estimation")
            return None
        
        # Match features
        matches = self.match_features(descriptors1, descriptors2)
        
        if len(matches) < self.min_matches:
            self.logger.warning("Insufficient matches for pose estimation")
            return None
        
        # Filter matches
        good_matches = self.filter_matches(matches)
        
        if len(good_matches) < self.min_matches:
            self.logger.warning("Insufficient good matches for pose estimation")
            return None
        
        # Extract matched points
        points1 = np.float32([keypoints1[match.queryIdx].pt for match in good_matches])
        points2 = np.float32([keypoints2[match.trainIdx].pt for match in good_matches])
        
        # Estimate essential matrix
        essential_matrix, mask = cv2.findEssentialMat(
            points1, points2, 
            method=cv2.RANSAC, 
            prob=0.999, 
            threshold=self.ransac_threshold
        )
        
        if essential_matrix is None:
            self.logger.warning("Failed to estimate essential matrix")
            return None
        
        # Recover pose from essential matrix
        _, R, t, mask = cv2.recoverPose(essential_matrix, points1, points2)
        
        # Construct 4x4 transformation matrix
        pose = np.eye(4)
        pose[:3, :3] = R
        pose[:3, 3] = t.flatten()
        
        return pose
    
    def extract_features(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Extract features from image."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Create feature detector
        if self.feature_detector.upper() == 'SIFT':
            detector = cv2.SIFT_create(nfeatures=self.max_features)
        elif self.feature_detector.upper() == 'ORB':
            detector = cv2.ORB_create(nfeatures=self.max_features)
        else:
            detector = cv2.SIFT_create(nfeatures=self.max_features)
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        
        if keypoints is None:
            return [], np.array([])
        
        return keypoints, descriptors
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Match features between two images."""
        if len(desc1) == 0 or len(desc2) == 0:
            return []
        
        # Choose matcher based on feature type
        if self.feature_detector.upper() == 'ORB':
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(desc1, desc2)
        else:
            matcher = cv2.BFMatcher()
            matches = matcher.knnMatch(desc1, desc2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < self.match_ratio * n.distance:
                        good_matches.append(m)
            matches = good_matches
        
        return matches
    
    def filter_matches(self, matches: List[cv2.DMatch]) -> List[cv2.DMatch]:
        """Filter matches based on distance."""
        if len(matches) == 0:
            return []
        
        # Sort matches by distance
        matches = sorted(matches, key=lambda x: x.distance)
        
        # Keep top matches
        max_matches = min(len(matches), self.max_features)
        return matches[:max_matches]
    
    def refine_poses(self, camera_poses: List[np.ndarray], 
                    images: List[np.ndarray]) -> List[np.ndarray]:
        """Refine camera poses using bundle adjustment."""
        # Placeholder for bundle adjustment
        self.logger.info("Pose refinement (bundle adjustment) not implemented")
        return camera_poses
    
    def get_pose_statistics(self, camera_poses: List[np.ndarray]) -> Dict[str, Any]:
        """Get statistics about camera poses."""
        if len(camera_poses) == 0:
            return {"num_poses": 0, "baseline": 0, "trajectory_length": 0}
        
        # Calculate baseline distances
        baselines = []
        for i in range(1, len(camera_poses)):
            prev_pos = camera_poses[i-1][:3, 3]
            curr_pos = camera_poses[i][:3, 3]
            baseline = np.linalg.norm(curr_pos - prev_pos)
            baselines.append(baseline)
        
        # Calculate trajectory length
        trajectory_length = sum(baselines)
        
        return {
            "num_poses": len(camera_poses),
            "baseline": np.mean(baselines) if baselines else 0,
            "trajectory_length": trajectory_length
        }
    
    def save_poses(self, camera_poses: List[np.ndarray], filepath: str) -> bool:
        """Save camera poses to file."""
        try:
            poses_array = np.array(camera_poses)
            np.save(filepath, poses_array)
            self.logger.info(f"Camera poses saved to {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save camera poses: {e}")
            return False
    
    def load_poses(self, filepath: str) -> List[np.ndarray]:
        """Load camera poses from file."""
        try:
            poses_array = np.load(filepath)
            camera_poses = [poses_array[i] for i in range(len(poses_array))]
            self.logger.info(f"Loaded {len(camera_poses)} camera poses from {filepath}")
            return camera_poses
        except Exception as e:
            self.logger.error(f"Failed to load camera poses: {e}")
            return []