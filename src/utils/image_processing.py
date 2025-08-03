"""
Image processing utilities for Scene Image project.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
import logging

class ImageProcessor:
    """
    Image processing utilities for 3D scene reconstruction.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Extract configuration parameters with defaults
        self.image_size = config.get('image_size', (640, 480))
        self.enhance_contrast = config.get('enhance_contrast', True)
        self.reduce_noise = config.get('reduce_noise', True)
        self.feature_type = config.get('feature_type', 'SIFT')
        self.max_features = config.get('max_features', 2000)
        self.match_ratio = config.get('match_ratio', 0.7)
        
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for feature extraction."""
        if image is None:
            return None
        
        # Resize if needed
        if self.image_size and image.shape[:2] != self.image_size[::-1]:
            image = cv2.resize(image, self.image_size)
        
        # Enhance contrast using CLAHE
        if self.enhance_contrast:
            if len(image.shape) == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                image = clahe.apply(image)
        
        # Reduce noise using bilateral filter
        if self.reduce_noise:
            if len(image.shape) == 3:
                image = cv2.bilateralFilter(image, 9, 75, 75)
            else:
                image = cv2.bilateralFilter(image, 9, 75, 75)
        
        return image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range."""
        if image is None:
            return None
        
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        return image
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features from image."""
        if image is None:
            return np.array([]), np.array([])
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Extract features based on type
        if self.feature_type.upper() == 'SIFT':
            detector = cv2.SIFT_create(nfeatures=self.max_features)
        elif self.feature_type.upper() == 'ORB':
            detector = cv2.ORB_create(nfeatures=self.max_features)
        else:
            detector = cv2.SIFT_create(nfeatures=self.max_features)
        
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        
        if keypoints is None:
            return np.array([]), np.array([])
        
        # Convert keypoints to points
        points = np.array([kp.pt for kp in keypoints])
        
        return points, descriptors
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Match features between two images."""
        if len(desc1) == 0 or len(desc2) == 0:
            return []
        
        # Choose matcher based on feature type
        if self.feature_type.upper() == 'ORB':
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
    
    def compute_homography(self, points1: np.ndarray, points2: np.ndarray,
                          matches: List[cv2.DMatch]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute homography between two sets of matched points."""
        if len(matches) < 4:
            return None, np.array([])
        
        # Extract matched points
        src_pts = np.float32([points1[match.queryIdx] for match in matches])
        dst_pts = np.float32([points2[match.trainIdx] for match in matches])
        
        # Compute homography using RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        return H, mask
    
    def create_image_pyramid(self, image: np.ndarray, levels: int = 3) -> List[np.ndarray]:
        """Create image pyramid for multi-scale processing."""
        if image is None:
            return []
        
        pyramid = [image]
        for i in range(1, levels):
            # Downsample by factor of 2
            downsampled = cv2.pyrDown(pyramid[-1])
            pyramid.append(downsampled)
        
        return pyramid
    
    def detect_edges(self, image: np.ndarray) -> np.ndarray:
        """Detect edges in image."""
        if image is None:
            return None
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        return edges
    
    def segment_image(self, image: np.ndarray, num_clusters: int = 3) -> np.ndarray:
        """Segment image using k-means clustering."""
        if image is None:
            return None
        
        # Reshape image for clustering
        if len(image.shape) == 3:
            pixels = image.reshape(-1, 3)
        else:
            pixels = image.reshape(-1, 1)
        
        # Convert to float32
        pixels = np.float32(pixels)
        
        # Apply k-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, num_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert back to image
        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        segmented = segmented.reshape(image.shape)
        
        return segmented
    
    def adjust_brightness_contrast(self, image: np.ndarray, alpha: float = 1.0, beta: int = 0) -> np.ndarray:
        """Adjust brightness and contrast of image."""
        if image is None:
            return None
        
        # Apply brightness and contrast adjustment
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        return adjusted
    
    def apply_gaussian_blur(self, image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """Apply Gaussian blur to image."""
        if image is None:
            return None
        
        blurred = cv2.GaussianBlur(image, kernel_size, 0)
        
        return blurred
    
    def apply_morphological_operations(self, image: np.ndarray, operation: str = 'open',
                                    kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """Apply morphological operations to image."""
        if image is None:
            return None
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        
        if operation == 'open':
            result = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            result = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'erode':
            result = cv2.erode(image, kernel)
        elif operation == 'dilate':
            result = cv2.dilate(image, kernel)
        else:
            result = image
        
        return result
    
    def get_image_info(self, image: np.ndarray) -> Dict[str, Any]:
        """Get information about image."""
        if image is None:
            return {}
        
        info = {
            'shape': image.shape,
            'dtype': str(image.dtype),
            'min_value': float(np.min(image)),
            'max_value': float(np.max(image)),
            'mean_value': float(np.mean(image)),
            'std_value': float(np.std(image))
        }
        
        if len(image.shape) == 3:
            info['channels'] = image.shape[2]
        else:
            info['channels'] = 1
        
        return info
