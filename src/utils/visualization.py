"""
Visualization utilities for Scene Image project.
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import cv2
import os
from typing import List, Dict, Any, Optional, Tuple
import logging

class Visualizer:
    """
    Visualization utilities for 3D scene reconstruction.
    Modified to work without Open3D dependency.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Set matplotlib style
        plt.style.use('default')
        
    def visualize_point_cloud(self, points: np.ndarray, colors: Optional[np.ndarray] = None,
                            title: str = "3D Point Cloud", save_path: Optional[str] = None) -> go.Figure:
        """Visualize 3D point cloud using Plotly."""
        if len(points) == 0:
            self.logger.warning("No points to visualize")
            return go.Figure()
        
        # Prepare colors
        if colors is None:
            colors = np.random.randint(0, 255, (len(points), 3))
        elif len(colors) != len(points):
            colors = np.random.randint(0, 255, (len(points), 3))
        
        # Create scatter plot
        fig = go.Figure(data=[go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode='markers',
            marker=dict(
                size=2,
                color=colors,
                opacity=0.8
            ),
            name='Points'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='data'
            ),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Point cloud visualization saved to {save_path}")
        
        return fig
    
    def visualize_mesh(self, vertices: np.ndarray, faces: np.ndarray,
                      colors: Optional[np.ndarray] = None, title: str = "3D Mesh",
                      save_path: Optional[str] = None) -> go.Figure:
        """Visualize 3D mesh using Plotly."""
        if len(vertices) == 0 or len(faces) == 0:
            self.logger.warning("No mesh data to visualize")
            return go.Figure()
        
        # Prepare colors
        if colors is None:
            colors = np.random.randint(0, 255, (len(vertices), 3))
        elif len(colors) != len(vertices):
            colors = np.random.randint(0, 255, (len(vertices), 3))
        
        # Create mesh plot
        fig = go.Figure(data=[go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            colorbar_title='Vertex Colors',
            colorscale='Viridis',
            intensity=colors[:, 0],  # Use red channel as intensity
            opacity=0.8
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='data'
            ),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Mesh visualization saved to {save_path}")
        
        return fig
    
    def visualize_camera_trajectory(self, camera_poses: List[np.ndarray],
                                  title: str = "Camera Trajectory",
                                  save_path: Optional[str] = None) -> go.Figure:
        """Visualize camera trajectory."""
        if len(camera_poses) < 2:
            self.logger.warning("Need at least 2 camera poses for trajectory")
            return go.Figure()
        
        # Extract camera positions
        positions = []
        for pose in camera_poses:
            # Extract translation from pose matrix
            position = pose[:3, 3]
            positions.append(position)
        
        positions = np.array(positions)
        
        # Create trajectory plot
        fig = go.Figure(data=[go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode='lines+markers',
            line=dict(color='red', width=3),
            marker=dict(size=5, color='blue'),
            name='Camera Trajectory'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='data'
            ),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Camera trajectory saved to {save_path}")
        
        return fig
    
    def visualize_image_sequence(self, images: List[np.ndarray], titles: Optional[List[str]] = None,
                               save_path: Optional[str] = None) -> go.Figure:
        """Visualize a sequence of images."""
        if not images:
            self.logger.warning("No images to visualize")
            return go.Figure()
        
        n_images = len(images)
        cols = min(3, n_images)
        rows = (n_images + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=titles if titles else [f"Image {i+1}" for i in range(n_images)]
        )
        
        for i, img in enumerate(images):
            row = i // cols + 1
            col = i % cols + 1
            
            # Convert BGR to RGB if needed
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            
            fig.add_trace(
                go.Image(z=img_rgb, name=f"Image {i+1}"),
                row=row, col=col
            )
        
        fig.update_layout(
            title="Image Sequence",
            width=300 * cols,
            height=200 * rows
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Image sequence saved to {save_path}")
        
        return fig
    
    def visualize_feature_matches(self, img1: np.ndarray, img2: np.ndarray,
                                points1: np.ndarray, points2: np.ndarray,
                                matches: List[cv2.DMatch], title: str = "Feature Matches",
                                save_path: Optional[str] = None) -> go.Figure:
        """Visualize feature matches between two images."""
        # Create a combined image
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        combined_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        combined_img[:h1, :w1] = img1
        combined_img[:h2, w1:w1+w2] = img2
        
        # Draw matches
        for match in matches:
            pt1 = tuple(map(int, points1[match.queryIdx]))
            pt2 = tuple(map(int, points2[match.trainIdx]))
            pt2 = (pt2[0] + w1, pt2[1])  # Adjust for combined image
            
            cv2.line(combined_img, pt1, pt2, (0, 255, 0), 1)
            cv2.circle(combined_img, pt1, 3, (255, 0, 0), -1)
            cv2.circle(combined_img, pt2, 3, (0, 0, 255), -1)
        
        # Create plot
        fig = go.Figure(data=[go.Image(z=combined_img)])
        fig.update_layout(
            title=title,
            width=800,
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Feature matches saved to {save_path}")
        
        return fig
    
    def visualize_depth_map(self, depth_map: np.ndarray, title: str = "Depth Map",
                          save_path: Optional[str] = None) -> go.Figure:
        """Visualize depth map."""
        fig = go.Figure(data=[go.Heatmap(
            z=depth_map,
            colorscale='Viridis',
            name='Depth'
        )])
        
        fig.update_layout(
            title=title,
            width=600,
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Depth map saved to {save_path}")
        
        return fig
    
    def visualize_comparison(self, original: np.ndarray, processed: np.ndarray,
                           title: str = "Before vs After", save_path: Optional[str] = None) -> go.Figure:
        """Visualize before/after comparison."""
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Original", "Processed"])
        
        # Convert BGR to RGB if needed
        if len(original.shape) == 3 and original.shape[2] == 3:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        else:
            original_rgb = original
            
        if len(processed.shape) == 3 and processed.shape[2] == 3:
            processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        else:
            processed_rgb = processed
        
        fig.add_trace(go.Image(z=original_rgb, name="Original"), row=1, col=1)
        fig.add_trace(go.Image(z=processed_rgb, name="Processed"), row=1, col=2)
        
        fig.update_layout(
            title=title,
            width=800,
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Comparison saved to {save_path}")
        
        return fig
    
    def plot_statistics(self, stats: Dict[str, Any], title: str = "Processing Statistics",
                       save_path: Optional[str] = None) -> go.Figure:
        """Plot processing statistics."""
        # Create bar chart
        keys = list(stats.keys())
        values = list(stats.values())
        
        fig = go.Figure(data=[go.Bar(
            x=keys,
            y=values,
            text=values,
            textposition='auto',
        )])
        
        fig.update_layout(
            title=title,
            xaxis_title="Metric",
            yaxis_title="Value",
            width=600,
            height=400
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Statistics saved to {save_path}")
        
        return fig
    
    def create_dashboard(self, point_cloud: Optional[Dict[str, Any]] = None,
                        mesh: Optional[Dict[str, Any]] = None,
                        camera_poses: Optional[List[np.ndarray]] = None,
                        images: Optional[List[np.ndarray]] = None,
                        save_path: Optional[str] = None) -> go.Figure:
        """Create a comprehensive dashboard with multiple visualizations."""
        # Create subplots
        n_plots = sum([
            point_cloud is not None,
            mesh is not None,
            camera_poses is not None,
            images is not None
        ])
        
        if n_plots == 0:
            self.logger.warning("No data provided for dashboard")
            return go.Figure()
        
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"type": "scene"}, {"type": "scene"}],
                   [{"type": "scene"}, {"type": "image"}]],
            subplot_titles=["Point Cloud", "Mesh", "Camera Trajectory", "Images"]
        )
        
        # Add point cloud
        if point_cloud is not None:
            points = point_cloud.get("points", np.array([]))
            colors = point_cloud.get("colors", None)
            if len(points) > 0:
                fig.add_trace(
                    go.Scatter3d(
                        x=points[:, 0], y=points[:, 1], z=points[:, 2],
                        mode='markers', marker=dict(size=1, color=colors),
                        name="Point Cloud"
                    ),
                    row=1, col=1
                )
        
        # Add mesh
        if mesh is not None:
            vertices = mesh.get("vertices", np.array([]))
            faces = mesh.get("faces", np.array([]))
            if len(vertices) > 0 and len(faces) > 0:
                fig.add_trace(
                    go.Mesh3d(
                        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                        name="Mesh"
                    ),
                    row=1, col=2
                )
        
        # Add camera trajectory
        if camera_poses is not None and len(camera_poses) > 1:
            positions = [pose[:3, 3] for pose in camera_poses]
            positions = np.array(positions)
            fig.add_trace(
                go.Scatter3d(
                    x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
                    mode='lines+markers', name="Camera Trajectory"
                ),
                row=2, col=1
            )
        
        # Add images
        if images is not None and len(images) > 0:
            img = images[0]  # Show first image
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            fig.add_trace(
                go.Image(z=img_rgb, name="Input Image"),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Scene Reconstruction Dashboard",
            width=1200,
            height=800
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Dashboard saved to {save_path}")
        
        return fig
    
    def save_visualization(self, fig: go.Figure, filepath: str) -> bool:
        """Save visualization to file."""
        try:
            fig.write_html(filepath)
            self.logger.info(f"Visualization saved to {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save visualization: {e}")
            return False
    
    def show_visualization(self, fig: go.Figure, show_in_browser: bool = True) -> None:
        """Show visualization."""
        if show_in_browser:
            fig.show()
        else:
            # For non-interactive environments, just log
            self.logger.info("Visualization created (use show_in_browser=True to display)")
