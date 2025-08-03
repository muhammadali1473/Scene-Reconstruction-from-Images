#!/usr/bin/env python3
"""
Streamlit app for Scene Image 3D Reconstruction Results
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import os
import json
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Scene Image - 3D Reconstruction",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_point_cloud_data():
    """Load point cloud data from the generated file."""
    try:
        point_cloud_file = "data/output/point_cloud.txt"
        if os.path.exists(point_cloud_file):
            # Read the point cloud data
            data = []
            with open(point_cloud_file, 'r') as f:
                lines = f.readlines()
                for line in lines[1:]:  # Skip header
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        data.append({
                            'X': float(parts[0]),
                            'Y': float(parts[1]),
                            'Z': float(parts[2]),
                            'R': int(float(parts[3])),  # Convert float to int
                            'G': int(float(parts[4])),  # Convert float to int
                            'B': int(float(parts[5]))   # Convert float to int
                        })
            return pd.DataFrame(data)
    except Exception as e:
        st.error(f"Error loading point cloud: {e}")
    return None

def load_mesh_data():
    """Load mesh data from the generated OBJ file."""
    try:
        mesh_file = "data/output/mesh.obj"
        if os.path.exists(mesh_file):
            vertices = []
            faces = []
            colors = []
            
            with open(mesh_file, 'r') as f:
                for line in f:
                    if line.startswith('v '):
                        parts = line.strip().split()
                        vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        if len(parts) > 4:
                            colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
                    elif line.startswith('f '):
                        parts = line.strip().split()
                        # OBJ faces are 1-indexed, convert to 0-indexed
                        faces.append([int(parts[1])-1, int(parts[2])-1, int(parts[3])-1])
            
            return {
                'vertices': np.array(vertices),
                'faces': np.array(faces),
                'colors': np.array(colors) if colors else None
            }
    except Exception as e:
        st.error(f"Error loading mesh: {e}")
    return None

def create_3d_point_cloud_plot(df):
    """Create 3D point cloud visualization."""
    if df is None or df.empty:
        return None
    
    fig = go.Figure()
    
    # Create color array
    colors = [f'rgb({row["R"]}, {row["G"]}, {row["B"]})' for _, row in df.iterrows()]
    
    fig.add_trace(go.Scatter3d(
        x=df['X'],
        y=df['Y'],
        z=df['Z'],
        mode='markers',
        marker=dict(
            size=8,
            color=colors,
            opacity=0.8
        ),
        name='3D Points',
        hovertemplate='<b>Point</b><br>' +
                     'X: %{x:.4f}<br>' +
                     'Y: %{y:.4f}<br>' +
                     'Z: %{z:.4f}<br>' +
                     '<extra></extra>'
    ))
    
    fig.update_layout(
        title="Generated 3D Point Cloud",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=800,
        height=600
    )
    
    return fig

def create_3d_mesh_plot(mesh_data):
    """Create 3D mesh visualization."""
    if mesh_data is None:
        return None
    
    fig = go.Figure()
    
    vertices = mesh_data['vertices']
    faces = mesh_data['faces']
    
    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        opacity=0.8,
        color='lightblue',
        name='3D Mesh'
    ))
    
    fig.update_layout(
        title="Generated 3D Mesh",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=800,
        height=600
    )
    
    return fig

def main():
    # Header
    st.title("🎯 Scene Image - 3D Reconstruction Results")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("📊 Pipeline Statistics")
    
    # Load data
    point_cloud_df = load_point_cloud_data()
    mesh_data = load_mesh_data()
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Input Images", "7")
    
    with col2:
        point_count = len(point_cloud_df) if point_cloud_df is not None else 0
        st.metric("3D Points Generated", point_count)
    
    with col3:
        vertex_count = len(mesh_data['vertices']) if mesh_data is not None else 0
        st.metric("Mesh Vertices", vertex_count)
    
    with col4:
        st.metric("Output Files", "4")
    
    # Pipeline stages
    st.sidebar.markdown("### 🎨 Pipeline Stages")
    stages = [
        ("📸 Image Processing", "Complete", "success"),
        ("📐 Camera Pose Estimation", "Complete", "success"),
        ("☁️ Point Cloud Generation", "Complete", "success"),
        ("🎨 Gaussian Splatting", "Complete", "success"),
        ("🔲 Mesh Generation", "Complete", "success"),
        ("🎨 Texture Mapping", "Complete", "success")
    ]
    
    for stage, status, color in stages:
        st.sidebar.markdown(f"**{stage}** - {status} ✅")
    
    # Main content
    st.markdown("## 📊 3D Reconstruction Visualizations")
    
    # Point Cloud Visualization
    if point_cloud_df is not None:
        st.subheader("📊 Real 3D Point Cloud")
        point_fig = create_3d_point_cloud_plot(point_cloud_df)
        if point_fig:
            st.plotly_chart(point_fig, use_container_width=True)
        
        # Point cloud statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("X Range", f"{point_cloud_df['X'].min():.4f} to {point_cloud_df['X'].max():.4f}")
        with col2:
            st.metric("Y Range", f"{point_cloud_df['Y'].min():.4f} to {point_cloud_df['Y'].max():.4f}")
        with col3:
            st.metric("Z Range", f"{point_cloud_df['Z'].min():.4f} to {point_cloud_df['Z'].max():.4f}")
    
    # Mesh Visualization
    if mesh_data is not None:
        st.subheader("🔲 3D Mesh Visualization")
        mesh_fig = create_3d_mesh_plot(mesh_data)
        if mesh_fig:
            st.plotly_chart(mesh_fig, use_container_width=True)
        
        # Mesh statistics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Vertices", len(mesh_data['vertices']))
        with col2:
            st.metric("Faces", len(mesh_data['faces']))
    
    # Generated Files
    st.markdown("## 📁 Generated Files")
    
    output_files = [
        ("point_cloud.txt", "3D point cloud data", "data/output/point_cloud.txt"),
        ("mesh.obj", "3D mesh file", "data/output/mesh.obj"),
        ("camera_poses.npy", "Camera position data", "data/output/camera_poses.npy"),
        ("splat_result.npz", "Gaussian splatting data", "data/output/splat_result.npz")
    ]
    
    for filename, description, filepath in output_files:
        col1, col2, col3 = st.columns([2, 3, 1])
        with col1:
            st.write(f"📄 **{filename}**")
        with col2:
            st.write(description)
        with col3:
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath)
                st.success(f"✅ {file_size} bytes")
            else:
                st.error("❌ Not found")
    
    # Data Preview
    if point_cloud_df is not None:
        st.markdown("## 📋 Point Cloud Data Preview")
        st.dataframe(point_cloud_df.head(10), use_container_width=True)
    
    # Technical Details
    st.markdown("## 🔧 Technical Details")
    
    tech_details = {
        "Pipeline Type": "Multi-view 3D Reconstruction",
        "Feature Detection": "SIFT/ORB",
        "Camera Pose Estimation": "Essential Matrix + RANSAC",
        "Point Cloud Generation": "Triangulation",
        "Mesh Generation": "Delaunay Triangulation",
        "Texture Mapping": "UV Projection",
        "Output Format": "OBJ + Point Cloud"
    }
    
    for key, value in tech_details.items():
        col1, col2 = st.columns([1, 3])
        with col1:
            st.write(f"**{key}:**")
        with col2:
            st.write(value)
    
    # Footer
    st.markdown("---")
    st.markdown("*Scene Image - Advanced 3D Scene Reconstruction Pipeline*")

if __name__ == "__main__":
    main() 