"""
FRONTEND: UI COMPONENTS
-----------------------
Reusable UI components for Streamlit app.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np

def display_prediction_card(is_anomaly, score, raw_score):
    """
    Display prediction result card.
    
    Args:
        is_anomaly: Boolean indicating if anomaly detected
        score: Normalized anomaly score [0, 1]
        raw_score: Raw model output
    """
    if is_anomaly:
        st.error(f"🚨 **ANOMALY DETECTED** (Score: {score:.4f})")
    else:
        st.success(f"✅ **NORMAL** (Score: {score:.4f})")
    
    st.metric("Anomaly Score", f"{score:.4f}")
    st.metric("Raw Score", f"{raw_score:.4f}")

def plot_patch_scores(patch_scores, title="Patch-level Anomaly Scores"):
    """
    Plot patch-level scores as heatmap.
    
    Args:
        patch_scores: Array of patch scores
        title: Plot title
    """
    # Reshape to 2D grid (assuming square image)
    num_patches = len(patch_scores)
    grid_size = int(np.sqrt(num_patches))
    
    if grid_size * grid_size == num_patches:
        scores_2d = patch_scores.reshape(grid_size, grid_size)
        
        fig = go.Figure(data=go.Heatmap(
            z=scores_2d,
            colorscale='Jet',
            colorbar=dict(title="Anomaly Score")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Patch X",
            yaxis_title="Patch Y",
            width=600,
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Cannot plot heatmap: non-square patch grid")

def display_statistics(stats):
    """
    Display statistics in a formatted way.
    
    Args:
        stats: Dictionary of statistics
    """
    st.subheader("Statistics")
    
    for key, value in stats.items():
        if isinstance(value, float):
            st.metric(key.replace("_", " ").title(), f"{value:.4f}")
        else:
            st.text(f"{key.replace('_', ' ').title()}: {value}")

