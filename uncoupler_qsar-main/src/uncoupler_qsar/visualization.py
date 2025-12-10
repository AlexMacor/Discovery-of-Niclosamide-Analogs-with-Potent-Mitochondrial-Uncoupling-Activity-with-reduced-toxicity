"""
Visualization utilities for QSAR modeling.

This module provides functions for creating publication-quality
visualizations for QSAR models, including model performance,
feature importance, applicability domain, and more.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import r2_score
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from adjustText import adjust_text

logger = logging.getLogger(__name__)

# Set global plotting style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_names: Optional[np.ndarray] = None,
    title: str = "Actual vs. Predicted",
    metrics: Optional[Dict[str, float]] = None,
    outlier_threshold: Optional[float] = None,
    show_identity_line: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (8, 8),
    save_path: Optional[str] = None,
    **kwargs
) -> plt.Figure:
    """
    Create a scatter plot of actual vs. predicted values.
    
    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted target values.
    sample_names : Optional[np.ndarray], default=None
        Array of sample names for annotations.
    title : str, default="Actual vs. Predicted"
        Plot title.
    metrics : Optional[Dict[str, float]], default=None
        Dictionary of performance metrics to display.
    outlier_threshold : Optional[float], default=None
        Threshold for highlighting outliers (absolute error).
    show_identity_line : bool, default=True
        Whether to show the identity line (y=x).
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(8, 8)
        Figure size.
    save_path : Optional[str], default=None
        Path to save the plot.
    **kwargs
        Additional keyword arguments for scatter plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create scatter plot
    scatter_kwargs = {
        "s": 80,  # Point size
        "alpha": 0.7,
        "c": np.abs(residuals),  # Color by residual magnitude
        "cmap": "viridis",
        "edgecolor": "white",
        "linewidth": 0.5
    }
    scatter_kwargs.update(kwargs)
    
    scatter = ax.scatter(y_true, y_pred, **scatter_kwargs)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Absolute Residual', fontweight='bold')
    
    # Set fixed limits for both axes
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    
    # Add identity line
    if show_identity_line:
        ax.plot(
            [-1.2, 1.2],
            [-1.2, 1.2],
            'r--',
            linewidth=2,
            alpha=0.7,
            label='Identity line (y=x)'
        )
    
    # Highlight outliers if threshold is provided
    if outlier_threshold is not None:
        outlier_mask = np.abs(residuals) > outlier_threshold
        if np.any(outlier_mask):
            ax.scatter(
                y_true[outlier_mask],
                y_pred[outlier_mask],
                s=120,
                facecolors='none',
                edgecolors='red',
                linewidth=2,
                label='Outliers'
            )
    
    # Add sample annotations if provided
    texts = []
    if sample_names is not None:
        for i, name in enumerate(sample_names):
            # Only annotate outliers if threshold is provided
            if outlier_threshold is None or np.abs(residuals[i]) > outlier_threshold:
                try:
                    # Just create texts for adjustText
                    text = ax.text(y_true[i], y_pred[i], name, fontsize=10, alpha=0.8)
                    texts.append(text)
                except:
                    # Fall back to regular annotations with offset
                    ax.annotate(
                        name,
                        (y_true[i], y_pred[i]),
                        xytext=(7, 7),  # Increased offset
                        textcoords='offset points',
                        fontsize=10,
                        alpha=0.8
                    )
        
        # Use adjustText to prevent overlaps if available
        if texts:
            try:
                from adjustText import adjust_text
                adjust_text(
                    texts,
                    arrowprops=dict(arrowstyle='->', color='gray', alpha=0.6),
                    expand_points=(2.0, 2.0),  # Increased spacing
                    force_points=(0.7, 0.7)
                )
            except ImportError:
                logger.warning("adjustText package not found. Text labels may overlap.")
    
    # Add metrics if provided
    if metrics is not None:
        metrics_text = ""
        if "r2" in metrics:
            metrics_text += f"R² = {metrics['r2']:.3f}\n"
        if "q2" in metrics:
            metrics_text += f"Q² = {metrics['q2']:.3f}\n"
        if "rmse" in metrics:
            metrics_text += f"RMSE = {metrics['rmse']:.3f}\n"
        if "mae" in metrics:
            metrics_text += f"MAE = {metrics['mae']:.3f}"
        
        # Add metrics as text box
        ax.text(
            0.05, 0.95,
            metrics_text,
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        )
    
    # Set labels and title
    ax.set_xlabel('Observed Values', fontweight='bold')
    ax.set_ylabel('Predicted Values', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add legend if identity line or outliers are shown
    if show_identity_line or (outlier_threshold is not None and np.any(outlier_mask)):
        ax.legend(loc='lower right', fontsize=13)
    
    # Grid and tight layout
    ax.grid(alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', which='major', labelsize=13)  # Larger tick labels
    
    # Add more padding
    plt.tight_layout(pad=2.0)
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_feature_importance(
    importance_values: np.ndarray,
    feature_names: np.ndarray,
    title: str = "Feature Importance",
    importance_type: str = "native",
    error_bars: Optional[np.ndarray] = None,
    top_n: Optional[int] = 10,
    horizontal: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    **kwargs
) -> plt.Figure:
    """
    Create a bar plot of feature importance.
    
    Parameters
    ----------
    importance_values : np.ndarray
        Feature importance values.
    feature_names : np.ndarray
        Array of feature names.
    title : str, default="Feature Importance"
        Plot title.
    importance_type : str, default="native"
        Type of importance values. Options: "native", "coefficient", "permutation".
    error_bars : Optional[np.ndarray], default=None
        Standard errors for importance values (e.g., from CV).
    top_n : Optional[int], default=10
        Number of top features to plot. If None, all features are plotted.
    horizontal : bool, default=True
        Whether to use horizontal bars.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    save_path : Optional[str], default=None
        Path to save the plot.
    **kwargs
        Additional keyword arguments for bar plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Ensure inputs are numpy arrays
    importance_values = np.asarray(importance_values)
    feature_names = np.asarray(feature_names)
    print(importance_values)
    print(feature_names)
    # breakpoint()
    
    # Check if importance_values and feature_names have the same length
    if len(importance_values) != len(feature_names):
        raise ValueError(f"Length mismatch: importance_values has {len(importance_values)} elements, but feature_names has {len(feature_names)}")
    
    # Sort features by importance
    idx = np.argsort(importance_values)
    if horizontal:
        idx = idx[::-1]  # Descending for horizontal bars
    
    if len(importance_values) == 1:
        # If only one feature, no need to sort or limit
        sorted_importances = importance_values
        sorted_names = feature_names
    else:
        # Limit to top_n features if specified
        if top_n is not None and top_n < len(feature_names):
            if horizontal:
                idx = idx[:top_n]
            else:
                idx = idx[-top_n:]
        
        # Extract sorted values
        sorted_importances = importance_values[idx]
        sorted_names = feature_names[idx]
    
    # Handle error bars if provided
    sorted_errors = None
    if error_bars is not None:
        error_bars = np.asarray(error_bars)
        sorted_errors = error_bars[idx]
    
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Create color map based on importance values
    norm = plt.Normalize(np.min(sorted_importances), np.max(sorted_importances))
    colors = plt.cm.viridis(norm(sorted_importances))
    
    # Set up bar plot keyword arguments
    bar_kwargs = {
        "color": colors,
        "edgecolor": "black",
        "linewidth": 0.8,  # Slightly thicker edges
        "alpha": 0.8
    }
    bar_kwargs.update(kwargs)
    
    # Create bar plot with more spacing between bars
    if horizontal:
        # For horizontal bars
        if sorted_errors is not None:
            bars = ax.barh(
                np.arange(len(sorted_names)),
                sorted_importances,
                xerr=sorted_errors,
                height=0.7,  # Increased height for more spacing
                **bar_kwargs
            )
        else:
            bars = ax.barh(
                np.arange(len(sorted_names)),
                sorted_importances,
                height=0.7,  # Increased height for more spacing
                **bar_kwargs
            )
        
        # Set y-ticks to feature names with larger font
        ax.set_yticks(np.arange(len(sorted_names)))
        ax.set_yticklabels(sorted_names, fontsize=13)
        
        # Add value labels
        for i, bar in enumerate(bars):
            # Only annotate if the bar has a positive width
            if bar.get_width() > 0:
                ax.text(
                    bar.get_width() + np.max(sorted_importances) * 0.02,  # Increased offset
                    bar.get_y() + bar.get_height() / 2,
                    f"{sorted_importances[i]:.3f}",
                    ha='left',
                    va='center',
                    fontsize=12  # Larger font size
                )
        
        # Set labels with larger font
        ax.set_xlabel('Importance', fontweight='bold', fontsize=16)
        ax.set_ylabel('Feature', fontweight='bold', fontsize=16)
        
        # Set fixed x-axis limits for horizontal bars with more space
        ax.set_xlim(0, 1.05)
        
    else:
        # For vertical bars
        if sorted_errors is not None:
            bars = ax.bar(
                np.arange(len(sorted_names)),
                sorted_importances,
                yerr=sorted_errors,
                width=0.7,  # Increased width for more spacing
                **bar_kwargs
            )
        else:
            bars = ax.bar(
                np.arange(len(sorted_names)),
                sorted_importances,
                width=0.7,  # Increased width for more spacing
                **bar_kwargs
            )
        
        # Set x-ticks to feature names with larger font
        ax.set_xticks(np.arange(len(sorted_names)))
        ax.set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=13)
        
        # Add value labels
        for i, bar in enumerate(bars):
            # Only annotate if the bar has a positive height
            if bar.get_height() > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + np.max(sorted_importances) * 0.02,  # Increased offset
                    f"{sorted_importances[i]:.3f}",
                    ha='center',
                    va='bottom',
                    fontsize=12  # Larger font size
                )
        
        # Set labels with larger font
        ax.set_xlabel('Feature', fontweight='bold', fontsize=16)
        ax.set_ylabel('Importance', fontweight='bold', fontsize=16)
        
        # Set fixed y-axis limits for vertical bars with more space
        ax.set_ylim(0, 1.05)
    
    # Label for importance type
    importance_label = {
        "native": "Feature Importance",
        "coefficient": "Coefficient Magnitude",
        "permutation": "Permutation Importance"
    }.get(importance_type, "Importance")
    
    # Add title and colorbar with larger font
    ax.set_title(title, fontweight='bold', fontsize=18, pad=25)
    
    # Add a colorbar with larger font
    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label(importance_label, fontweight='bold', fontsize=14)
    cbar.ax.tick_params(labelsize=12)  # Larger colorbar tick labels
    
    # Grid and tight layout
    ax.grid(alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', which='major', labelsize=13)  # Larger tick labels
    
    # Add more padding
    plt.tight_layout(pad=2.0)
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_chemical_space(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    method: str = "pca",
    n_components: int = 2,
    feature_names: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Chemical Space",
    save_path: Optional[str] = None,
    **kwargs
) -> Tuple[plt.Figure, Union[PCA, TSNE]]:
    """
    Create a 2D visualization of chemical space.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : Optional[np.ndarray], default=None
        Target values for coloring points.
    labels : Optional[np.ndarray], default=None
        Labels for data points.
    method : str, default="pca"
        Dimensionality reduction method. Options: "pca", "tsne".
    n_components : int, default=2
        Number of components for dimensionality reduction.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names (for PCA loadings).
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="Chemical Space"
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
    **kwargs
        Additional keyword arguments for scatter plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    reducer : Union[PCA, TSNE]
        Fitted dimensionality reduction object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Apply dimensionality reduction
    if method.lower() == "pca":
        reducer = PCA(n_components=n_components, random_state=42)
        X_reduced = reducer.fit_transform(X)
        
        # Calculate explained variance for each component
        explained_var = reducer.explained_variance_ratio_ * 100
        
        # Set axis labels with explained variance
        xlabel = f"Principal Component 1 ({explained_var[0]:.1f}%)"
        ylabel = f"Principal Component 2 ({explained_var[1]:.1f}%)" if n_components > 1 else ""
        
    elif method.lower() == "tsne":
        reducer = TSNE(n_components=n_components, random_state=42)
        X_reduced = reducer.fit_transform(X)
        
        # Set axis labels
        xlabel = "t-SNE Component 1"
        ylabel = "t-SNE Component 2" if n_components > 1 else ""
        
    else:
        raise ValueError(f"Unknown dimensionality reduction method: {method}")
    
    # Create scatter plot
    scatter_kwargs = {
        "s": 80,  # Point size
        "alpha": 0.7,
        "edgecolor": "white",
        "linewidth": 0.5
    }
    scatter_kwargs.update(kwargs)
    
    if y is not None:
        # Color by target values
        scatter = ax.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap="viridis", **scatter_kwargs)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Target Value', fontweight='bold')
    else:
        # Default coloring
        scatter = ax.scatter(X_reduced[:, 0], X_reduced[:, 1], **scatter_kwargs)
    
    # Add point labels if provided
    if labels is not None:
        for i, label in enumerate(labels):
            ax.annotate(
                label,
                (X_reduced[i, 0], X_reduced[i, 1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8,
                alpha=0.7
            )
    
    # For PCA, add loading vectors if feature names are provided
    if method.lower() == "pca" and feature_names is not None and n_components == 2:
        # Scale loadings for visualization
        pca_loadings = reducer.components_
        loading_scale = np.abs(X_reduced).max() / np.abs(pca_loadings).max() * 0.4  # Scale to 40% of plot
        
        # Show top influential features (based on loading magnitude)
        top_n = min(10, len(feature_names))  # Show at most 10 features
        loading_magnitudes = np.sum(pca_loadings**2, axis=0)
        top_indices = np.argsort(-loading_magnitudes)[:top_n]
        
        for i in top_indices:
            # Plot loading vector
            ax.arrow(
                0, 0,
                pca_loadings[0, i] * loading_scale,
                pca_loadings[1, i] * loading_scale,
                head_width=loading_scale * 0.05,
                head_length=loading_scale * 0.05,
                fc='red',
                ec='red',
                alpha=0.5
            )
            
            # Add feature name at the end of vector
            ax.text(
                pca_loadings[0, i] * loading_scale * 1.1,
                pca_loadings[1, i] * loading_scale * 1.1,
                feature_names[i],
                fontsize=8,
                ha='center',
                va='center',
                alpha=0.7
            )
    
    # Set labels and title
    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Set fixed axis limits
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    
    # Add grid
    ax.grid(alpha=0.3, linestyle='--')
    
    # Equal aspect ratio for better visualization
    ax.set_aspect('equal', adjustable='box')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig, reducer


def plot_applicability_domain(
    X_train: np.ndarray,
    X_test: np.ndarray,
    domain_info: Dict,
    inside_domain: np.ndarray,
    domain_values: np.ndarray,
    train_labels: Optional[np.ndarray] = None,
    test_labels: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Applicability Domain",
    dim_reduction: str = "pca",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize the applicability domain in chemical space.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training set feature matrix.
    X_test : np.ndarray
        Test set feature matrix.
    domain_info : Dict
        Applicability domain parameters.
    inside_domain : np.ndarray
        Boolean array indicating whether test compounds are inside the domain.
    domain_values : np.ndarray
        Array of distance/leverage values for test compounds.
    train_labels : Optional[np.ndarray], default=None
        Labels for training compounds.
    test_labels : Optional[np.ndarray], default=None
        Labels for test compounds.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="Applicability Domain"
        Plot title.
    dim_reduction : str, default="pca"
        Dimensionality reduction method for visualization.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Combine training and test data for dimensionality reduction
    X_combined = np.vstack([X_train, X_test])
    
    # Apply dimensionality reduction
    reducer = None
    if dim_reduction.lower() == "pca":
        reducer = PCA(n_components=2, random_state=42)
    elif dim_reduction.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown dimensionality reduction method: {dim_reduction}")
    
    X_reduced = reducer.fit_transform(X_combined)
    
    # Split reduced data back into training and test
    n_train = X_train.shape[0]
    X_train_reduced = X_reduced[:n_train]
    X_test_reduced = X_reduced[n_train:]
    
    # Create legend handles
    legend_handles = []
    
    # Plot training compounds
    train_scatter = ax.scatter(
        X_train_reduced[:, 0],
        X_train_reduced[:, 1],
        s=80,
        c='blue',
        marker='o',
        alpha=0.5,
        label='Training compounds'
    )
    legend_handles.append(train_scatter)
    
    # Plot test compounds (inside domain)
    if np.any(inside_domain):
        in_domain_scatter = ax.scatter(
            X_test_reduced[inside_domain, 0],
            X_test_reduced[inside_domain, 1],
            s=80,
            c='green',
            marker='^',
            alpha=0.7,
            label='Test (inside domain)'
        )
        legend_handles.append(in_domain_scatter)
    
    # Plot test compounds (outside domain)
    if np.any(~inside_domain):
        out_domain_scatter = ax.scatter(
            X_test_reduced[~inside_domain, 0],
            X_test_reduced[~inside_domain, 1],
            s=80,
            c='red',
            marker='x',
            alpha=0.7,
            label='Test (outside domain)'
        )
        legend_handles.append(out_domain_scatter)
    
    # Add point labels if provided
    if train_labels is not None:
        for i, label in enumerate(train_labels):
            ax.annotate(
                label,
                (X_train_reduced[i, 0], X_train_reduced[i, 1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8,
                alpha=0.5
            )
    
    if test_labels is not None:
        for i, label in enumerate(test_labels):
            ax.annotate(
                label,
                (X_test_reduced[i, 0], X_test_reduced[i, 1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8,
                alpha=0.7
            )
    
    # Set labels and title
    if dim_reduction.lower() == "pca":
        explained_var = reducer.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 ({explained_var[0]:.1f}%)", fontweight='bold')
        ax.set_ylabel(f"PC2 ({explained_var[1]:.1f}%)", fontweight='bold')
    else:
        ax.set_xlabel("Component 1", fontweight='bold')
        ax.set_ylabel("Component 2", fontweight='bold')
    
    # Set fixed axis limits
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    
    # Add domain method information to title
    domain_method = domain_info["method"].capitalize()
    ax.set_title(f"{title} ({domain_method} Method)", fontweight='bold', pad=20)
    
    # Add domain threshold information
    if domain_method.lower() == "leverage":
        threshold_info = f"Leverage threshold (h*) = {domain_info['h_star']:.3f}"
    elif domain_method.lower() == "distance":
        threshold_info = f"Distance threshold = {domain_info['threshold']:.3f}"
    elif domain_method.lower() == "probability":
        threshold_info = f"Mahalanobis threshold = {domain_info['threshold']:.3f}"
    else:
        threshold_info = "Domain threshold: Not available"
    
    # Add threshold information as text
    ax.text(
        0.05, 0.05,
        threshold_info,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    )
    
    # Add statistics about test compounds
    n_test = len(inside_domain)
    n_inside = np.sum(inside_domain)
    stats_info = f"Test compounds: {n_test}\nInside domain: {n_inside} ({n_inside/n_test*100:.1f}%)"
    
    ax.text(
        0.95, 0.05,
        stats_info,
        transform=ax.transAxes,
        fontsize=10,
        horizontalalignment='right',
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    )
    
    # Add legend
    ax.legend(handles=legend_handles, loc='upper right')
    
    # Add grid
    ax.grid(alpha=0.3, linestyle='--')
    
    # Equal aspect ratio for better visualization
    ax.set_aspect('equal', adjustable='box')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_y_randomization_test(
    y_rand_results: Dict,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Y-Randomization Test",
    metric: str = "q2",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize results of Y-randomization test.
    
    Parameters
    ----------
    y_rand_results : Dict
        Y-randomization test results from model.perform_y_randomization.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="Y-Randomization Test"
        Plot title.
    metric : str, default="q2"
        Metric to visualize. Options: "q2", "r2", "rmse", "mae".
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Extract data
    permutation_metrics = y_rand_results["permutation_metrics"]
    original_metrics = y_rand_results["original_metrics"]
    
    # Get metric values from all permutations
    random_values = [m[metric] for m in permutation_metrics]
    original_value = original_metrics[metric]
    
    # Create histogram of random values
    hist, bin_edges = np.histogram(random_values, bins=20)
    ax.hist(
        random_values,
        bins=20,
        alpha=0.6,
        color='skyblue',
        edgecolor='black',
        linewidth=0.5,
        label=f'Random models ({len(random_values)} permutations)'
    )
    
    # Add vertical line for original model
    ax.axvline(
        original_value,
        color='red',
        linestyle='--',
        linewidth=2,
        label=f'Original model ({metric} = {original_value:.3f})'
    )
    
    # Calculate p-value (proportion of random models better than original)
    if metric in ["q2", "r2", "ccc"]:
        # Higher is better
        p_value = np.mean(np.array(random_values) >= original_value)
        comparison = "≥"
    else:
        # Lower is better
        p_value = np.mean(np.array(random_values) <= original_value)
        comparison = "≤"
    
    # Format metric name for display
    metric_name = {
        "q2": "Q²",
        "r2": "R²",
        "rmse": "RMSE",
        "mae": "MAE",
        "ccc": "CCC"
    }.get(metric, metric)
    
    # Add p-value as text
    ax.text(
        0.95, 0.95,
        f"p-value = {p_value:.4f}\n(Prop. of random models with {metric_name} {comparison} {original_value:.3f})",
        transform=ax.transAxes,
        fontsize=10,
        ha='right',
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    )
    
    # Set labels and title
    ax.set_xlabel(f"{metric_name} Value", fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add grid and legend
    ax.grid(alpha=0.3, linestyle='--')
    ax.legend()
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_feature_correlation_matrix(
    X: np.ndarray,
    feature_names: np.ndarray,
    y: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (12, 10),
    mask_upper: bool = True,
    title: str = "Feature Correlation Matrix",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a heatmap of feature correlations.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    feature_names : np.ndarray
        Array of feature names.
    y : Optional[np.ndarray], default=None
        Target values (to include correlations with target).
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(12, 10)
        Figure size.
    mask_upper : bool, default=True
        Whether to mask the upper triangle of the matrix.
    title : str, default="Feature Correlation Matrix"
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Create correlation matrix
    if y is not None:
        # Include target in correlation matrix
        data = np.hstack([X, y.reshape(-1, 1)])
        names = np.append(feature_names, "Target")
    else:
        data = X
        names = feature_names
    
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(data, rowvar=False)
    
    # Convert to DataFrame for seaborn
    corr_df = pd.DataFrame(corr_matrix, columns=names, index=names)
    
    # Create mask for upper triangle
    if mask_upper:
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    else:
        mask = np.zeros_like(corr_matrix, dtype=bool)
    
    # Create heatmap
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    heatmap = sns.heatmap(
        corr_df,
        mask=mask,
        cmap=cmap,
        vmax=1,
        vmin=-1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        ax=ax
    )
    
    # Set title
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Rotate x labels if many features
    if len(names) > 10:
        plt.xticks(rotation=45, ha='right')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_best_feature_subsets(
    feature_subset_results: List[Dict],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (12, 8),
    title: str = "Performance of Feature Subsets",
    metric: str = "q2",
    train_metric: Optional[str] = "r2",
    annotate_features: bool = True,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize performance of different feature subset sizes.
    
    Parameters
    ----------
    feature_subset_results : List[Dict]
        List of dictionaries with feature subset results.
        Each dict should have keys: 'n_features', 'features', 'metrics'.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(12, 8)
        Figure size.
    title : str, default="Performance of Feature Subsets"
        Plot title.
    metric : str, default="q2"
        Main CV metric to visualize. Options: "q2", "r2", "rmse", "mae".
    train_metric : Optional[str], default="r2"
        Training metric to visualize. If None, only CV metric is shown.
    annotate_features : bool, default=True
        Whether to annotate feature lists for each subset.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Extract data
    n_features = [r["n_features"] for r in feature_subset_results]
    cv_values = [r["metrics"][metric] for r in feature_subset_results]
    
    if train_metric:
        train_values = [r["metrics"][train_metric] for r in feature_subset_results]
    
    # Create bar chart
    x = np.arange(len(n_features))
    width = 0.35
    
    # Plot bars
    if train_metric:
        ax.bar(x - width/2, train_values, width, label=f"{train_metric.upper()} (Training)", color="#3498db", alpha=0.7)
        ax.bar(x + width/2, cv_values, width, label=f"{metric.upper()} (CV)", color="#e74c3c", alpha=0.7)
        
        # Add value labels
        for i, val in enumerate(train_values):
            ax.text(i - width/2, val + 0.02, f"{val:.3f}", ha='center', va='bottom', fontsize=9)
        
        for i, val in enumerate(cv_values):
            ax.text(i + width/2, val + 0.02, f"{val:.3f}", ha='center', va='bottom', fontsize=9)
    else:
        ax.bar(x, cv_values, width, label=f"{metric.upper()} (CV)", color="#e74c3c", alpha=0.7)
        
        # Add value labels
        for i, val in enumerate(cv_values):
            ax.text(i, val + 0.02, f"{val:.3f}", ha='center', va='bottom', fontsize=9)
    
    # Set labels and title
    ax.set_xlabel('Number of Features', fontweight='bold')
    ax.set_ylabel(f"{metric.upper()} Value", fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Set x-ticks
    ax.set_xticks(x)
    ax.set_xticklabels(n_features)
    
    # Add legend
    ax.legend()
    
    # Add grid
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Annotate with feature names if requested
    if annotate_features:
        for i, result in enumerate(feature_subset_results):
            features = result.get("features", [])
            if features:
                # Format feature list as bullet points
                feature_str = "\n".join([f"• {f}" for f in features])
                
                # Add text box with feature names
                ax.annotate(
                    feature_str,
                    xy=(i, 0.02),
                    xytext=(0, -80),  # Offset text below x-axis
                    textcoords='offset points',
                    ha='center',
                    va='top',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.8)
                )
    
    # Add extra space at bottom for feature annotations
    if annotate_features:
        plt.subplots_adjust(bottom=0.3)
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def create_model_dashboard(
    results: Dict,
    output_path: str,
    feature_names: Optional[np.ndarray] = None,
    sample_names: Optional[np.ndarray] = None,
    title: str = "QSAR Model Dashboard"
) -> None:
    """
    Create a comprehensive PDF dashboard with multiple visualizations.
    
    Parameters
    ----------
    results : Dict
        Dictionary with model results.
    output_path : str
        Path to save the dashboard PDF.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    sample_names : Optional[np.ndarray], default=None
        Array of sample names.
    title : str, default="QSAR Model Dashboard"
        Title for the dashboard.
    """
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.gridspec as gridspec
    
    with PdfPages(output_path) as pdf:
        # Create cover page
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, title, ha='center', va='center', fontsize=24, fontweight='bold')
        ax.text(0.5, 0.4, f"Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", 
                ha='center', va='center', fontsize=14)
        
        # Add model information
        info_text = "Model Information:\n"
        if "algorithm" in results:
            info_text += f"Algorithm: {results['algorithm']}\n"
        if "n_features" in results:
            info_text += f"Number of Features: {results['n_features']}\n"
        if "cv_method" in results:
            info_text += f"Validation Method: {results['cv_method']}\n"
        if "metrics" in results:
            metrics = results["metrics"]
            if "q2" in metrics:
                info_text += f"Q² (CV): {metrics['q2']:.3f}\n"
            if "r2" in metrics:
                info_text += f"R² (Training): {metrics['r2']:.3f}\n"
            if "rmse" in metrics:
                info_text += f"RMSE (CV): {metrics['rmse']:.3f}\n"
        
        ax.text(0.5, 0.25, info_text, ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.axis('off')
        pdf.savefig(fig)
        plt.close(fig)
        
        # Page 1: Actual vs. Predicted Plot
        if "y_true" in results and "y_pred" in results:
            y_true = results["y_true"]
            y_pred = results["y_pred"]
            metrics = results.get("metrics", {})
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            
            plot_actual_vs_predicted(
                y_true, y_pred, 
                sample_names=sample_names,
                title="Actual vs. Predicted Values",
                metrics=metrics,
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 2: Feature Importance
        if "feature_importance" in results and feature_names is not None:
            importance = results["feature_importance"]
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            
            plot_feature_importance(
                importance.get("importance_values", importance.get("values", [])),
                importance.get("feature_names", importance.get("names", feature_names[importance.get("feature_indices", [])] if "feature_indices" in importance else feature_names)),
                title="Feature Importance",
                importance_type=importance.get("importance_type", importance.get("type", "native")),
                error_bars=importance.get("importance_std", importance.get("std", None)),
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 3: Feature Correlation Matrix
        if "X" in results and feature_names is not None:
            X = results["X"]
            y = results.get("y_true", None)
            
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111)
            
            plot_feature_correlation_matrix(
                X, feature_names, y=y,
                title="Feature Correlation Matrix",
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 4: Y-Randomization Test
        if "y_randomization" in results:
            y_rand = results["y_randomization"]
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            
            plot_y_randomization_test(
                y_rand,
                title="Y-Randomization Test",
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 5: Applicability Domain
        if "domain" in results and "X_train" in results and "X_test" in results:
            domain = results["domain"]
            X_train = results["X_train"]
            X_test = results["X_test"]
            inside_domain = results.get("inside_domain", np.ones(X_test.shape[0], dtype=bool))
            domain_values = results.get("domain_values", np.zeros(X_test.shape[0]))
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            
            plot_applicability_domain(
                X_train, X_test, domain, inside_domain, domain_values,
                title="Applicability Domain",
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 6: Chemical Space
        if "X" in results and feature_names is not None:
            X = results["X"]
            y = results.get("y_true", None)
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            
            plot_chemical_space(
                X, y, labels=sample_names,
                feature_names=feature_names,
                title="Chemical Space Visualization",
                ax=ax
            )
            
            pdf.savefig(fig)
            plt.close(fig)
    
    logger.info(f"Model dashboard saved to {output_path}")


def plot_ensemble_predictions(
    y_true: np.ndarray,
    ensemble_pred: np.ndarray,
    individual_preds: List[np.ndarray],
    algorithm_names: List[str],
    sample_names: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Ensemble Model Predictions",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize predictions from ensemble model and its components.
    
    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    ensemble_pred : np.ndarray
        Ensemble model predictions.
    individual_preds : List[np.ndarray]
        List of predictions from individual models.
    algorithm_names : List[str]
        Names of individual algorithms.
    sample_names : Optional[np.ndarray], default=None
        Array of sample names.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="Ensemble Model Predictions"
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Calculate metrics
    ensemble_r2 = r2_score(y_true, ensemble_pred)
    individual_r2 = [r2_score(y_true, pred) for pred in individual_preds]
    
    # Calculate error for each prediction
    ensemble_error = np.abs(y_true - ensemble_pred)
    individual_errors = [np.abs(y_true - pred) for pred in individual_preds]
    
    # Sort samples by ensemble error (ascending)
    sort_idx = np.argsort(ensemble_error)
    y_true_sorted = y_true[sort_idx]
    ensemble_pred_sorted = ensemble_pred[sort_idx]
    individual_preds_sorted = [pred[sort_idx] for pred in individual_preds]
    
    if sample_names is not None:
        sample_names_sorted = sample_names[sort_idx]
    
    # X-coordinates for bar chart
    x = np.arange(len(y_true))
    
    # Plot true values as connected points
    ax.plot(x, y_true_sorted, 'ko-', markersize=8, label='Observed', linewidth=1.5, alpha=0.7)
    
    # Plot individual model predictions as bars
    bar_width = 0.6 / len(individual_preds)
    
    for i, (pred, name, r2) in enumerate(zip(individual_preds_sorted, algorithm_names, individual_r2)):
        offset = -0.3 + (i + 0.5) * bar_width
        bars = ax.bar(x + offset, pred, bar_width, alpha=0.5, label=f'{name} (R² = {r2:.3f})')
    
    # Plot ensemble predictions as a thick red line
    ax.plot(x, ensemble_pred_sorted, 'r-', linewidth=2.5, label=f'Ensemble (R² = {ensemble_r2:.3f})')
    
    # Set x-ticks
    if sample_names is not None:
        # If many samples, show only a subset of names
        if len(sample_names) > 20:
            step = len(sample_names) // 10
            ax.set_xticks(x[::step])
            ax.set_xticklabels(sample_names_sorted[::step], rotation=45, ha='right')
        else:
            ax.set_xticks(x)
            ax.set_xticklabels(sample_names_sorted, rotation=45, ha='right')
    else:
        if len(y_true) > 20:
            step = len(y_true) // 10
            ax.set_xticks(x[::step])
        else:
            ax.set_xticks(x)
    
    # Set labels and title
    ax.set_xlabel('Compounds (sorted by ensemble prediction error)', fontweight='bold')
    ax.set_ylabel('Predicted/Observed Values', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add legend
    ax.legend(loc='upper right')
    
    # Add grid
    ax.grid(alpha=0.3, linestyle='--')
    
    # Adjust layout for long sample names
    if sample_names is not None:
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.2)
    else:
        plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig
       