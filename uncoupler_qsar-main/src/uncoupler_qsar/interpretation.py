"""
Model interpretation tools for QSAR analysis.

This module provides functions for interpreting model predictions
and relating them to chemical/biological mechanisms.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.utils import check_random_state
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP package not available. SHAP-based interpretations will not work.")


def calculate_permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[np.ndarray] = None,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = -1
) -> Dict:
    """
    Calculate permutation importance for features.
    
    Parameters
    ----------
    model : Any
        Fitted model with predict method.
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target values.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    n_repeats : int, default=10
        Number of times to permute each feature.
    random_state : int, default=42
        Random seed for reproducibility.
    n_jobs : int, default=-1
        Number of jobs to run in parallel.
        
    Returns
    -------
    result : Dict
        Dictionary with permutation importance results.
    """
    # Run permutation importance
    perm_importance = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs
    )
    
    # Get feature names
    if feature_names is None:
        feature_names = np.array([f"Feature_{i}" for i in range(X.shape[1])])
    
    # Sort features by importance
    sorted_idx = perm_importance.importances_mean.argsort()[::-1]
    
    # Create result dictionary
    result = {
        "importance_values": perm_importance.importances_mean[sorted_idx],
        "importance_std": perm_importance.importances_std[sorted_idx],
        "feature_names": feature_names[sorted_idx],
        "feature_indices": sorted_idx,
        "importance_type": "permutation"
    }
    
    return result


def calculate_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[np.ndarray] = None,
    background_samples: Optional[np.ndarray] = None,
    n_background: int = 100,
    random_state: int = 42
) -> Dict:
    """
    Calculate SHAP values for model interpretation.
    
    Parameters
    ----------
    model : Any
        Fitted model.
    X : np.ndarray
        Feature matrix.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    background_samples : Optional[np.ndarray], default=None
        Background samples for SHAP explainer.
    n_background : int, default=100
        Number of background samples to use if background_samples is None.
    random_state : int, default=42
        Random seed for reproducibility.
        
    Returns
    -------
    result : Dict
        Dictionary with SHAP results.
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP package is required for this function")
    
    # Get feature names
    if feature_names is None:
        feature_names = np.array([f"Feature_{i}" for i in range(X.shape[1])])
    
    # Prepare background samples
    if background_samples is None:
        # Use a subset of X as background
        rng = check_random_state(random_state)
        if n_background < X.shape[0]:
            background_idx = rng.choice(X.shape[0], size=n_background, replace=False)
            background = X[background_idx]
        else:
            background = X
    else:
        background = background_samples
    
    # Create explainer based on model type
    explainer = None
    
    try:
        # Try TreeExplainer for tree-based models
        if hasattr(model, "estimators_") or hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model, background)
        # Try KernelExplainer for other models
        else:
            # For non-tree models, use KernelExplainer which is slower but more general
            predict_fn = model.predict if hasattr(model, "predict") else model
            explainer = shap.KernelExplainer(predict_fn, background)
    except Exception as e:
        logger.warning(f"Error creating SHAP explainer: {str(e)}")
        # Fallback to KernelExplainer
        predict_fn = model.predict if hasattr(model, "predict") else model
        explainer = shap.KernelExplainer(predict_fn, background)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(X)
    
    # SHAP values might be nested for some models
    if isinstance(shap_values, list) and len(shap_values) == 1:
        shap_values = shap_values[0]
    
    # Calculate mean absolute SHAP values for each feature
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    
    # Sort features by importance
    sorted_idx = mean_abs_shap.argsort()[::-1]
    
    # Create result dictionary
    result = {
        "shap_values": shap_values,
        "explainer": explainer,
        "importance_values": mean_abs_shap[sorted_idx],
        "feature_names": feature_names[sorted_idx],
        "feature_indices": sorted_idx,
        "importance_type": "shap",
        "background": background
    }
    
    return result


def plot_shap_summary(
    shap_result: Dict,
    X: np.ndarray,
    max_display: int = 20,
    plot_type: str = "bar",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "SHAP Feature Importance",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a SHAP summary plot.
    
    Parameters
    ----------
    shap_result : Dict
        Dictionary with SHAP results from calculate_shap_values.
    X : np.ndarray
        Feature matrix used to calculate SHAP values.
    max_display : int, default=20
        Maximum number of features to display.
    plot_type : str, default="bar"
        Type of plot. Options: "bar", "beeswarm", "violin", "heatmap".
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="SHAP Feature Importance"
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP package is required for this function")
    
    # Extract SHAP values and feature names
    shap_values = shap_result["shap_values"]
    feature_names = shap_result["feature_names"]
    
    # Create figure and axes if not provided
    if ax is None:
        plt.figure(figsize=figsize)
    else:
        plt.sca(ax)
    
    # Create SHAP plot based on type
    if plot_type == "bar":
        shap.summary_plot(
            shap_values, 
            X,
            feature_names=feature_names,
            max_display=max_display,
            plot_type="bar",
            show=False
        )
    elif plot_type == "beeswarm":
        shap.summary_plot(
            shap_values, 
            X,
            feature_names=feature_names,
            max_display=max_display,
            plot_type="dot",
            show=False
        )
    elif plot_type == "violin":
        shap.summary_plot(
            shap_values, 
            X,
            feature_names=feature_names,
            max_display=max_display,
            plot_type="violin",
            show=False
        )
    elif plot_type == "heatmap":
        # Sort instances by prediction
        if hasattr(shap_result, "expected_value"):
            # For models with a baseline value
            expected_value = shap_result["explainer"].expected_value
            if isinstance(expected_value, list):
                expected_value = expected_value[0]
            predictions = np.sum(shap_values, axis=1) + expected_value
        else:
            # Sort by average SHAP value
            predictions = np.sum(shap_values, axis=1)
        
        sort_idx = np.argsort(predictions)
        
        # Create heatmap
        plt.imshow(
            shap_values[sort_idx][:, :max_display],
            aspect='auto',
            cmap='RdBu_r',
            interpolation='nearest'
        )
        plt.colorbar(label='SHAP Value')
        plt.yticks([])
        plt.xticks(
            np.arange(min(max_display, len(feature_names))),
            feature_names[:max_display],
            rotation=45,
            ha='right'
        )
    else:
        raise ValueError(f"Unknown plot type: {plot_type}")
    
    # Set title
    plt.title(title, fontweight='bold', pad=20)
    
    # Get current figure
    fig = plt.gcf()
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_shap_dependence(
    shap_result: Dict,
    X: np.ndarray,
    feature_idx: int,
    interaction_idx: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: Optional[str] = None,
    colorbar_label: str = "Feature Value",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a SHAP dependence plot for a specific feature.
    
    Parameters
    ----------
    shap_result : Dict
        Dictionary with SHAP results from calculate_shap_values.
    X : np.ndarray
        Feature matrix used to calculate SHAP values.
    feature_idx : int
        Index of the feature to plot.
    interaction_idx : Optional[int], default=None
        Index of the interaction feature.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : Optional[str], default=None
        Plot title.
    colorbar_label : str, default="Feature Value"
        Label for the colorbar.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP package is required for this function")
    
    # Extract SHAP values and feature names
    shap_values = shap_result["shap_values"]
    feature_names = shap_result["feature_names"]
    
    # Check feature index
    if feature_idx >= X.shape[1]:
        raise ValueError(f"Feature index {feature_idx} out of range (0-{X.shape[1]-1})")
    
    # Get feature name
    feature_name = feature_names[feature_idx] if feature_idx < len(feature_names) else f"Feature_{feature_idx}"
    
    # Set title if not provided
    if title is None:
        if interaction_idx is None:
            title = f"SHAP Dependence Plot for {feature_name}"
        else:
            interaction_name = feature_names[interaction_idx] if interaction_idx < len(feature_names) else f"Feature_{interaction_idx}"
            title = f"SHAP Dependence Plot for {feature_name} (interaction: {interaction_name})"
    
    # Create figure and axes if not provided
    if ax is None:
        plt.figure(figsize=figsize)
    else:
        plt.sca(ax)
    
    # Create SHAP dependence plot
    if interaction_idx is None:
        shap.dependence_plot(
            feature_idx,
            shap_values,
            X,
            feature_names=feature_names,
            show=False
        )
    else:
        shap.dependence_plot(
            (feature_idx, interaction_idx),
            shap_values,
            X,
            feature_names=feature_names,
            show=False
        )
    
    # Set title
    plt.title(title, fontweight='bold', pad=20)
    
    # Get current figure
    fig = plt.gcf()
    
    # Update colorbar label
    if plt.colorbar:
        cbar = plt.gcf().axes[-1]  # Last axes should be the colorbar
        cbar.set_ylabel(colorbar_label, fontweight='bold')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_partial_dependence(
    model: Any,
    X: np.ndarray,
    feature_idx: Union[int, List[int]],
    feature_names: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    n_points: int = 50,
    centered: bool = True,
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a partial dependence plot for one or two features.
    
    Parameters
    ----------
    model : Any
        Fitted model with predict method.
    X : np.ndarray
        Feature matrix.
    feature_idx : Union[int, List[int]]
        Index or indices of features to plot.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    n_points : int, default=50
        Number of points to evaluate.
    centered : bool, default=True
        Whether to center the plot at the mean prediction.
    title : Optional[str], default=None
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    from sklearn.inspection import partial_dependence
    
    # Get feature names
    if feature_names is None:
        feature_names = np.array([f"Feature_{i}" for i in range(X.shape[1])])
    
    # Convert feature_idx to list if it's a single index
    if isinstance(feature_idx, int):
        feature_idx = [feature_idx]
    
    # Check feature indices
    for idx in feature_idx:
        if idx >= X.shape[1]:
            raise ValueError(f"Feature index {idx} out of range (0-{X.shape[1]-1})")
    
    # Get feature names
    if len(feature_idx) == 1:
        feature_name = feature_names[feature_idx[0]] if feature_idx[0] < len(feature_names) else f"Feature_{feature_idx[0]}"
    else:
        feature_name_1 = feature_names[feature_idx[0]] if feature_idx[0] < len(feature_names) else f"Feature_{feature_idx[0]}"
        feature_name_2 = feature_names[feature_idx[1]] if feature_idx[1] < len(feature_names) else f"Feature_{feature_idx[1]}"
    
    # Set title if not provided
    if title is None:
        if len(feature_idx) == 1:
            title = f"Partial Dependence Plot for {feature_name}"
        else:
            title = f"Partial Dependence Plot for {feature_name_1} and {feature_name_2}"
    
    # Create figure and axes if not provided
    if ax is None:
        if len(feature_idx) == 2:  # 2D plot needs a 3D axis
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Calculate partial dependence
    if hasattr(model, "predict_proba"):
        # For classifiers
        pdp = partial_dependence(
            model, X, feature_idx, 
            kind='average', grid_resolution=n_points, 
            method='brute'
        )
    else:
        # For regressors
        pdp = partial_dependence(
            model, X, feature_idx, 
            kind='average', grid_resolution=n_points, 
            method='brute'
        )
    
    # Get grid values and PDP values
    pd_values = pdp['average']
    pd_grid = pdp['values']
    
    # Center values if requested
    if centered and len(feature_idx) == 1:
        mean_prediction = np.mean(model.predict(X))
        pd_values = pd_values - mean_prediction
    
    # Create plot
    if len(feature_idx) == 1:
        # 1D partial dependence plot
        ax.plot(pd_grid[0], pd_values[0], '-', color='blue', linewidth=2.5)
        
        # Add scatter of actual data points
        x_values = X[:, feature_idx[0]]
        y_pred = model.predict(X)
        
        # Jitter y_pred values slightly for better visualization
        jitter = (max(y_pred) - min(y_pred)) * 0.02
        y_jittered = y_pred + np.random.normal(0, jitter, size=len(y_pred))
        
        # Plot actual points
        ax.scatter(x_values, y_jittered, alpha=0.3, edgecolor='none')
        
        # Set labels
        ax.set_xlabel(feature_name, fontweight='bold')
        if centered:
            ax.set_ylabel('Centered Prediction', fontweight='bold')
        else:
            ax.set_ylabel('Prediction', fontweight='bold')
        
    else:
        # 2D partial dependence plot
        X1, X2 = np.meshgrid(pd_grid[0], pd_grid[1])
        
        # Reshape PDP values for 2D plot
        Z = pd_values.reshape(len(pd_grid[1]), len(pd_grid[0]))
        
        # Create surface plot
        surf = ax.plot_surface(
            X1, X2, Z,
            cmap='viridis',
            linewidth=0,
            antialiased=True,
            alpha=0.8
        )
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.6, aspect=10, label='Prediction')
        
        # Set labels
        ax.set_xlabel(feature_name_1, fontweight='bold')
        ax.set_ylabel(feature_name_2, fontweight='bold')
        if centered:
            ax.set_zlabel('Centered Prediction', fontweight='bold')
        else:
            ax.set_zlabel('Prediction', fontweight='bold')
    
    # Set title
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(alpha=0.3, linestyle='--')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def analyze_model_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X: np.ndarray,
    feature_names: Optional[np.ndarray] = None,
    sample_names: Optional[np.ndarray] = None,
    threshold: Optional[float] = None
) -> Dict:
    """
    Analyze model prediction errors and their relation to features.
    
    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted target values.
    X : np.ndarray
        Feature matrix.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    sample_names : Optional[np.ndarray], default=None
        Array of sample names.
    threshold : Optional[float], default=None
        Threshold for defining outliers (absolute error).
        
    Returns
    -------
    result : Dict
        Dictionary with error analysis results.
    """
    # Get feature names
    if feature_names is None:
        feature_names = np.array([f"Feature_{i}" for i in range(X.shape[1])])
    
    # Calculate errors
    errors = y_true - y_pred
    abs_errors = np.abs(errors)
    
    # Set threshold for outliers if not provided
    if threshold is None:
        # Use 1.5 * IQR rule
        q1 = np.percentile(abs_errors, 25)
        q3 = np.percentile(abs_errors, 75)
        iqr = q3 - q1
        threshold = q3 + 1.5 * iqr
    
    # Identify outliers
    outlier_mask = abs_errors > threshold
    outlier_indices = np.where(outlier_mask)[0]
    
    # Identify under-predictions and over-predictions
    under_pred_mask = errors > 0
    over_pred_mask = errors < 0
    
    # Calculate feature correlations with errors
    error_corr = np.array([np.corrcoef(X[:, i], errors)[0, 1] for i in range(X.shape[1])])
    abs_error_corr = np.array([np.corrcoef(X[:, i], abs_errors)[0, 1] for i in range(X.shape[1])])
    
    # Sort features by absolute correlation with errors
    abs_corr_sorted_idx = np.argsort(-np.abs(error_corr))
    
    # Create list of top correlated features
    top_correlations = []
    for idx in abs_corr_sorted_idx:
        top_correlations.append({
            "feature": feature_names[idx],
            "correlation": error_corr[idx],
            "abs_correlation": abs_error_corr[idx]
        })
    
    # Create dataframe of outliers
    outlier_info = []
    for idx in outlier_indices:
        info = {
            "index": idx,
            "true_value": y_true[idx],
            "predicted_value": y_pred[idx],
            "error": errors[idx],
            "abs_error": abs_errors[idx]
        }
        
        # Add sample name if available
        if sample_names is not None and idx < len(sample_names):
            info["sample"] = sample_names[idx]
        
        # Add feature values for this outlier
        for i, feat_name in enumerate(feature_names):
            info[feat_name] = X[idx, i]
        
        outlier_info.append(info)
    
    # Create result dictionary
    result = {
        "errors": errors,
        "abs_errors": abs_errors,
        "threshold": threshold,
        "outlier_mask": outlier_mask,
        "under_pred_mask": under_pred_mask,
        "over_pred_mask": over_pred_mask,
        "feature_error_correlation": error_corr,
        "feature_abs_error_correlation": abs_error_corr,
        "top_correlations": top_correlations,
        "outlier_info": outlier_info
    }
    
    return result


def plot_error_correlation(
    error_analysis: Dict,
    feature_names: Optional[np.ndarray] = None,
    top_n: int = 10,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Feature Correlation with Prediction Errors",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot correlation between features and prediction errors.
    
    Parameters
    ----------
    error_analysis : Dict
        Dictionary with error analysis results.
    feature_names : Optional[np.ndarray], default=None
        Array of feature names.
    top_n : int, default=10
        Number of top features to display.
    ax : Optional[plt.Axes], default=None
        Axes object to plot on.
    figsize : Tuple[int, int], default=(10, 8)
        Figure size.
    title : str, default="Feature Correlation with Prediction Errors"
        Plot title.
    save_path : Optional[str], default=None
        Path to save the plot.
        
    Returns
    -------
    fig : plt.Figure
        Figure object.
    """
    # Extract data
    error_corr = error_analysis["feature_error_correlation"]
    
    # Get feature names
    if feature_names is None:
        if "top_correlations" in error_analysis:
            feature_names = np.array([corr["feature"] for corr in error_analysis["top_correlations"]])
        else:
            feature_names = np.array([f"Feature_{i}" for i in range(len(error_corr))])
    
    # Sort features by absolute correlation
    sorted_idx = np.argsort(-np.abs(error_corr))
    sorted_names = feature_names[sorted_idx]
    sorted_corr = error_corr[sorted_idx]
    
    # Limit to top_n features
    if top_n is not None and top_n < len(sorted_names):
        sorted_names = sorted_names[:top_n]
        sorted_corr = sorted_corr[:top_n]
    
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Create colormap based on correlation sign
    colors = ['red' if c < 0 else 'blue' for c in sorted_corr]
    
    # Create horizontal bar plot
    bars = ax.barh(np.arange(len(sorted_names)), sorted_corr, color=colors, alpha=0.7)
    
    # Add value labels
    for i, bar in enumerate(bars):
        ax.text(
            bar.get_width() + 0.01 if bar.get_width() >= 0 else bar.get_width() - 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{sorted_corr[i]:.3f}",
            va='center',
            color='black' if abs(sorted_corr[i]) < 0.5 else 'white'
        )
    
    # Set labels and title
    ax.set_yticks(np.arange(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Correlation with Prediction Error', fontweight='bold')
    ax.set_ylabel('Feature', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Add zero line
    ax.axvline(0, color='black', linestyle='-', alpha=0.3)
    
    # Add correlation interpretation
    ax.text(
        0.98, 0.02,
        "Negative correlation: Over-prediction when feature is high\nPositive correlation: Under-prediction when feature is high",
        transform=ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    )
    
    # Add grid
    ax.grid(alpha=0.3, linestyle='--')
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def create_mechanism_interpretation(
    importance_values: np.ndarray,
    feature_names: np.ndarray,
    mechanism_mapping: Optional[Dict[str, str]] = None,
    model_type: str = "regression"
) -> pd.DataFrame:
    """
    Create a mechanistic interpretation of feature importance.
    
    Parameters
    ----------
    importance_values : np.ndarray
        Feature importance values.
    feature_names : np.ndarray
        Array of feature names.
    mechanism_mapping : Optional[Dict[str, str]], default=None
        Dictionary mapping feature names to mechanisms.
    model_type : str, default="regression"
        Type of model. Options: "regression", "classification".
        
    Returns
    -------
    mech_df : pd.DataFrame
        DataFrame with mechanistic interpretation.
    """
    # Create DataFrame with feature importance
    mech_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })
    
    # Sort by importance
    mech_df = mech_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    
    # Add mechanism column if mapping is provided
    if mechanism_mapping is not None:
        mech_df["Mechanism"] = mech_df["Feature"].map(mechanism_mapping).fillna("Unknown")
    
    # Add interpretation column
    if model_type == "regression":
        # Create interpretation strings properly
        interpretations = []
        for v in mech_df["Importance"]:
            if v > 0:
                interpretations.append("Higher values predict increased activity")
            else:
                interpretations.append("Higher values predict decreased activity")
        mech_df["Interpretation"] = interpretations
    else:
        # Create interpretation strings properly
        interpretations = []
        for v in mech_df["Importance"]:
            if v > 0:
                interpretations.append("Higher values predict positive class")
            else:
                interpretations.append("Higher values predict negative class")
        mech_df["Interpretation"] = interpretations
    
    # Add normalized importance (percentage)
    total_importance = np.sum(np.abs(mech_df["Importance"]))
    if total_importance > 0:
        mech_df["Importance_pct"] = 100 * np.abs(mech_df["Importance"]) / total_importance
    else:
        mech_df["Importance_pct"] = 0
    
    # Add cumulative importance
    mech_df["Cumulative_pct"] = mech_df["Importance_pct"].cumsum()
    
    return mech_df