"""
Validation utilities for QSAR modeling.

This module provides functions for model validation, including
cross-validation, Y-randomization, and applicability domain.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union, Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, LeaveOneOut, RepeatedKFold

logger = logging.getLogger(__name__)


def perform_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseEstimator],
    feature_selector: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_repeats: int = 10,
    use_loocv: bool = False,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Perform nested cross-validation for model validation.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target values.
    model_factory : Callable[[], BaseEstimator]
        Function that returns a new model instance.
    feature_selector : Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]], default=None
        Function that takes X and y and returns selected indices.
    n_outer_folds : int, default=5
        Number of folds for outer CV.
    n_inner_folds : int, default=5
        Number of folds for inner CV.
    n_repeats : int, default=10
        Number of repetitions for repeated CV.
    use_loocv : bool, default=False
        Whether to use leave-one-out CV for outer loop.
    random_state : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=True
        Whether to print progress.
        
    Returns
    -------
    result : Dict
        Dictionary with nested CV results.
    """
    from .data import create_stratified_folds
    
    # Set up outer cross-validation
    if use_loocv:
        outer_cv = LeaveOneOut()
        n_outer_splits = X.shape[0]
    else:
        if n_repeats > 1:
            outer_cv = RepeatedKFold(n_splits=n_outer_folds, n_repeats=n_repeats, random_state=random_state)
            n_outer_splits = n_outer_folds * n_repeats
        else:
            # Use stratified folds for regression
            outer_folds = create_stratified_folds(y, n_splits=n_outer_folds, random_state=random_state)
            n_outer_splits = n_outer_folds
    
    # Set up inner cross-validation
    if n_inner_folds >= X.shape[0]:
        inner_cv = LeaveOneOut()
    else:
        inner_cv = KFold(n_splits=n_inner_folds, shuffle=True, random_state=random_state)
    
    # Initialize arrays for results
    y_true_all = []
    y_pred_all = []
    fold_metrics = []
    selected_features_all = []
    
    # Perform nested cross-validation
    if verbose:
        logger.info(f"Performing nested CV with {n_outer_splits} outer folds...")
    
    fold_idx = 0
    
    if use_loocv or n_repeats == 1:
        # Single iteration of outer CV
        for train_idx, test_idx in outer_cv.split(X) if use_loocv else outer_folds:
            fold_idx += 1
            
            if verbose:
                logger.info(f"Outer fold {fold_idx}/{n_outer_splits}")
            
            # Get training and test data for this fold
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Feature selection on this fold's training data
            selected_indices = None
            X_train_selected = X_train
            X_test_selected = X_test
            
            if feature_selector is not None:
                selected_indices = feature_selector(X_train, y_train)
                X_train_selected = X_train[:, selected_indices]
                X_test_selected = X_test[:, selected_indices]
                
                if verbose:
                    logger.info(f"Selected {len(selected_indices)} features")
                
                selected_features_all.append(selected_indices)
            
            # Create and train model
            model = model_factory()
            model.fit(X_train_selected, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_selected)
            
            # Store results
            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)
            
            # Calculate metrics for this fold
            fold_r2 = r2_score(y_test, y_pred)
            fold_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            fold_mae = mean_absolute_error(y_test, y_pred)
            
            # Calculate Q² (predictive R²)
            press = np.sum((y_test - y_pred) ** 2)
            tss = np.sum((y_test - np.mean(y_train)) ** 2)  # Note: using y_train mean
            fold_q2 = 1 - (press / tss) if tss > 0 else 0
            
            fold_metrics.append({
                "fold": fold_idx,
                "r2": fold_r2,
                "q2": fold_q2,
                "rmse": fold_rmse,
                "mae": fold_mae,
                "n_samples_train": len(y_train),
                "n_samples_test": len(y_test)
            })
            
            if verbose:
                logger.info(f"Fold {fold_idx} metrics: R² = {fold_r2:.3f}, Q² = {fold_q2:.3f}, RMSE = {fold_rmse:.3f}")
    else:
        # Repeated K-fold CV
        for train_idx, test_idx in outer_cv.split(X):
            fold_idx += 1
            
            if verbose and fold_idx % n_outer_folds == 1:
                repeat_idx = (fold_idx - 1) // n_outer_folds + 1
                logger.info(f"Repeat {repeat_idx}/{n_repeats}, Fold {(fold_idx - 1) % n_outer_folds + 1}/{n_outer_folds}")
            
            # Process fold as above
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Feature selection on this fold's training data
            selected_indices = None
            X_train_selected = X_train
            X_test_selected = X_test
            
            if feature_selector is not None:
                selected_indices = feature_selector(X_train, y_train)
                X_train_selected = X_train[:, selected_indices]
                X_test_selected = X_test[:, selected_indices]
                
                if verbose and fold_idx % n_outer_folds == 1:
                    logger.info(f"Selected {len(selected_indices)} features")
                
                selected_features_all.append(selected_indices)
            
            # Create and train model
            model = model_factory()
            model.fit(X_train_selected, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_selected)
            
            # Store results
            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)
            
            # Calculate metrics for this fold
            fold_r2 = r2_score(y_test, y_pred)
            fold_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            fold_mae = mean_absolute_error(y_test, y_pred)
            
            # Calculate Q² (predictive R²)
            press = np.sum((y_test - y_pred) ** 2)
            tss = np.sum((y_test - np.mean(y_train)) ** 2)  # Note: using y_train mean
            fold_q2 = 1 - (press / tss) if tss > 0 else 0
            
            fold_metrics.append({
                "fold": fold_idx,
                "r2": fold_r2,
                "q2": fold_q2,
                "rmse": fold_rmse,
                "mae": fold_mae,
                "n_samples_train": len(y_train),
                "n_samples_test": len(y_test)
            })
            
            if verbose and fold_idx % 5 == 0:
                logger.info(f"Fold {fold_idx} metrics: R² = {fold_r2:.3f}, Q² = {fold_q2:.3f}, RMSE = {fold_rmse:.3f}")
    
    # Convert results to arrays
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    
    # Calculate overall metrics
    overall_r2 = r2_score(y_true_all, y_pred_all)
    overall_rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
    overall_mae = mean_absolute_error(y_true_all, y_pred_all)
    
    # Calculate overall Q²
    # This is an approximation, since we're using different means for each fold
    overall_press = np.sum((y_true_all - y_pred_all) ** 2)
    overall_tss = np.sum((y_true_all - np.mean(y)) ** 2)  # Using overall mean for simplicity
    overall_q2 = 1 - (overall_press / overall_tss) if overall_tss > 0 else 0
    
    # Calculate mean and std of fold metrics
    mean_fold_r2 = np.mean([m["r2"] for m in fold_metrics])
    std_fold_r2 = np.std([m["r2"] for m in fold_metrics])
    mean_fold_q2 = np.mean([m["q2"] for m in fold_metrics])
    std_fold_q2 = np.std([m["q2"] for m in fold_metrics])
    mean_fold_rmse = np.mean([m["rmse"] for m in fold_metrics])
    std_fold_rmse = np.std([m["rmse"] for m in fold_metrics])
    
    # Get most frequently selected features
    feature_importance = None
    if feature_selector is not None and selected_features_all:
        # Count how many times each feature was selected
        all_features = np.arange(X.shape[1])
        feature_counts = np.zeros(X.shape[1])
        
        for selected in selected_features_all:
            feature_counts[selected] += 1
        
        # Calculate importance as selection frequency
        feature_importance = feature_counts / len(selected_features_all)
    
    # Create result dictionary
    result = {
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "fold_metrics": fold_metrics,
        "overall_metrics": {
            "r2": overall_r2,
            "q2": overall_q2,
            "rmse": overall_rmse,
            "mae": overall_mae,
            "mean_fold_r2": mean_fold_r2,
            "std_fold_r2": std_fold_r2,
            "mean_fold_q2": mean_fold_q2,
            "std_fold_q2": std_fold_q2,
            "mean_fold_rmse": mean_fold_rmse,
            "std_fold_rmse": std_fold_rmse
        },
        "n_samples": len(y),
        "n_features": X.shape[1],
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_repeats": n_repeats,
        "selected_features": selected_features_all if feature_selector is not None else None,
        "feature_importance": feature_importance
    }
    
    # Print overall results
    if verbose:
        logger.info(f"Nested CV completed. Overall metrics:")
        logger.info(f"  R² = {overall_r2:.3f}")
        logger.info(f"  Q² = {overall_q2:.3f}")
        logger.info(f"  RMSE = {overall_rmse:.3f}")
        logger.info(f"  Mean fold R² = {mean_fold_r2:.3f} ± {std_fold_r2:.3f}")
        logger.info(f"  Mean fold Q² = {mean_fold_q2:.3f} ± {std_fold_q2:.3f}")
        logger.info(f"  Mean fold RMSE = {mean_fold_rmse:.3f} ± {std_fold_rmse:.3f}")
    
    return result


def perform_y_randomization_test(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseEstimator],
    n_permutations: int = 100,
    cv_method: str = "loocv",
    n_cv_folds: int = 5,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Perform Y-randomization test for model validation.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target values.
    model_factory : Callable[[], BaseEstimator]
        Function that returns a new model instance.
    n_permutations : int, default=100
        Number of permutations.
    cv_method : str, default="loocv"
        Cross-validation method. Options: "loocv", "kfold".
    n_cv_folds : int, default=5
        Number of folds for k-fold CV.
    random_state : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=True
        Whether to print progress.
        
    Returns
    -------
    result : Dict
        Dictionary with Y-randomization test results.
    """
    from .data import generate_y_randomization
    
    # Set up cross-validation
    if cv_method == "loocv":
        cv = LeaveOneOut()
    else:
        cv = KFold(n_splits=n_cv_folds, shuffle=True, random_state=random_state)
    
    # Get real model performance with CV
    y_pred_real = np.zeros_like(y)
    for train_idx, test_idx in cv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model = model_factory()
        model.fit(X_train, y_train)
        y_pred_real[test_idx] = model.predict(X_test)
    
    # Calculate real model metrics
    real_r2 = r2_score(y, y_pred_real)
    real_rmse = np.sqrt(mean_squared_error(y, y_pred_real))
    real_mae = mean_absolute_error(y, y_pred_real)
    
    # Calculate real Q²
    press = np.sum((y - y_pred_real) ** 2)
    tss = np.sum((y - np.mean(y)) ** 2)
    real_q2 = 1 - (press / tss)
    
    # Generate permuted target values
    permuted_y_list = generate_y_randomization(y, n_permutations, random_state)
    
    # Initialize arrays for random model metrics
    random_metrics = []
    
    # Perform CV for each permutation
    for i, permuted_y in enumerate(permuted_y_list):
        if verbose and (i+1) % 10 == 0:
            logger.info(f"Y-randomization {i+1}/{n_permutations}")
        
        # Cross-validated predictions for this permutation
        y_pred_random = np.zeros_like(permuted_y)
        
        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = permuted_y[train_idx], permuted_y[test_idx]
            
            model = model_factory()
            model.fit(X_train, y_train)
            y_pred_random[test_idx] = model.predict(X_test)
        
        # Calculate metrics for this permutation
        random_r2 = r2_score(permuted_y, y_pred_random)
        random_rmse = np.sqrt(mean_squared_error(permuted_y, y_pred_random))
        random_mae = mean_absolute_error(permuted_y, y_pred_random)
        
        # Calculate Q²
        random_press = np.sum((permuted_y - y_pred_random) ** 2)
        random_tss = np.sum((permuted_y - np.mean(permuted_y)) ** 2)
        random_q2 = 1 - (random_press / random_tss) if random_tss > 0 else 0
        
        random_metrics.append({
            "r2": random_r2,
            "q2": random_q2,
            "rmse": random_rmse,
            "mae": random_mae
        })
    
    # Calculate statistics for random metrics
    random_r2_values = [m["r2"] for m in random_metrics]
    random_q2_values = [m["q2"] for m in random_metrics]
    random_rmse_values = [m["rmse"] for m in random_metrics]
    
    mean_random_r2 = np.mean(random_r2_values)
    std_random_r2 = np.std(random_r2_values)
    max_random_r2 = np.max(random_r2_values)
    
    mean_random_q2 = np.mean(random_q2_values)
    std_random_q2 = np.std(random_q2_values)
    max_random_q2 = np.max(random_q2_values)
    
    mean_random_rmse = np.mean(random_rmse_values)
    std_random_rmse = np.std(random_rmse_values)
    min_random_rmse = np.min(random_rmse_values)
    
    # Calculate p-values
    # For R² and Q², higher values are better
    p_value_r2 = np.mean(np.array(random_r2_values) >= real_r2)
    p_value_q2 = np.mean(np.array(random_q2_values) >= real_q2)
    # For RMSE, lower values are better
    p_value_rmse = np.mean(np.array(random_rmse_values) <= real_rmse)
    
    # Create result dictionary
    result = {
        "real_metrics": {
            "r2": real_r2,
            "q2": real_q2,
            "rmse": real_rmse,
            "mae": real_mae
        },
        "random_metrics": random_metrics,
        "random_metrics_stats": {
            "mean_r2": mean_random_r2,
            "std_r2": std_random_r2,
            "max_r2": max_random_r2,
            "mean_q2": mean_random_q2,
            "std_q2": std_random_q2,
            "max_q2": max_random_q2,
            "mean_rmse": mean_random_rmse,
            "std_rmse": std_random_rmse,
            "min_rmse": min_random_rmse
        },
        "p_values": {
            "r2": p_value_r2,
            "q2": p_value_q2,
            "rmse": p_value_rmse
        },
        "n_permutations": n_permutations,
        "cv_method": cv_method,
        "n_cv_folds": n_cv_folds
    }
    
    # Print results
    if verbose:
        logger.info(f"Y-randomization test completed. Results:")
        logger.info(f"  Real model Q² = {real_q2:.3f}")
        logger.info(f"  Random models mean Q² = {mean_random_q2:.3f} ± {std_random_q2:.3f}")
        logger.info(f"  Random models max Q² = {max_random_q2:.3f}")
        logger.info(f"  p-value (Q²) = {p_value_q2:.4f}")
    
    return result


def perform_bootstrap_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], BaseEstimator],
    n_bootstraps: int = 1000,
    bootstrap_size: Optional[int] = None,
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Perform bootstrap validation for model uncertainty estimation.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target values.
    model_factory : Callable[[], BaseEstimator]
        Function that returns a new model instance.
    n_bootstraps : int, default=1000
        Number of bootstrap samples.
    bootstrap_size : Optional[int], default=None
        Size of each bootstrap sample. If None, same as original dataset.
    random_state : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=True
        Whether to print progress.
        
    Returns
    -------
    result : Dict
        Dictionary with bootstrap validation results.
    """
    # Set bootstrap size if not provided
    if bootstrap_size is None:
        bootstrap_size = X.shape[0]
    
    # Initialize random state
    rng = np.random.RandomState(random_state)
    
    # Initialize arrays for bootstrap results
    bootstrap_metrics = []
    bootstrap_coefs = []
    bootstrap_intercepts = []
    bootstrap_importances = []
    
    # Initialize array for predictions
    all_predictions = np.zeros((X.shape[0], n_bootstraps))
    
    # Perform bootstrap sampling and modeling
    for i in range(n_bootstraps):
        if verbose and (i+1) % 100 == 0:
            logger.info(f"Bootstrap {i+1}/{n_bootstraps}")
        
        # Generate bootstrap sample
        boot_idx = rng.choice(X.shape[0], size=bootstrap_size, replace=True)
        X_boot, y_boot = X[boot_idx], y[boot_idx]
        
        # Create and train model
        model = model_factory()
        model.fit(X_boot, y_boot)
        
        # Make predictions on original data
        y_pred = model.predict(X)
        all_predictions[:, i] = y_pred
        
        # Calculate metrics
        boot_r2 = r2_score(y, y_pred)
        boot_rmse = np.sqrt(mean_squared_error(y, y_pred))
        boot_mae = mean_absolute_error(y, y_pred)
        
        bootstrap_metrics.append({
            "r2": boot_r2,
            "rmse": boot_rmse,
            "mae": boot_mae
        })
        
        # Extract model coefficients if available
        if hasattr(model, "coef_"):
            bootstrap_coefs.append(model.coef_.copy())
            if hasattr(model, "intercept_"):
                bootstrap_intercepts.append(model.intercept_)
        
        # Extract feature importances if available
        if hasattr(model, "feature_importances_"):
            bootstrap_importances.append(model.feature_importances_.copy())
    
    # Calculate mean and confidence intervals for predictions
    mean_predictions = np.mean(all_predictions, axis=1)
    lower_ci = np.percentile(all_predictions, 2.5, axis=1)
    upper_ci = np.percentile(all_predictions, 97.5, axis=1)
    
    # Calculate metrics for mean predictions
    mean_r2 = r2_score(y, mean_predictions)
    mean_rmse = np.sqrt(mean_squared_error(y, mean_predictions))
    mean_mae = mean_absolute_error(y, mean_predictions)
    
    # Calculate statistics for bootstrap metrics
    r2_values = [m["r2"] for m in bootstrap_metrics]
    rmse_values = [m["rmse"] for m in bootstrap_metrics]
    
    mean_boot_r2 = np.mean(r2_values)
    std_boot_r2 = np.std(r2_values)
    ci_boot_r2 = np.percentile(r2_values, [2.5, 97.5])
    
    mean_boot_rmse = np.mean(rmse_values)
    std_boot_rmse = np.std(rmse_values)
    ci_boot_rmse = np.percentile(rmse_values, [2.5, 97.5])
    
    # Calculate feature importance statistics if available
    feature_importance_stats = None
    if bootstrap_importances:
        # Convert to array
        importance_array = np.array(bootstrap_importances)
        
        # Calculate mean and confidence intervals
        mean_importance = np.mean(importance_array, axis=0)
        std_importance = np.std(importance_array, axis=0)
        lower_ci_importance = np.percentile(importance_array, 2.5, axis=0)
        upper_ci_importance = np.percentile(importance_array, 97.5, axis=0)
        
        # Sort by mean importance
        sort_idx = np.argsort(-mean_importance)
        
        feature_importance_stats = {
            "mean": mean_importance[sort_idx],
            "std": std_importance[sort_idx],
            "lower_ci": lower_ci_importance[sort_idx],
            "upper_ci": upper_ci_importance[sort_idx],
            "feature_indices": sort_idx
        }
    
    # Calculate coefficient statistics if available
    coefficient_stats = None
    if bootstrap_coefs:
        # Convert to array
        coef_array = np.array(bootstrap_coefs)
        
        # Calculate mean and confidence intervals
        mean_coef = np.mean(coef_array, axis=0)
        std_coef = np.std(coef_array, axis=0)
        lower_ci_coef = np.percentile(coef_array, 2.5, axis=0)
        upper_ci_coef = np.percentile(coef_array, 97.5, axis=0)
        
        # Sort by absolute mean coefficient
        sort_idx = np.argsort(-np.abs(mean_coef))
        
        coefficient_stats = {
            "mean": mean_coef[sort_idx],
            "std": std_coef[sort_idx],
            "lower_ci": lower_ci_coef[sort_idx],
            "upper_ci": upper_ci_coef[sort_idx],
            "feature_indices": sort_idx
        }
        
        # Add intercept statistics if available
        if bootstrap_intercepts:
            intercept_array = np.array(bootstrap_intercepts)
            mean_intercept = np.mean(intercept_array)
            std_intercept = np.std(intercept_array)
            ci_intercept = np.percentile(intercept_array, [2.5, 97.5])
            
            coefficient_stats["intercept"] = {
                "mean": mean_intercept,
                "std": std_intercept,
                "lower_ci": ci_intercept[0],
                "upper_ci": ci_intercept[1]
            }
    
    # Create result dictionary
    result = {
        "predictions": {
            "mean": mean_predictions,
            "lower_ci": lower_ci,
            "upper_ci": upper_ci,
            "all": all_predictions
        },
        "metrics": {
            "r2": mean_r2,
            "rmse": mean_rmse,
            "mae": mean_mae,
            "mean_boot_r2": mean_boot_r2,
            "std_boot_r2": std_boot_r2,
            "ci_boot_r2": ci_boot_r2,
            "mean_boot_rmse": mean_boot_rmse,
            "std_boot_rmse": std_boot_rmse,
            "ci_boot_rmse": ci_boot_rmse
        },
        "bootstrap_metrics": bootstrap_metrics,
        "feature_importance": feature_importance_stats,
        "coefficients": coefficient_stats,
        "n_bootstraps": n_bootstraps,
        "bootstrap_size": bootstrap_size
    }
    
    # Print results
    if verbose:
        logger.info(f"Bootstrap validation completed. Results:")
        logger.info(f"  Mean prediction R² = {mean_r2:.3f}")
        logger.info(f"  Bootstrap R² = {mean_boot_r2:.3f} ± {std_boot_r2:.3f}")
        logger.info(f"  Bootstrap R² 95% CI = [{ci_boot_r2[0]:.3f}, {ci_boot_r2[1]:.3f}]")
        logger.info(f"  Mean prediction RMSE = {mean_rmse:.3f}")
        logger.info(f"  Bootstrap RMSE = {mean_boot_rmse:.3f} ± {std_boot_rmse:.3f}")
        logger.info(f"  Bootstrap RMSE 95% CI = [{ci_boot_rmse[0]:.3f}, {ci_boot_rmse[1]:.3f}]")
    
    return result


def evaluate_applicability_domain(
    X_train: np.ndarray,
    X_test: np.ndarray,
    domain_info: Dict,
    y_test: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    verbose: bool = True
) -> Dict:
    """
    Evaluate test compounds in terms of applicability domain.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training set feature matrix.
    X_test : np.ndarray
        Test set feature matrix.
    domain_info : Dict
        Applicability domain parameters.
    y_test : Optional[np.ndarray], default=None
        True target values for test set.
    y_pred : Optional[np.ndarray], default=None
        Predicted target values for test set.
    verbose : bool, default=True
        Whether to print progress.
        
    Returns
    -------
    result : Dict
        Dictionary with applicability domain evaluation results.
    """
    from .data import check_applicability_domain
    
    # Check applicability domain
    inside_domain, distance_values = check_applicability_domain(X_test, domain_info)
    
    # Count compounds inside/outside domain
    n_inside = np.sum(inside_domain)
    n_outside = np.sum(~inside_domain)
    
    # Calculate prediction errors if targets provided
    prediction_errors = None
    error_comparison = None
    
    if y_test is not None and y_pred is not None:
        # Calculate errors
        errors = y_test - y_pred
        abs_errors = np.abs(errors)
        
        # Separate errors by domain membership
        errors_inside = errors[inside_domain]
        errors_outside = errors[~inside_domain]
        abs_errors_inside = abs_errors[inside_domain]
        abs_errors_outside = abs_errors[~inside_domain]
        
        # Calculate error statistics
        mean_abs_error_inside = np.mean(abs_errors_inside) if len(abs_errors_inside) > 0 else np.nan
        mean_abs_error_outside = np.mean(abs_errors_outside) if len(abs_errors_outside) > 0 else np.nan
        
        # Calculate R² for inside and outside domain
        r2_inside = r2_score(y_test[inside_domain], y_pred[inside_domain]) if len(y_test[inside_domain]) > 1 else np.nan
        r2_outside = r2_score(y_test[~inside_domain], y_pred[~inside_domain]) if len(y_test[~inside_domain]) > 1 else np.nan
        
        # Store prediction errors
        prediction_errors = {
            "errors": errors,
            "abs_errors": abs_errors,
            "errors_inside": errors_inside,
            "errors_outside": errors_outside,
            "abs_errors_inside": abs_errors_inside,
            "abs_errors_outside": abs_errors_outside,
            "y_test_inside": y_test[inside_domain],
            "y_pred_inside": y_pred[inside_domain],
            "y_test_outside": y_test[~inside_domain],
            "y_pred_outside": y_pred[~inside_domain]
        }
        
        # Compare errors inside vs outside domain
        error_comparison = {
            "mean_abs_error_inside": mean_abs_error_inside,
            "mean_abs_error_outside": mean_abs_error_outside,
            "ratio": mean_abs_error_outside / mean_abs_error_inside if mean_abs_error_inside > 0 else np.nan,
            "r2_inside": r2_inside,
            "r2_outside": r2_outside
        }
    
    # Create result dictionary
    result = {
        "inside_domain": inside_domain,
        "distance_values": distance_values,
        "n_inside": n_inside,
        "n_outside": n_outside,
        "percent_inside": 100 * n_inside / len(inside_domain),
        "domain_info": domain_info,
        "prediction_errors": prediction_errors,
        "error_comparison": error_comparison
    }
    
    # Print results
    if verbose:
        logger.info(f"Applicability domain evaluation completed. Results:")
        logger.info(f"  Method: {domain_info['method']}")
        logger.info(f"  Compounds inside domain: {n_inside}/{len(inside_domain)} ({result['percent_inside']:.1f}%)")
        
        if error_comparison is not None:
            logger.info(f"  Mean absolute error inside domain: {error_comparison['mean_abs_error_inside']:.3f}")
            if not np.isnan(error_comparison['mean_abs_error_outside']):
                logger.info(f"  Mean absolute error outside domain: {error_comparison['mean_abs_error_outside']:.3f}")
                if not np.isnan(error_comparison['ratio']):
                    logger.info(f"  Ratio outside/inside: {error_comparison['ratio']:.2f}")
            
            logger.info(f"  R² inside domain: {error_comparison['r2_inside']:.3f}")
            if not np.isnan(error_comparison['r2_outside']):
                logger.info(f"  R² outside domain: {error_comparison['r2_outside']:.3f}")
    
    return result