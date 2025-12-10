"""
Core modeling functionality for QSAR analysis of uncoupler compounds.

This module provides classes and functions for building, optimizing,
and evaluating QSAR models for uncoupler compounds.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from .data import define_applicability_domain, check_applicability_domain, create_stratified_folds

logger = logging.getLogger(__name__)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression performance metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True target values.
    y_pred : np.ndarray
        Predicted target values.
        
    Returns
    -------
    metrics : Dict[str, float]
        Dictionary of performance metrics.
    """
    # Calculate standard regression metrics
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    # Calculate PRESS (Predictive Residual Sum of Squares)
    press = np.sum((y_true - y_pred) ** 2)
    
    # Calculate SST (Total Sum of Squares)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    
    # Calculate Q² (predictive r²)
    q2 = 1 - (press / sst) if sst > 0 else 0
    
    # Calculate additional metrics
    # Adjusted R² (accounting for number of features)
    # This is here as a placeholder - in practice you'll need to pass n_features
    # n_features = X.shape[1]  # You would need X as input
    # n_samples = len(y_true)
    # adj_r2 = 1 - ((1 - r2) * (n_samples - 1) / (n_samples - n_features - 1))
    
    # Calculate Concordance Correlation Coefficient (CCC)
    # This measures agreement between two variables
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    covar = np.cov(y_true, y_pred)[0, 1]
    
    # Formula for CCC
    ccc = (2 * covar) / (var_true + var_pred + (mean_true - mean_pred) ** 2)
    
    # Return all metrics
    return {
        "r2": r2,
        "q2": q2,
        "rmse": rmse,
        "mae": mae,
        "ccc": ccc,
        # "adj_r2": adj_r2,  # Would need n_features
        "press": press,
        "sst": sst
    }


class UncouplerQSARModel:
    """
    Main class for QSAR modeling of uncoupler compounds.
    
    This class handles model training, validation, and prediction
    with appropriate statistical rigor for small datasets.
    """
    
    def __init__(
        self,
        algorithm: str = "svm",
        algorithm_params: Optional[Dict] = None,
        cv_method: str = "loocv",
        nested_cv: bool = True,
        n_cv_folds: int = 5,
        n_repeats: int = 10,
        feature_selection: bool = True,
        feature_selector_params: Optional[Dict] = None,
        optimize_hyperparams: bool = True,
        optimizer_params: Optional[Dict] = None,
        applicability_domain_method: str = "leverage",
        random_state: int = 42
    ):
        """
        Initialize a QSAR model for uncoupler compounds.
        
        Parameters
        ----------
        algorithm : str, default="svm"
            Machine learning algorithm to use. Options: "svm", "rf", "xgb",
            "linear", "ridge", "lasso", "elastic_net", "gp", "huber", "gbm".
        algorithm_params : Optional[Dict], default=None
            Parameters for the selected algorithm.
        cv_method : str, default="loocv"
            Cross-validation method. Options: "loocv", "kfold", "stratified_kfold".
        nested_cv : bool, default=True
            Whether to use nested cross-validation.
        n_cv_folds : int, default=5
            Number of folds for k-fold cross-validation.
        n_repeats : int, default=10
            Number of repetitions for repeated cross-validation.
        feature_selection : bool, default=True
            Whether to perform feature selection.
        feature_selector_params : Optional[Dict], default=None
            Parameters for feature selection.
        optimize_hyperparams : bool, default=True
            Whether to optimize hyperparameters.
        optimizer_params : Optional[Dict], default=None
            Parameters for hyperparameter optimization.
        applicability_domain_method : str, default="leverage"
            Method for defining applicability domain.
        random_state : int, default=42
            Random state for reproducibility.
        """
        self.algorithm = algorithm
        self.algorithm_params = algorithm_params or {}
        self.cv_method = cv_method
        self.nested_cv = nested_cv
        self.n_cv_folds = n_cv_folds
        self.n_repeats = n_repeats
        self.feature_selection = feature_selection
        self.feature_selector_params = feature_selector_params or {}
        self.optimize_hyperparams = optimize_hyperparams
        self.optimizer_params = optimizer_params or {}
        self.applicability_domain_method = applicability_domain_method
        self.random_state = random_state
        
        # Initialize empty attributes
        self.model = None
        self.feature_selector = None
        self.scaler = None
        self.feature_names = None
        self.selected_feature_names = None
        self.domain = None
        self.training_metrics = None
        self.cv_metrics = None
        self.is_fitted = False
        
        # Set up model
        self._setup_model()
    
    def _setup_model(self):
        """Set up the base model according to selected algorithm."""
        # Set default parameters for each algorithm
        if self.algorithm == "svm":
            self.model = SVR(
               
                epsilon=0.01
            )
        elif self.algorithm == "rf":
            self.model = RandomForestRegressor(
                
            )
        elif self.algorithm == "xgb":
            self.model = XGBRegressor(
                
            )
        elif self.algorithm == "linear":
            self.model = LinearRegression(**self.algorithm_params)
        elif self.algorithm == "ridge":
            self.model = Ridge(
                
            )
        elif self.algorithm == "lasso":
            self.model = Lasso(
                
            )
        elif self.algorithm == "elastic_net":
            self.model = ElasticNet(
                
            )
        elif self.algorithm == "gp":
            # Default kernel: RBF + WhiteKernel for noise
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            
            # Override with custom kernel if provided
            if "kernel" in self.algorithm_params:
                kernel = self.algorithm_params.pop("kernel")
            
            self.model = GaussianProcessRegressor(
                
            )
        elif self.algorithm == "huber":
            self.model = HuberRegressor(
                
            )
        elif self.algorithm == "gbm":
            self.model = GradientBoostingRegressor(
                
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        # Set up feature selector if requested
        if self.feature_selection:
            from .data import DescriptorSelector
            
            method = self.feature_selector_params.get("method", "vif")
            threshold = self.feature_selector_params.get("threshold", 0.8)
            max_features = self.feature_selector_params.get("max_features", None)
            ensemble_methods = self.feature_selector_params.get("ensemble_methods", None)
            ensemble_min_consensus = self.feature_selector_params.get("ensemble_min_consensus", 2)
            
            self.feature_selector = DescriptorSelector(
                method=method,
                threshold=threshold,
                max_features=max_features,
                ensemble_methods=ensemble_methods,
                ensemble_min_consensus=ensemble_min_consensus
            )
        
        # Initialize scaler
        self.scaler = StandardScaler()
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[np.ndarray] = None,
        sample_names: Optional[np.ndarray] = None
    ) -> 'UncouplerQSARModel':
        """
        Fit the QSAR model.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        feature_names : Optional[np.ndarray], default=None
            Array of feature names.
        sample_names : Optional[np.ndarray], default=None
            Array of sample names.
            
        Returns
        -------
        self : UncouplerQSARModel
            Fitted model.
        """
        # Store feature names
        if feature_names is not None:
            self.feature_names = feature_names
        else:
            self.feature_names = np.array([f"Feature_{i}" for i in range(X.shape[1])])
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform feature selection if requested
        if self.feature_selection and self.feature_selector is not None:
            X_selected = self.feature_selector.fit_transform(X_scaled, y, self.feature_names)
            self.selected_feature_names = self.feature_selector.selected_names
            logger.info(f"Selected {len(self.selected_feature_names)} features: {self.selected_feature_names}")
        else:
            X_selected = X_scaled
            self.selected_feature_names = self.feature_names
        
        # Optimize hyperparameters if requested
        if self.optimize_hyperparams:
            self._optimize_hyperparameters(X_selected, y)
        
        # Fit final model
        self.model.fit(X_selected, y)
        
        # Define applicability domain
        self.domain = define_applicability_domain(
            X_selected,
            method=self.applicability_domain_method
        )
        
        # Calculate training metrics
        y_pred_train = self.model.predict(X_selected)
        self.training_metrics = calculate_metrics(y, y_pred_train)
        
        logger.info(f"Training metrics: R² = {self.training_metrics['r2']:.3f}, "
                   f"RMSE = {self.training_metrics['rmse']:.3f}")
        
        self.is_fitted = True
        return self
    
    def _optimize_hyperparameters(self, X: np.ndarray, y: np.ndarray):
        """
        Optimize model hyperparameters.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        """
        # Define parameter grid based on algorithm
        param_grid = self._get_param_grid()
        
        # Set up cross-validation
        if self.cv_method == "loocv":
            cv = LeaveOneOut()
        else:
            cv = KFold(n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state)
        
        # Set up grid search
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            verbose=0
        )
        
        # Run grid search
        logger.info(f"Optimizing hyperparameters for {self.algorithm}...")
        start_time = time.time()
        grid_search.fit(X, y)
        elapsed_time = time.time() - start_time
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        logger.info(f"Hyperparameter optimization completed in {elapsed_time:.2f} seconds")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
    def _get_param_grid(self) -> Dict:
        """
        Get parameter grid for hyperparameter optimization.
        
        Returns
        -------
        param_grid : Dict
            Parameter grid for grid search.
        """
        # Use custom grid if provided in optimizer_params
        if "param_grid" in self.optimizer_params:
            return self.optimizer_params["param_grid"]
        
        # Otherwise, use default grids based on algorithm
        if self.algorithm == "svm":
            return {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", "auto", 0.1, 0.01],
                "epsilon": [0.01, 0.1, 0.2],
                "kernel": ["rbf", "linear", "poly"]
            }
        elif self.algorithm == "rf":
            return {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10, 15],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            }
        elif self.algorithm == "xgb":
            return {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 6, 9],
                "subsample": [0.7, 0.8, 0.9],
                "colsample_bytree": [0.7, 0.8, 0.9]
            }
        elif self.algorithm == "ridge":
            return {
                "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
            }
        elif self.algorithm == "lasso":
            return {
                "alpha": [0.001, 0.01, 0.1, 1.0, 10.0]
            }
        elif self.algorithm == "elastic_net":
            return {
                "alpha": [0.001, 0.01, 0.1, 1.0],
                "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
            }
        elif self.algorithm == "gp":
            # For GP, we optimize length_scale and noise_level
            return {
                "kernel": [
                    RBF(length_scale=ls) + WhiteKernel(noise_level=nl)
                    for ls in [0.1, 1.0, 10.0] for nl in [0.01, 0.1, 1.0]
                ],
                "alpha": [1e-10, 1e-8, 1e-6]  # Regularization parameter
            }
        elif self.algorithm == "huber":
            return {
                "epsilon": [1.1, 1.35, 1.5, 2.0],
                "alpha": [0.0001, 0.001, 0.01]
            }
        elif self.algorithm == "gbm":
            return {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [2, 3, 5],
                "subsample": [0.7, 0.8, 0.9]
            }
        else:
            # For LinearRegression or unknown algorithms, return empty grid
            return {}
    
    def predict(self, X: np.ndarray, return_domain_info: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Predict target values for new compounds.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix for new compounds.
        return_domain_info : bool, default=False
            Whether to return applicability domain info.
            
        Returns
        -------
        y_pred : np.ndarray
            Predicted target values.
        inside_domain : np.ndarray, optional
            Boolean array indicating whether each compound is inside the applicability domain.
            Only returned if return_domain_info=True.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Select features if feature selection was used
        if self.feature_selection and self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        # Check applicability domain
        inside_domain, distance_values = check_applicability_domain(X_selected, self.domain)
        
        # Make predictions
        y_pred = self.model.predict(X_selected)
        
        # Return predictions and domain info if requested
        if return_domain_info:
            return y_pred, inside_domain
        else:
            return y_pred
    
    def evaluate(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        cv_method: Optional[str] = None,
        n_cv_folds: Optional[int] = None,
        n_repeats: Optional[int] = None,
        return_predictions: bool = True
    ) -> Dict:
        """
        Evaluate model performance using cross-validation.
        
        If X and y are provided, evaluation is performed on this data.
        Otherwise, the training data is used (must be fitted first).
        
        Parameters
        ----------
        X : Optional[np.ndarray], default=None
            Feature matrix for evaluation.
        y : Optional[np.ndarray], default=None
            Target values for evaluation.
        cv_method : Optional[str], default=None
            Cross-validation method. If None, uses the instance's cv_method.
        n_cv_folds : Optional[int], default=None
            Number of folds for k-fold CV. If None, uses the instance's n_cv_folds.
        n_repeats : Optional[int], default=None
            Number of repetitions for repeated CV. If None, uses the instance's n_repeats.
        return_predictions : bool, default=True
            Whether to return cross-validated predictions.
            
        Returns
        -------
        results : Dict
            Dictionary containing evaluation results.
        """
        if X is None or y is None:
            if not self.is_fitted:
                raise ValueError("Model must be fitted before evaluation without X and y")
            # Use training data stored during fit
            # In a real implementation, you should store X and y during fit
            raise ValueError("X and y must be provided for evaluation")
        
        # Use provided parameters or instance attributes
        cv_method = cv_method or self.cv_method
        n_cv_folds = n_cv_folds or self.n_cv_folds
        n_repeats = n_repeats or self.n_repeats
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Select features if feature selection was used
        if self.feature_selection and self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        # Set up cross-validation
        if cv_method == "loocv":
            cv = LeaveOneOut()
            
            # LOOCV predictions
            y_pred_cv = cross_val_predict(self.model, X_selected, y, cv=cv)
            
            # Calculate metrics
            cv_metrics = calculate_metrics(y, y_pred_cv)
            
            # Log results
            logger.info(f"LOOCV evaluation: Q² = {cv_metrics['q2']:.3f}, "
                       f"RMSE = {cv_metrics['rmse']:.3f}")
            
            # Store results
            self.cv_metrics = cv_metrics
            
            results = {
                "cv_method": "loocv",
                "metrics": cv_metrics,
                "y_true": y,
                "y_pred": y_pred_cv
            }
            
        elif cv_method == "kfold" or cv_method == "stratified_kfold":
            # Regular k-fold or stratified k-fold CV
            if cv_method == "stratified_kfold":
                folds = create_stratified_folds(y, n_splits=n_cv_folds, random_state=self.random_state)
            else:
                kf = KFold(n_splits=n_cv_folds, shuffle=True, random_state=self.random_state)
                folds = [(train_idx, test_idx) for train_idx, test_idx in kf.split(X_selected)]
            
            # Repeated CV results
            repeat_metrics = []
            y_pred_cv = None
            
            for repeat in range(n_repeats):
                # Shuffle fold indices for this repeat (except for first repeat)
                if repeat > 0:
                    np.random.seed(self.random_state + repeat)
                    np.random.shuffle(folds)
                
                # Make predictions for each fold
                y_pred_cv = np.zeros_like(y)
                for train_idx, test_idx in folds:
                    X_train, X_test = X_selected[train_idx], X_selected[test_idx]
                    y_train = y[train_idx]
                    
                    # Clone model to avoid overwriting the fitted model
                    fold_model = clone(self.model)
                    
                    # Fit and predict
                    fold_model.fit(X_train, y_train)
                    y_pred_cv[test_idx] = fold_model.predict(X_test)
                
                # Calculate metrics for this repeat
                repeat_metric = calculate_metrics(y, y_pred_cv)
                repeat_metrics.append(repeat_metric)
            
            # Calculate average and std of metrics across repeats
            metrics_keys = repeat_metrics[0].keys()
            avg_metrics = {key: np.mean([m[key] for m in repeat_metrics]) for key in metrics_keys}
            std_metrics = {key: np.std([m[key] for m in repeat_metrics]) for key in metrics_keys}
            
            # Log results
            logger.info(f"Repeated {n_cv_folds}-fold CV evaluation: "
                       f"Q² = {avg_metrics['q2']:.3f} ± {std_metrics['q2']:.3f}, "
                       f"RMSE = {avg_metrics['rmse']:.3f} ± {std_metrics['rmse']:.3f}")
            
            # Store results
            self.cv_metrics = avg_metrics
            
            results = {
                "cv_method": f"repeated_{n_cv_folds}fold",
                "n_repeats": n_repeats,
                "metrics": avg_metrics,
                "std_metrics": std_metrics,
                "repeat_metrics": repeat_metrics,
                "y_true": y
            }
            
            # Add predictions from last repeat if requested
            if return_predictions:
                results["y_pred"] = y_pred_cv
        
        else:
            raise ValueError(f"Unknown cross-validation method: {cv_method}")
        
        return results
    
    def feature_importance(self, X: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None) -> Dict:
        """
        Calculate feature importance scores.
        
        Parameters
        ----------
        X : Optional[np.ndarray], default=None
            Feature matrix. If None, uses training data (not implemented here).
        y : Optional[np.ndarray], default=None
            Target values. If None, uses training data (not implemented here).
            
        Returns
        -------
        importance : Dict
            Dictionary containing feature importance information.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before calculating feature importance")
        
        if X is None or y is None:
            # In a real implementation, you should store X and y during fit
            raise ValueError("X and y must be provided for feature importance calculation")
        
        # Get feature names (selected features or all features)
        feature_names = self.selected_feature_names if self.feature_selection else self.feature_names
        
        # Calculate feature importance based on algorithm
        if hasattr(self.model, "feature_importances_"):
            # Tree-based models (RF, GBM, XGBoost)
            importance_values = self.model.feature_importances_
            importance_type = "native"
            
        elif hasattr(self.model, "coef_"):
            # Linear models
            importance_values = np.abs(self.model.coef_)
            # Handle the case where coef_ is a 2D array with shape (1, n_features)
            if importance_values.ndim > 1:
                importance_values = importance_values.flatten()
            importance_type = "coefficient"
            
        else:
            # For other models, use permutation importance
            from sklearn.inspection import permutation_importance
            
            # Scale and select features
            X_scaled = self.scaler.transform(X)
            if self.feature_selection and self.feature_selector is not None:
                X_selected = self.feature_selector.transform(X_scaled)
            else:
                X_selected = X_scaled
            
            # Calculate permutation importance
            result = permutation_importance(
                self.model, X_selected, y,
                n_repeats=10,
                random_state=self.random_state
            )
            importance_values = result.importances_mean
            importance_type = "permutation"
        
        # Sort features by importance
        sorted_idx = np.argsort(-importance_values)
        sorted_features = np.array(feature_names)[sorted_idx]
        sorted_importance = importance_values[sorted_idx]
        
        # Create result dictionary
        importance = {
            "feature_names": sorted_features,
            "importance_values": sorted_importance,
            "importance_type": importance_type
        }
        
        return importance
    
    def perform_y_randomization(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_permutations: int = 100
    ) -> Dict:
        """
        Perform Y-randomization test to validate model robustness.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        n_permutations : int, default=100
            Number of permutations.
            
        Returns
        -------
        y_rand_results : Dict
            Dictionary containing Y-randomization test results.
        """
        # Import function from data module
        from .data import generate_y_randomization
        
        # Generate permuted target values
        permuted_y_list = generate_y_randomization(y, n_permutations, self.random_state)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Select features if needed
        if self.feature_selection and self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        # Set up cross-validation
        if self.cv_method == "loocv":
            cv = LeaveOneOut()
        else:
            cv = KFold(n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state)
        
        # Performance metrics for each permutation
        permutation_metrics = []
        
        # Evaluate model on each permuted target set
        for i, permuted_y in enumerate(permuted_y_list):
            logger.info(f"Y-randomization {i+1}/{n_permutations}...")
            
            # Evaluate using cross-validation
            y_pred_cv = cross_val_predict(self.model, X_selected, permuted_y, cv=cv)
            
            # Calculate metrics
            metrics = calculate_metrics(permuted_y, y_pred_cv)
            permutation_metrics.append(metrics)
        
        # Calculate statistics of permutation metrics
        metrics_keys = permutation_metrics[0].keys()
        avg_metrics = {key: np.mean([m[key] for m in permutation_metrics]) for key in metrics_keys}
        std_metrics = {key: np.std([m[key] for m in permutation_metrics]) for key in metrics_keys}
        max_metrics = {key: np.max([m[key] for m in permutation_metrics]) for key in metrics_keys}
        
        # Calculate p-values: proportion of permutation metrics better than or equal to original
        p_values = {}
        for key in metrics_keys:
            if key in ["r2", "q2", "ccc"]:  # Higher is better
                p_values[key] = np.mean([m[key] >= self.cv_metrics[key] for m in permutation_metrics])
            elif key in ["rmse", "mae", "press"]:  # Lower is better
                p_values[key] = np.mean([m[key] <= self.cv_metrics[key] for m in permutation_metrics])
        
        # Collect results
        y_rand_results = {
            "n_permutations": n_permutations,
            "permutation_metrics": permutation_metrics,
            "avg_metrics": avg_metrics,
            "std_metrics": std_metrics,
            "max_metrics": max_metrics,
            "p_values": p_values,
            "original_metrics": self.cv_metrics
        }
        
        # Log results
        logger.info(f"Y-randomization test results:")
        logger.info(f"  Original Q² = {self.cv_metrics['q2']:.3f}")
        logger.info(f"  Random avg Q² = {avg_metrics['q2']:.3f} ± {std_metrics['q2']:.3f}")
        logger.info(f"  Random max Q² = {max_metrics['q2']:.3f}")
        logger.info(f"  p-value (Q²) = {p_values['q2']:.4f}")
        
        return y_rand_results
    
    def save(self, filepath: str):
        """
        Save model to file.
        
        Parameters
        ----------
        filepath : str
            Path to save the model.
        """
        model_data = {
            "algorithm": self.algorithm,
            "model": self.model,
            "feature_selector": self.feature_selector,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "selected_feature_names": self.selected_feature_names,
            "domain": self.domain,
            "training_metrics": self.training_metrics,
            "cv_metrics": self.cv_metrics,
            "is_fitted": self.is_fitted
        }
        
        dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'UncouplerQSARModel':
        """
        Load model from file.
        
        Parameters
        ----------
        filepath : str
            Path to load the model from.
            
        Returns
        -------
        model : UncouplerQSARModel
            Loaded model.
        """
        model_data = load(filepath)
        
        # Create new instance
        instance = cls(algorithm=model_data["algorithm"])
        
        # Restore attributes
        instance.model = model_data["model"]
        instance.feature_selector = model_data["feature_selector"]
        instance.scaler = model_data["scaler"]
        instance.feature_names = model_data["feature_names"]
        instance.selected_feature_names = model_data["selected_feature_names"]
        instance.domain = model_data["domain"]
        instance.training_metrics = model_data["training_metrics"]
        instance.cv_metrics = model_data["cv_metrics"]
        instance.is_fitted = model_data["is_fitted"]
        
        logger.info(f"Model loaded from {filepath}")
        return instance


class ConsensusQSARModel:
    """
    Ensemble model combining multiple QSAR models.
    
    This class creates a consensus model from multiple base models,
    which can improve robustness and predictive performance.
    """
    
    def __init__(
        self,
        models: Optional[List[UncouplerQSARModel]] = None,
        aggregation_method: str = "mean",
        weights: Optional[List[float]] = None
    ):
        """
        Initialize a consensus QSAR model.
        
        Parameters
        ----------
        models : Optional[List[UncouplerQSARModel]], default=None
            List of UncouplerQSARModel instances.
        aggregation_method : str, default="mean"
            Method for aggregating predictions. Options: "mean", "median", "weighted".
        weights : Optional[List[float]], default=None
            Weights for each model if aggregation_method="weighted".
        """
        self.models = models or []
        self.aggregation_method = aggregation_method
        self.weights = weights
        
        # Validate weights if provided
        if weights is not None:
            if len(weights) != len(models):
                raise ValueError("Number of weights must match number of models")
            
            # Normalize weights to sum to 1
            self.weights = np.array(weights) / np.sum(weights)
    
    def add_model(self, model: UncouplerQSARModel, weight: float = 1.0):
        """
        Add a model to the ensemble.
        
        Parameters
        ----------
        model : UncouplerQSARModel
            Model to add.
        weight : float, default=1.0
            Weight for this model.
        """
        if not isinstance(model, UncouplerQSARModel):
            raise TypeError("Model must be an instance of UncouplerQSARModel")
        
        self.models.append(model)
        
        # Update weights
        if self.weights is None:
            # If no weights yet, create equal weights
            self.weights = np.ones(len(self.models)) / len(self.models)
        else:
            # Add new weight and renormalize
            self.weights = np.append(self.weights, weight)
            self.weights = self.weights / np.sum(self.weights)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[np.ndarray] = None,
        sample_names: Optional[np.ndarray] = None
    ) -> 'ConsensusQSARModel':
        """
        Fit all models in the ensemble.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        feature_names : Optional[np.ndarray], default=None
            Array of feature names.
        sample_names : Optional[np.ndarray], default=None
            Array of sample names.
            
        Returns
        -------
        self : ConsensusQSARModel
            Fitted model.
        """
        if not self.models:
            raise ValueError("No models in the ensemble")
        
        # Fit each model
        for i, model in enumerate(self.models):
            logger.info(f"Fitting model {i+1}/{len(self.models)}...")
            model.fit(X, y, feature_names, sample_names)
        
        return self
    
    def predict(
        self,
        X: np.ndarray,
        return_individual_predictions: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[np.ndarray]]]:
        """
        Make predictions using the ensemble.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        return_individual_predictions : bool, default=False
            Whether to return predictions from individual models.
            
        Returns
        -------
        y_pred : np.ndarray
            Ensemble predictions.
        individual_predictions : List[np.ndarray], optional
            List of predictions from individual models.
            Only returned if return_individual_predictions=True.
        """
        if not self.models:
            raise ValueError("No models in the ensemble")
        
        # Collect predictions from each model
        individual_predictions = []
        for model in self.models:
            y_pred = model.predict(X)
            individual_predictions.append(y_pred)
        
        # Convert to array for easier manipulation
        individual_predictions_arr = np.array(individual_predictions)
        
        # Aggregate predictions based on method
        if self.aggregation_method == "mean":
            ensemble_predictions = np.mean(individual_predictions_arr, axis=0)
        elif self.aggregation_method == "median":
            ensemble_predictions = np.median(individual_predictions_arr, axis=0)
        elif self.aggregation_method == "weighted":
            # Weighted average
            ensemble_predictions = np.sum(individual_predictions_arr * self.weights[:, np.newaxis], axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        # Return predictions
        if return_individual_predictions:
            return ensemble_predictions, individual_predictions
        else:
            return ensemble_predictions
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Dict:
        """
        Evaluate ensemble performance.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
            
        Returns
        -------
        results : Dict
            Dictionary containing evaluation results.
        """
        # Get ensemble predictions
        y_pred, individual_predictions = self.predict(X, return_individual_predictions=True)
        
        # Calculate metrics for ensemble
        ensemble_metrics = calculate_metrics(y, y_pred)
        
        # Calculate metrics for individual models
        individual_metrics = []
        for i, y_pred_i in enumerate(individual_predictions):
            metrics_i = calculate_metrics(y, y_pred_i)
            individual_metrics.append(metrics_i)
        
        # Collect results
        results = {
            "ensemble_metrics": ensemble_metrics,
            "individual_metrics": individual_metrics,
            "y_true": y,
            "y_pred_ensemble": y_pred,
            "y_pred_individual": individual_predictions
        }
        
        # Log results
        logger.info(f"Ensemble evaluation: R² = {ensemble_metrics['r2']:.3f}, "
                   f"RMSE = {ensemble_metrics['rmse']:.3f}")
        
        for i, metrics_i in enumerate(individual_metrics):
            logger.info(f"Model {i+1} evaluation: R² = {metrics_i['r2']:.3f}, "
                       f"RMSE = {metrics_i['rmse']:.3f}")
        
        return results
    
    def save(self, filepath: str):
        """
        Save ensemble model to file.
        
        Parameters
        ----------
        filepath : str
            Path to save the model.
        """
        ensemble_data = {
            "models": self.models,
            "aggregation_method": self.aggregation_method,
            "weights": self.weights
        }
        
        dump(ensemble_data, filepath)
        logger.info(f"Ensemble model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'ConsensusQSARModel':
        """
        Load ensemble model from file.
        
        Parameters
        ----------
        filepath : str
            Path to load the model from.
            
        Returns
        -------
        model : ConsensusQSARModel
            Loaded model.
        """
        ensemble_data = load(filepath)
        
        # Create new instance
        instance = cls(
            models=ensemble_data["models"],
            aggregation_method=ensemble_data["aggregation_method"],
            weights=ensemble_data["weights"]
        )
        
        logger.info(f"Ensemble model loaded from {filepath}")
        return instance