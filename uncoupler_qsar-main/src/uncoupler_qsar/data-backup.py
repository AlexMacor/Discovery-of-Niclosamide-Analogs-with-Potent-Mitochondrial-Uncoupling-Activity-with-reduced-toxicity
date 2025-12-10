"""
Data loading, preprocessing, and handling utilities for QSAR modeling.

This module contains functions for loading feature and target data,
preprocessing descriptors, and preparing data for modeling.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

def load_features(
    file_path: str, 
    sep: str = ",", 
    name_col: int = 0, 
    standardize: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, pd.DataFrame]:
    """
    Load and preprocess feature data from a CSV file.
    
    Parameters
    ----------
    file_path : str
        Path to the CSV file containing features.
    sep : str, default=";"
        Delimiter used in the CSV file.
    name_col : int, default=0
        Index of the column containing compound names.
    standardize : bool, default=True
        Whether to standardize features.
        
    Returns
    -------
    X : np.ndarray
        Original feature matrix.
    data_X : np.ndarray
        Preprocessed feature matrix (standardized if specified).
    feature_names : np.ndarray
        Array of feature names.
    scaler : StandardScaler
        Fitted scaler used for standardization (if standardize=True).
    original_df : pd.DataFrame
        Original dataframe with all features and names.
    """
    try:
        df = pd.read_csv(file_path, sep=sep)
        logger.info(f"Successfully loaded features from {file_path}. Shape: {df.shape}")
        
        # Extract sample names
        sample_names = df.iloc[:, name_col].values
        
        # Extract features (all columns except the name column)
        feature_df = df.drop(columns=[df.columns[name_col]])
        X = feature_df.values
        feature_names = feature_df.columns.to_numpy()
        
        # Check for missing values
        missing_values = np.isnan(X).any()
        if missing_values:
            logger.warning(f"Missing values detected in feature data from {file_path}")
            # Handle missing values (e.g., imputation could be added here)
        
        # Check for constant features
        constant_features = np.where(np.std(X, axis=0) == 0)[0]
        if len(constant_features) > 0:
            logger.warning(f"Constant features detected: {feature_names[constant_features]}")
            # You might want to remove these features
        
        # Check for highly correlated features
        corr_matrix = np.corrcoef(X, rowvar=False)
        np.fill_diagonal(corr_matrix, 0)  # Set diagonal to 0 to ignore self-correlations
        high_corr_pairs = np.where(np.abs(corr_matrix) > 0.9)
        if len(high_corr_pairs[0]) > 0:
            # Format as pairs of feature indices
            high_corr_pairs = list(zip(high_corr_pairs[0], high_corr_pairs[1]))
            # Filter out duplicate pairs (i,j) and (j,i)
            high_corr_pairs = [(i, j) for i, j in high_corr_pairs if i < j]
            
            if high_corr_pairs:
                logger.warning("Highly correlated features detected:")
                for i, j in high_corr_pairs:
                    logger.warning(f"  {feature_names[i]} and {feature_names[j]}: r = {corr_matrix[i, j]:.3f}")
        
        # Standardize features if requested
        if standardize:
            scaler = StandardScaler()
            data_X = scaler.fit_transform(X)
        else:
            scaler = None
            data_X = X.copy()
        
        return X, data_X, feature_names, scaler, df
    
    except Exception as e:
        logger.error(f"Error loading features from {file_path}: {str(e)}")
        raise

def load_targets(
    file_path: str, 
    sep: str = ",", 
    name_col: int = 0
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load target variables from a CSV file.
    
    Parameters
    ----------
    file_path : str
        Path to the CSV file containing targets.
    sep : str, default=","
        Delimiter used in the CSV file.
    name_col : int, default=0
        Index of the column containing compound names.
        
    Returns
    -------
    y_df : pd.DataFrame
        DataFrame containing target values.
    target_columns : np.ndarray
        Array of target column names.
    sample_names : np.ndarray
        Array of compound names.
    """
    try:
        df = pd.read_csv(file_path, sep=sep)
        logger.info(f"Successfully loaded targets from {file_path}. Shape: {df.shape}")
        
        # Extract sample names
        sample_names = df.iloc[:, name_col].values
        
        # Extract target columns (all columns except the name column)
        target_columns = df.columns[1:]
        y_df = df[target_columns]
        
        # Check for missing values
        missing_values = y_df.isna().any().any()
        if missing_values:
            logger.warning(f"Missing values detected in target data from {file_path}")
            # Handle missing values (could be added here)
        
        # Check target distribution for each column
        for col in target_columns:
            values = y_df[col].values
            
            # Check for skewness
            skewness = stats.skew(values)
            if abs(skewness) > 1:
                logger.info(f"Target '{col}' has skewed distribution (skewness = {skewness:.2f})")
                
            # Check for bimodal distribution
            from scipy import signal  # Import signal module for find_peaks
            kde = stats.gaussian_kde(values)
            x = np.linspace(values.min(), values.max(), 1000)
            y = kde(x)
            peaks, _ = signal.find_peaks(y)  # Use signal.find_peaks instead of stats.find_peaks
            if len(peaks) > 1:
                logger.info(f"Target '{col}' may have a multimodal distribution ({len(peaks)} modes detected)")
                
            # Check for clustering at extremes
            low_vals = np.sum(values < 0.1) / len(values)
            high_vals = np.sum(values > 0.9) / len(values)
            if low_vals > 0.3 or high_vals > 0.3:
                logger.info(f"Target '{col}' has {low_vals*100:.1f}% values < 0.1 and {high_vals*100:.1f}% values > 0.9")
        
        return y_df, target_columns, sample_names
    
    except Exception as e:
        logger.error(f"Error loading targets from {file_path}: {str(e)}")
        raise

def merge_features_targets(
    feature_df: pd.DataFrame, 
    target_df: pd.DataFrame, 
    feature_name_col: str, 
    target_name_col: str
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Merge feature and target dataframes on name columns, ensuring alignment.
    
    Parameters
    ----------
    feature_df : pd.DataFrame
        DataFrame containing features.
    target_df : pd.DataFrame
        DataFrame containing targets.
    feature_name_col : str
        Name of the column in feature_df containing compound identifiers.
    target_name_col : str
        Name of the column in target_df containing compound identifiers.
        
    Returns
    -------
    merged_df : pd.DataFrame
        Merged DataFrame containing both features and targets.
    sample_names : np.ndarray
        Array of compound names in the merged DataFrame.
    feature_target_mapping : pd.DataFrame
        DataFrame showing the mapping between features and targets.
    """
    # Ensure name columns exist
    if feature_name_col not in feature_df.columns:
        raise ValueError(f"Column '{feature_name_col}' not found in feature DataFrame")
    if target_name_col not in target_df.columns:
        raise ValueError(f"Column '{target_name_col}' not found in target DataFrame")
    
    # Create copies to avoid modifying originals
    feature_df_copy = feature_df.copy()
    target_df_copy = target_df.copy()
    
    # Rename columns to 'Name' for merging
    feature_df_copy.rename(columns={feature_name_col: 'Name'}, inplace=True)
    target_df_copy.rename(columns={target_name_col: 'Name'}, inplace=True)
    
    # Merge datasets on Name column
    merged_df = pd.merge(feature_df_copy, target_df_copy, on='Name', how='inner')
    logger.info(f"After merging: {merged_df.shape[0]} samples remain")
    
    # Check for missing samples
    feature_samples = set(feature_df_copy['Name'])
    target_samples = set(target_df_copy['Name'])
    only_in_features = feature_samples - target_samples
    only_in_targets = target_samples - feature_samples
    
    if only_in_features:
        logger.warning(f"{len(only_in_features)} samples in features but not in targets: {only_in_features}")
    if only_in_targets:
        logger.warning(f"{len(only_in_targets)} samples in targets but not in features: {only_in_targets}")
    
    # Extract sample names from merged DataFrame
    sample_names = merged_df['Name'].values
    
    # Create feature-target mapping for documentation
    feature_target_mapping = pd.DataFrame({
        'Sample': sample_names,
        'In_Features': [name in feature_samples for name in sample_names],
        'In_Targets': [name in target_samples for name in sample_names]
    })
    
    return merged_df, sample_names, feature_target_mapping

def analyze_feature_correlations(
    X: np.ndarray, 
    feature_names: np.ndarray, 
    threshold: float = 0.8,
    plot: bool = True
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """
    Analyze correlations between features and identify multicollinearity.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    feature_names : np.ndarray
        Array of feature names.
    threshold : float, default=0.8
        Correlation threshold above which to flag features.
    plot : bool, default=True
        Whether to generate a correlation matrix plot.
        
    Returns
    -------
    corr_df : pd.DataFrame
        DataFrame containing pairwise correlations.
    fig : Optional[np.ndarray]
        Figure handle if plot=True, None otherwise.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(X, rowvar=False)
    corr_df = pd.DataFrame(corr_matrix, columns=feature_names, index=feature_names)
    
    # Find highly correlated feature pairs
    high_corr_pairs = []
    for i in range(len(feature_names)):
        for j in range(i+1, len(feature_names)):
            r = corr_matrix[i, j]
            if abs(r) >= threshold:
                high_corr_pairs.append((feature_names[i], feature_names[j], r))
    
    # Calculate VIF for each feature
    # Convert to pandas DataFrame for VIF calculation
    X_df = pd.DataFrame(X, columns=feature_names)
    vif_data = []
    for i, feature in enumerate(feature_names):
        vif = variance_inflation_factor(X_df.values, i)
        vif_data.append({'Feature': feature, 'VIF': vif})
    
    vif_df = pd.DataFrame(vif_data)
    high_vif = vif_df[vif_df['VIF'] > 5]
    
    # Log results
    logger.info(f"Found {len(high_corr_pairs)} highly correlated feature pairs (|r| >= {threshold})")
    for f1, f2, r in high_corr_pairs:
        logger.info(f"  {f1} and {f2}: r = {r:.3f}")
    
    logger.info(f"Found {len(high_vif)} features with high VIF (> 5)")
    for _, row in high_vif.iterrows():
        logger.info(f"  {row['Feature']}: VIF = {row['VIF']:.2f}")
    
    # Generate correlation plot if requested
    fig = None
    if plot:
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        sns.heatmap(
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
            fmt=".2f"
        )
        
        plt.title("Feature Correlation Matrix", fontweight="bold", pad=20)
        plt.tight_layout()
        fig = plt
    
    # Return both the correlation DataFrame and figure handle
    return corr_df, fig

def perform_feature_transformation(
    X: np.ndarray,
    method: str = "none",
    feature_names: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[object], Optional[np.ndarray]]:
    """
    Transform features using various methods.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix to transform.
    method : str, default="none"
        Transformation method. Options: "none", "pca", "umap", "kpca".
    feature_names : Optional[np.ndarray], default=None
        Array of feature names (used for PCA component naming).
        
    Returns
    -------
    X_transformed : np.ndarray
        Transformed feature matrix.
    transformer : Optional[object]
        Fitted transformer object.
    new_feature_names : Optional[np.ndarray]
        Array of new feature names after transformation.
    """
    if method.lower() == "none":
        return X, None, feature_names
    
    elif method.lower() == "pca":
        from sklearn.decomposition import PCA
        
        # Determine number of components that explain 95% of variance
        pca = PCA(n_components=0.95)
        X_transformed = pca.fit_transform(X)
        
        # Create new feature names
        if feature_names is not None:
            # Get component loadings
            loadings = pca.components_
            
            # Create new feature names based on top contributors to each PC
            new_feature_names = []
            for i, pc_loadings in enumerate(loadings):
                # Get top 3 contributors (absolute value)
                top_idx = np.abs(pc_loadings).argsort()[-3:][::-1]
                
                # Create name with top contributors
                pc_name = f"PC{i+1}("
                pc_name += ",".join([f"{feature_names[idx]}:{pc_loadings[idx]:.2f}" for idx in top_idx])
                pc_name += ")"
                
                new_feature_names.append(pc_name)
            
            new_feature_names = np.array(new_feature_names)
        else:
            new_feature_names = np.array([f"PC{i+1}" for i in range(X_transformed.shape[1])])
        
        # Log PCA results
        explained_var = pca.explained_variance_ratio_
        logger.info(f"PCA reduced dimensions from {X.shape[1]} to {X_transformed.shape[1]}")
        logger.info(f"Explained variance: {np.sum(explained_var):.2f}")
        logger.info(f"Individual components: {explained_var}")
        
        return X_transformed, pca, new_feature_names
    
    elif method.lower() == "umap":
        try:
            import umap
            
            # UMAP for non-linear dimensionality reduction
            reducer = umap.UMAP(n_components=min(5, X.shape[1]), random_state=42)
            X_transformed = reducer.fit_transform(X)
            
            # Create new feature names
            new_feature_names = np.array([f"UMAP{i+1}" for i in range(X_transformed.shape[1])])
            
            logger.info(f"UMAP reduced dimensions from {X.shape[1]} to {X_transformed.shape[1]}")
            
            return X_transformed, reducer, new_feature_names
            
        except ImportError:
            logger.warning("UMAP not installed. Using original features.")
            return X, None, feature_names
    
    elif method.lower() == "kpca":
        from sklearn.decomposition import KernelPCA
        
        # Kernel PCA for non-linear dimensionality reduction
        kpca = KernelPCA(n_components=min(10, X.shape[1]), kernel="rbf", random_state=42)
        X_transformed = kpca.fit_transform(X)
        
        # Create new feature names
        new_feature_names = np.array([f"KPCA{i+1}" for i in range(X_transformed.shape[1])])
        
        logger.info(f"KernelPCA reduced dimensions from {X.shape[1]} to {X_transformed.shape[1]}")
        
        return X_transformed, kpca, new_feature_names
    
    else:
        raise ValueError(f"Unknown transformation method: {method}")

def define_applicability_domain(
    X_train: np.ndarray,
    method: str = "leverage",
    threshold: float = 0.95
) -> Dict:
    """
    Define the applicability domain of a QSAR model.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training set feature matrix.
    method : str, default="leverage"
        Method for defining applicability domain. Options: "leverage", "distance", "probability".
    threshold : float, default=0.95
        Threshold for defining domain boundary.
        
    Returns
    -------
    domain : Dict
        Dictionary containing applicability domain parameters.
    """
    if method == "leverage":
        # Leverage approach (based on Hat matrix diagonal)
        # H = X(X'X)^(-1)X'
        n, p = X_train.shape
        X_centered = X_train - X_train.mean(axis=0)
        
        # Calculate leverage values
        try:
            hat_diag = np.zeros(n)
            if n > p:
                # More samples than features - use standard approach
                hat_matrix = X_centered @ np.linalg.inv(X_centered.T @ X_centered) @ X_centered.T
                hat_diag = np.diag(hat_matrix)
            else:
                # More features than samples - use alternative
                for i in range(n):
                    x_i = X_centered[i, :].reshape(1, -1)
                    hat_diag[i] = x_i @ np.linalg.pinv(X_centered.T @ X_centered) @ x_i.T
                    
            # Define warning leverage (typical threshold is 3p/n)
            h_star = 3 * p / n
            
            return {
                "method": "leverage",
                "leverage_values": hat_diag,
                "h_star": h_star,
                "X_mean": X_train.mean(axis=0),
                "threshold": threshold
            }
        
        except np.linalg.LinAlgError:
            logger.warning("Singular matrix in leverage calculation. Switching to distance method.")
            method = "distance"
    
    if method == "distance":
        # Distance-based approach
        # Calculate pairwise distances within training set
        from scipy.spatial.distance import pdist, squareform
        
        distances = pdist(X_train)
        dist_matrix = squareform(distances)
        
        # Calculate average and standard deviation of distances
        avg_dist = np.mean(distances)
        std_dist = np.std(distances)
        
        # Define threshold as avg + Z*std (Z from normal distribution for desired confidence)
        import scipy.stats as stats
        z = stats.norm.ppf(threshold)
        dist_threshold = avg_dist + z * std_dist
        
        return {
            "method": "distance",
            "distance_matrix": dist_matrix,
            "avg_distance": avg_dist,
            "std_distance": std_dist,
            "threshold": dist_threshold,
            "X_train": X_train
        }
    
    elif method == "probability":
        # Probability density approach using a multivariate Gaussian
        mean = np.mean(X_train, axis=0)
        cov = np.cov(X_train, rowvar=False)
        
        # Calculate Mahalanobis distances for training samples
        from scipy.spatial.distance import mahalanobis
        
        # Use pseudoinverse if cov is singular
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            logger.warning("Singular covariance matrix. Using pseudoinverse.")
            inv_cov = np.linalg.pinv(cov)
        
        m_distances = np.array([mahalanobis(x, mean, inv_cov) for x in X_train])
        
        # Define threshold based on chi-square distribution
        import scipy.stats as stats
        threshold_value = stats.chi2.ppf(threshold, X_train.shape[1])
        
        return {
            "method": "probability",
            "mean": mean,
            "inv_cov": inv_cov,
            "m_distances": m_distances,
            "threshold": threshold_value
        }
    
    else:
        raise ValueError(f"Unknown applicability domain method: {method}")

def check_applicability_domain(
    X_test: np.ndarray,
    domain: Dict
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Check if test compounds fall within the applicability domain.
    
    Parameters
    ----------
    X_test : np.ndarray
        Test set feature matrix.
    domain : Dict
        Applicability domain parameters from define_applicability_domain.
        
    Returns
    -------
    inside_domain : np.ndarray
        Boolean array indicating whether each compound is inside the domain.
    distance_values : np.ndarray
        Array of distance/leverage values for each test compound.
    """
    method = domain["method"]
    
    if method == "leverage":
        # Center test data using training mean
        X_centered = X_test - domain["X_mean"]
        
        # Calculate leverage values for test samples
        h_test = np.zeros(X_test.shape[0])
        
        for i in range(X_test.shape[0]):
            x_i = X_centered[i, :].reshape(1, -1)
            # Use pseudoinverse for numerical stability
            h_test[i] = x_i @ np.linalg.pinv(X_centered.T @ X_centered) @ x_i.T
        
        # Check if test compounds are inside the domain
        inside_domain = h_test <= domain["h_star"]
        
        return inside_domain, h_test
    
    elif method == "distance":
        # Calculate minimum distance to training set for each test compound
        min_distances = np.zeros(X_test.shape[0])
        
        for i in range(X_test.shape[0]):
            # Calculate distances from this test point to all training points
            distances = np.sqrt(np.sum((X_test[i] - domain["X_train"]) ** 2, axis=1))
            min_distances[i] = np.min(distances)
        
        # Check if test compounds are inside the domain
        inside_domain = min_distances <= domain["threshold"]
        
        return inside_domain, min_distances
    
    elif method == "probability":
        # Calculate Mahalanobis distances for test samples
        from scipy.spatial.distance import mahalanobis
        
        m_distances = np.array([
            mahalanobis(x, domain["mean"], domain["inv_cov"]) 
            for x in X_test
        ])
        
        # Check if test compounds are inside the domain
        inside_domain = m_distances <= domain["threshold"]
        
        return inside_domain, m_distances
    
    else:
        raise ValueError(f"Unknown applicability domain method: {method}")


def create_stratified_folds(
    y: np.ndarray, 
    n_splits: int = 5, 
    method: str = "quantile", 
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create stratified folds for regression targets.
    
    For regression, standard k-fold CV doesn't stratify. This function
    creates folds that ensure similar target distributions in each fold.
    
    Parameters
    ----------
    y : np.ndarray
        Target values array.
    n_splits : int, default=5
        Number of folds.
    method : str, default="quantile"
        Method for stratification. Options: "quantile", "binning", "cluster".
    random_state : int, default=42
        Random state for reproducibility.
        
    Returns
    -------
    folds : List[Tuple[np.ndarray, np.ndarray]]
        List of (train_idx, test_idx) tuples for each fold.
    """
    np.random.seed(random_state)
    n_samples = len(y)
    
    if method == "quantile":
        # Stratify based on quantiles
        from sklearn.model_selection import KFold
        
        # Determine quantile groups
        n_bins = min(n_splits, 10)  # Don't create more bins than data can support
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.quantile(y, quantiles)
        
        # Assign samples to bins
        bin_indices = np.digitize(y, bin_edges[1:-1])
        
        # Create folds ensuring similar distribution of bins
        folds = []
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        # Group indices by bin
        bin_groups = [np.where(bin_indices == i)[0] for i in range(1, n_bins)]
        
        # Allocate indices to folds
        all_test_indices = [[] for _ in range(n_splits)]
        
        for bin_group in bin_groups:
            # Skip empty bins
            if len(bin_group) == 0:
                continue
                
            # Shuffle indices within this bin
            np.random.shuffle(bin_group)
            
            # Distribute indices across folds
            fold_sizes = np.array([len(bin_group) // n_splits] * n_splits)
            remainder = len(bin_group) % n_splits
            if remainder > 0:
                fold_sizes[:remainder] += 1
            
            start_idx = 0
            for fold_idx, fold_size in enumerate(fold_sizes):
                if fold_size > 0:
                    end_idx = start_idx + fold_size
                    fold_indices = bin_group[start_idx:end_idx]
                    all_test_indices[fold_idx].extend(fold_indices)
                    start_idx = end_idx
        
        # Convert list-based indices to numpy arrays and create folds
        for fold_idx in range(n_splits):
            test_idx = np.array(all_test_indices[fold_idx])
            train_idx = np.array([i for i in range(n_samples) if i not in test_idx])
            folds.append((train_idx, test_idx))
        
        return folds
    
    elif method == "binning":
        # Simpler approach using equal-width bins
        from sklearn.model_selection import StratifiedKFold
        
        # Create bins
        n_bins = min(n_splits * 2, 10)  # Use more bins than folds, but not too many
        bins = np.linspace(y.min(), y.max(), n_bins + 1)
        y_binned = np.digitize(y, bins[1:-1])
        
        # Use stratified k-fold on binned targets
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = [(train_idx, test_idx) for train_idx, test_idx in skf.split(np.zeros(len(y)), y_binned)]
        
        return folds
    
    elif method == "cluster":
        # Use clustering to create similar groups
        from sklearn.cluster import KMeans
        
        # Reshape y to 2D for KMeans
        y_2d = y.reshape(-1, 1)
        
        # Create clusters
        n_clusters = min(n_splits * 2, n_samples // 3)  # Avoid too many or too few clusters
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        clusters = kmeans.fit_predict(y_2d)
        
        # Create folds with similar cluster distributions
        from sklearn.model_selection import StratifiedKFold
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = [(train_idx, test_idx) for train_idx, test_idx in skf.split(np.zeros(len(y)), clusters)]
        
        return folds
    
    else:
        raise ValueError(f"Unknown stratification method: {method}")


def generate_y_randomization(
    y: np.ndarray, 
    n_permutations: int = 100, 
    random_state: int = 42
) -> List[np.ndarray]:
    """
    Generate Y-randomization (response permutation) test data.
    
    Parameters
    ----------
    y : np.ndarray
        Original target values.
    n_permutations : int, default=100
        Number of permutations to generate.
    random_state : int, default=42
        Random state for reproducibility.
        
    Returns
    -------
    permuted_y_list : List[np.ndarray]
        List of permuted target arrays.
    """
    np.random.seed(random_state)
    permuted_y_list = []
    
    for i in range(n_permutations):
        # Create a new permutation
        permuted_indices = np.random.permutation(len(y))
        permuted_y = y[permuted_indices]
        permuted_y_list.append(permuted_y)
    
    return permuted_y_list


# class DescriptorSelector:
#     """Class for selecting optimal descriptors using various methods."""
    
#     def __init__(
#         self, 
#         method: str = "vif",
#         threshold: float = 0.8,
#         max_features: int = None
#     ):
#         """
#         Initialize descriptor selector.
        
#         Parameters
#         ----------
#         method : str, default="vif"
#             Method for descriptor selection. Options: "vif", "correlation", "mutual_info", "lasso".
#         threshold : float, default=0.8
#             Threshold for selection criterion.
#         max_features : int, default=None
#             Maximum number of features to select.
#         """
#         self.method = method
#         self.threshold = threshold
#         self.max_features = max_features
#         self.selected_indices = None
#         self.selected_names = None
    
#     def fit(self, X: np.ndarray, y: np.ndarray, feature_names: np.ndarray) -> 'DescriptorSelector':
#         """
#         Fit the selector to identify optimal descriptors.
        
#         Parameters
#         ----------
#         X : np.ndarray
#             Feature matrix.
#         y : np.ndarray
#             Target values.
#         feature_names : np.ndarray
#             Array of feature names.
            
#         Returns
#         -------
#         self : DescriptorSelector
#             Fitted selector.
#         """
#         n_samples, n_features = X.shape
        
#         # Set default max_features if not specified
#         if self.max_features is None:
#             # Rule of thumb: at least 5 samples per feature
#             self.max_features = min(n_features, n_samples // 5)
#             logger.info(f"Setting max_features to {self.max_features} (n_samples / 5)")
        
#         if self.method == "vif":
#             # Select features based on Variance Inflation Factor
#             from statsmodels.stats.outliers_influence import variance_inflation_factor
            
#             # Start with all features
#             remaining_indices = list(range(n_features))
#             selected_indices = []
            
#             # Iteratively remove features with highest VIF
#             X_df = pd.DataFrame(X, columns=feature_names)
            
#             while len(remaining_indices) > 0:
#                 # Calculate VIF for current feature set
#                 X_current = X_df.iloc[:, remaining_indices].values
                
#                 if X_current.shape[1] == 1:
#                     # Only one feature left, keep it
#                     selected_indices.extend(remaining_indices)
#                     break
                
#                 # Calculate VIF for each feature
#                 vif_values = []
#                 for i in range(X_current.shape[1]):
#                     vif = variance_inflation_factor(X_current, i)
#                     vif_values.append((remaining_indices[i], vif))
                
#                 # Sort by VIF (descending)
#                 vif_values.sort(key=lambda x: x[1], reverse=True)
                
#                 # If highest VIF is below threshold, keep all remaining features
#                 if vif_values[0][1] < 10.0:  # Common VIF threshold is 10
#                     selected_indices.extend(remaining_indices)
#                     break
                
#                 # Otherwise, remove the feature with highest VIF
#                 feature_to_remove = vif_values[0][0]
#                 remaining_indices.remove(feature_to_remove)
                
#                 # If we reached max_features, stop
#                 if len(selected_indices) + len(remaining_indices) <= self.max_features:
#                     selected_indices.extend(remaining_indices)
#                     break
            
#             self.selected_indices = np.array(selected_indices)
        
#         elif self.method == "correlation":
#             # Select features based on correlation with target and low intercorrelation
            
#             # Calculate correlation with target
#             target_corr = np.array([np.corrcoef(X[:, i], y)[0, 1] for i in range(n_features)])
#             abs_target_corr = np.abs(target_corr)
            
#             # Sort features by correlation with target (descending)
#             sorted_indices = np.argsort(-abs_target_corr)
            
#             # Calculate correlation matrix
#             corr_matrix = np.corrcoef(X, rowvar=False)
            
#             # Initialize with the feature most correlated with target
#             selected_indices = [sorted_indices[0]]
            
#             # Iteratively add features with high target correlation but low correlation with already selected
#             for idx in sorted_indices[1:]:
#                 # Check correlation with already selected features
#                 is_correlated = False
#                 for sel_idx in selected_indices:
#                     if abs(corr_matrix[idx, sel_idx]) > self.threshold:
#                         is_correlated = True
#                         break
                
#                 # If not correlated with existing features, add it
#                 if not is_correlated:
#                     selected_indices.append(idx)
                
#                 # Stop if we reached max_features
#                 if len(selected_indices) >= self.max_features:
#                     break
            
#             self.selected_indices = np.array(selected_indices)
        
#         elif self.method == "mutual_info":
#             # Select features based on mutual information
#             from sklearn.feature_selection import mutual_info_regression
            
#             # Calculate mutual information with target
#             mi_scores = mutual_info_regression(X, y, random_state=42)
            
#             # Sort features by mutual information (descending)
#             sorted_indices = np.argsort(-mi_scores)
            
#             # Take top max_features
#             self.selected_indices = sorted_indices[:self.max_features]
        
#         elif self.method == "lasso":
#             # Use LASSO for feature selection
#             from sklearn.linear_model import LassoCV
            
#             # Find optimal alpha using cross-validation
#             lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
#             lasso.fit(X, y)
            
#             # Select features with non-zero coefficients
#             selected_indices = np.where(abs(lasso.coef_) > 0)[0]
            
#             # If too many features selected, take top max_features by coefficient magnitude
#             if len(selected_indices) > self.max_features:
#                 coef_magnitude = abs(lasso.coef_[selected_indices])
#                 top_indices = np.argsort(-coef_magnitude)[:self.max_features]
#                 self.selected_indices = selected_indices[top_indices]
#             else:
#                 self.selected_indices = selected_indices
        
#         else:
#             raise ValueError(f"Unknown descriptor selection method: {self.method}")
        
#         # Store selected feature names
#         self.selected_names = feature_names[self.selected_indices]
        
#         logger.info(f"Selected {len(self.selected_indices)} features using {self.method} method")
#         logger.info(f"Selected features: {self.selected_names}")
        
#         return self
    
#     def transform(self, X: np.ndarray) -> np.ndarray:
#         """
#         Transform data by selecting only the chosen descriptors.
        
#         Parameters
#         ----------
#         X : np.ndarray
#             Feature matrix.
            
#         Returns
#         -------
#         X_selected : np.ndarray
#             Transformed feature matrix with only selected features.
#         """
#         if self.selected_indices is None:
#             raise ValueError("Selector must be fitted before transform")
        
#         return X[:, self.selected_indices]
    
#     def fit_transform(self, X: np.ndarray, y: np.ndarray, feature_names: np.ndarray) -> np.ndarray:
#         """
#         Fit the selector and transform data in one step.
        
#         Parameters
#         ----------
#         X : np.ndarray
#             Feature matrix.
#         y : np.ndarray
#             Target values.
#         feature_names : np.ndarray
#             Array of feature names.
            
#         Returns
#         -------
#         X_selected : np.ndarray
#             Transformed feature matrix with only selected features.
#         """
#         self.fit(X, y, feature_names)
#         return self.transform(X)

class DescriptorSelector:
    """Class for selecting optimal descriptors using various methods."""
    
    def __init__(
        self, 
        method: str = "vif",
        threshold: float = 0.8,
        max_features: int = None
    ):
        """
        Initialize descriptor selector.
        
        Parameters
        ----------
        method : str, default="vif"
            Method for descriptor selection. Options: "vif", "correlation", "mutual_info", "lasso".
        threshold : float, default=0.8
            Threshold for selection criterion.
        max_features : int, default=None
            Maximum number of features to select.
        """
        self.method = method
        self.threshold = threshold
        self.max_features = max_features
        self.selected_indices = None
        self.selected_names = None
    
    def _select_top_features(self, scores: np.ndarray, n_select: int) -> np.ndarray:
        """
        Select top features based on scores.
        
        Parameters
        ----------
        scores : np.ndarray
            Feature importance scores.
        n_select : int
            Number of features to select.
            
        Returns
        -------
        selected_indices : np.ndarray
            Indices of selected features.
        """
        # Ensure we don't select more features than available
        n_select = min(n_select, len(scores))
        
        # Get indices of top features
        if n_select == 0:
            return np.array([], dtype=int)
        
        # Sort by score (descending) and take top n
        sorted_indices = np.argsort(-scores)
        return sorted_indices[:n_select]
    
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: np.ndarray) -> 'DescriptorSelector':
        """
        Fit the selector to identify optimal descriptors.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        feature_names : np.ndarray
            Array of feature names.
            
        Returns
        -------
        self : DescriptorSelector
            Fitted selector.
        """
        n_samples, n_features = X.shape
        
        # Set default max_features if not specified
        if self.max_features is None:
            # Rule of thumb: at least 5 samples per feature
            self.max_features = min(n_features, n_samples // 5)
            logger.info(f"Setting max_features to {self.max_features} (n_samples / 5)")
        
        # Ensure max_features doesn't exceed theoretical maximum
        actual_max_features = min(self.max_features, n_features, n_samples // 5)
        
        if self.method == "vif":
            # Select features based on Variance Inflation Factor
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            
            # Start with all features
            remaining_indices = list(range(n_features))
            selected_indices = []
            
            # Iteratively remove features with highest VIF
            X_df = pd.DataFrame(X, columns=feature_names)
            
            while len(remaining_indices) > 0 and len(selected_indices) < actual_max_features:
                # Calculate VIF for current feature set
                X_current = X_df.iloc[:, remaining_indices].values
                
                if X_current.shape[1] == 1:
                    # Only one feature left, keep it if we haven't reached max_features
                    if len(selected_indices) < actual_max_features:
                        selected_indices.extend(remaining_indices)
                    break
                
                # Calculate VIF for each feature
                vif_values = []
                for i in range(X_current.shape[1]):
                    try:
                        vif = variance_inflation_factor(X_current, i)
                        vif_values.append((remaining_indices[i], vif))
                    except:
                        # If VIF calculation fails (e.g., due to perfect collinearity), assign high VIF
                        vif_values.append((remaining_indices[i], float('inf')))
                
                # Sort by VIF (descending)
                vif_values.sort(key=lambda x: x[1], reverse=True)
                
                # If highest VIF is below threshold, keep all remaining features (up to max)
                if vif_values[0][1] < 10.0:  # Common VIF threshold is 10
                    n_to_add = min(len(remaining_indices), actual_max_features - len(selected_indices))
                    # Add features with lowest VIF first
                    vif_values.sort(key=lambda x: x[1])  # Sort by VIF (ascending)
                    features_to_add = [x[0] for x in vif_values[:n_to_add]]
                    selected_indices.extend(features_to_add)
                    break
                
                # Otherwise, remove the feature with highest VIF
                feature_to_remove = vif_values[0][0]
                remaining_indices.remove(feature_to_remove)
            
            self.selected_indices = np.array(selected_indices[:actual_max_features])
        
        elif self.method == "correlation":
            # Select features based on correlation with target and low intercorrelation
            
            # Calculate correlation with target
            target_corr = np.array([np.corrcoef(X[:, i], y)[0, 1] for i in range(n_features)])
            abs_target_corr = np.abs(target_corr)
            
            # Sort features by correlation with target (descending)
            sorted_indices = np.argsort(-abs_target_corr)
            
            # Calculate correlation matrix
            corr_matrix = np.corrcoef(X, rowvar=False)
            
            # Initialize with the feature most correlated with target
            selected_indices = [sorted_indices[0]]
            
            # Iteratively add features with high target correlation but low correlation with already selected
            for idx in sorted_indices[1:]:
                if len(selected_indices) >= actual_max_features:
                    break
                
                # Check correlation with already selected features
                is_correlated = False
                for sel_idx in selected_indices:
                    if abs(corr_matrix[idx, sel_idx]) > self.threshold:
                        is_correlated = True
                        break
                
                # If not correlated with existing features, add it
                if not is_correlated:
                    selected_indices.append(idx)
            
            self.selected_indices = np.array(selected_indices)
        
        elif self.method == "mutual_info":
            # Select features based on mutual information
            from sklearn.feature_selection import mutual_info_regression
            
            # Calculate mutual information with target
            mi_scores = mutual_info_regression(X, y, random_state=42)
            
            # Select top features based on mutual information scores
            self.selected_indices = self._select_top_features(mi_scores, actual_max_features)
        
        elif self.method == "lasso":
            # Use LASSO for feature selection
            from sklearn.linear_model import LassoCV
            
            # Find optimal alpha using cross-validation
            lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
            lasso.fit(X, y)
            
            # Get feature importance (absolute coefficient values)
            feature_importance = np.abs(lasso.coef_)
            
            # Select top features based on coefficient magnitude
            self.selected_indices = self._select_top_features(feature_importance, actual_max_features)
        
        else:
            raise ValueError(f"Unknown descriptor selection method: {self.method}")
        
        # Ensure we never exceed max_features
        self.selected_indices = self.selected_indices[:actual_max_features]
        
        # Store selected feature names
        self.selected_names = feature_names[self.selected_indices]
        
        logger.info(f"Selected {len(self.selected_indices)} features using {self.method} method")
        logger.info(f"Selected features: {self.selected_names}")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data by selecting only the chosen descriptors.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
            
        Returns
        -------
        X_selected : np.ndarray
            Transformed feature matrix with only selected features.
        """
        if self.selected_indices is None:
            raise ValueError("Selector must be fitted before transform")
        
        return X[:, self.selected_indices]
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray, feature_names: np.ndarray) -> np.ndarray:
        """
        Fit the selector and transform data in one step.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Target values.
        feature_names : np.ndarray
            Array of feature names.
            
        Returns
        -------
        X_selected : np.ndarray
            Transformed feature matrix with only selected features.
        """
        self.fit(X, y, feature_names)
        return self.transform(X)