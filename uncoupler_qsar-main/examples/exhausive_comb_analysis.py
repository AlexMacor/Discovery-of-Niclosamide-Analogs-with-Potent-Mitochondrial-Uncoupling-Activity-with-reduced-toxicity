#!/usr/bin/env python3
"""
Extended workflow for UncouplerQSAR package with feature bootstrapping analysis.

This script extends the exhaustive feature combination workflow to provide
statistical analysis of feature importance and contribution through
a bootstrapping approach using all combination results.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import multiprocessing
from joblib import Parallel, delayed
from functools import partial
import argparse
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from uncoupler_qsar.data import (
    load_features, 
    load_targets, 
    merge_features_targets
)
from uncoupler_qsar.modeling import UncouplerQSARModel
from uncoupler_qsar.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_chemical_space,
    plot_y_randomization_test
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run exhaustive combination QSAR workflow with bootstrapping analysis')
parser.add_argument('--features', type=str, default="data/updated_feature/nic_alessio_features-updated.csv",
                    help='Path to features file')
parser.add_argument('--targets', type=str, default="data/updated_feature/nic_all_activity_updated.csv",
                    help='Path to targets file')
parser.add_argument('--results', type=str, default="results/feature_bootstrapping_analysis",
                    help='Path to results directory')
parser.add_argument('--n_jobs', type=int, default=multiprocessing.cpu_count(),
                    help='Number of CPU cores to use')
parser.add_argument('--n_features', type=int, default=6, 
                    help='Number of features to select in each combination')
parser.add_argument('--max_features', type=int, default=12,
                    help='Maximum number of features to consider')
parser.add_argument('--significance', type=float, default=0.01,
                    help='Significance level for statistical tests')
parser.add_argument('--min_q2_threshold', type=float, default=0.5,
                    help='Minimum Q² threshold for considering a "good" model')
args = parser.parse_args()


RESULTS_DIR = args.results
FEATURES_FILE = args.features
TARGETS_FILE = args.targets

# Create output directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Set number of CPU cores to use
N_JOBS = args.n_jobs
logger.info(f"Using {N_JOBS} CPU cores for parallel processing")

def evaluate_feature_combination(combo_indices, X_df, y_series, cv_method, model_params, selected_feature_names):
    """Evaluate a single feature combination using pandas DataFrames throughout."""
    # Extract feature subset
    combo_feature_names = [selected_feature_names[i] for i in combo_indices]
    X_combo_df = X_df[combo_feature_names]
    
    # Initialize DataFrames to store cross-validation results
    y_true_all = pd.Series(dtype=float)
    y_pred_all = pd.Series(dtype=float)
    
    # Create the model
    model = UncouplerQSARModel(**model_params)
    
    # Perform cross-validation
    for train_idx, test_idx in cv_method.split(X_combo_df):
        # Use iloc to maintain the original index
        X_train = X_combo_df.iloc[train_idx]
        X_test = X_combo_df.iloc[test_idx]
        y_train = y_series.iloc[train_idx]
        y_test = y_series.iloc[test_idx]
        
        # Fit model - pass the index values as sample names
        model.fit(X_train.values, y_train.values, combo_feature_names, 
                  X_train.index.tolist())
        
        # Predict
        y_pred = model.predict(X_test.values)
        
        # Store results with original indices
        y_true_fold = pd.Series(y_test.values, index=y_test.index)
        y_pred_fold = pd.Series(y_pred, index=y_test.index)
        
        # Concatenate while preserving indices
        y_true_all = pd.concat([y_true_all, y_true_fold])
        y_pred_all = pd.concat([y_pred_all, y_pred_fold])
    
    # Calculate metrics
    q2 = r2_score(y_true_all, y_pred_all)
    rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
    mae = mean_absolute_error(y_true_all, y_pred_all)
    
    return {
        "feature_indices": combo_indices,
        "feature_names": combo_feature_names,
        "metrics": {
            "q2": q2,
            "rmse": rmse,
            "mae": mae
        },
        "y_true": y_true_all,
        "y_pred": y_pred_all
    }

def analyze_feature_bootstrapping(results_list, feature_names, min_q2_threshold=0.5, significance_level=0.05):
    """
    Analyze feature importance using bootstrapping from exhaustive feature combinations.
    
    Parameters
    ----------
    results_list : List
        List of dictionaries containing results from feature combinations.
    feature_names : List
        List of all feature names.
    min_q2_threshold : float, default=0.5
        Minimum Q² threshold for considering a model "good."
    significance_level : float, default=0.05
        Significance level for statistical tests.
        
    Returns
    -------
    bootstrap_results : Dict
        Dictionary containing bootstrapping analysis results.
    """
    logger.info(f"Performing bootstrapping analysis on {len(results_list)} feature combinations")
    
    # Extract Q² values for all combinations
    q2_values = [result['metrics']['q2'] for result in results_list]
    rmse_values = [result['metrics']['rmse'] for result in results_list]
    mae_values = [result['metrics']['mae'] for result in results_list]
    
    # Create a DataFrame with all results
    all_results_df = pd.DataFrame({
        'q2': q2_values,
        'rmse': rmse_values,
        'mae': mae_values
    })
    
    # Add binary columns for feature inclusion in each combination
    for i, feature in enumerate(feature_names):
        all_results_df[f'has_{feature}'] = [
            1 if i in result['feature_indices'] else 0 
            for result in results_list
        ]
    
    # Calculate overall statistics
    q2_mean = np.mean(q2_values)
    q2_std = np.std(q2_values)
    q2_median = np.median(q2_values)
    q2_min = np.min(q2_values)
    q2_max = np.max(q2_values)
    
    logger.info(f"Q² statistics: mean={q2_mean:.3f}, std={q2_std:.3f}, median={q2_median:.3f}, min={q2_min:.3f}, max={q2_max:.3f}")
    
    # Find "good" models based on threshold
    good_models = all_results_df[all_results_df['q2'] >= min_q2_threshold]
    n_good_models = len(good_models)
    pct_good_models = 100 * n_good_models / len(all_results_df) if len(all_results_df) > 0 else 0
    
    logger.info(f"Found {n_good_models} 'good' models (Q² ≥ {min_q2_threshold}) out of {len(all_results_df)} ({pct_good_models:.1f}%)")
    
    # Initialize feature importance statistics
    feature_stats = []
    
    # Calculate statistics for each feature
    for i, feature in enumerate(feature_names):
        # Get models with and without this feature
        has_feature = all_results_df[f'has_{feature}'] == 1
        models_with_feature = all_results_df[has_feature]
        models_without_feature = all_results_df[~has_feature]
        
        # Skip if no models with or without this feature
        if len(models_with_feature) == 0 or len(models_without_feature) == 0:
            continue
        
        # Calculate metrics
        n_models_with_feature = len(models_with_feature)
        n_good_with_feature = len(models_with_feature[models_with_feature['q2'] >= min_q2_threshold])
        pct_good_with_feature = 100 * n_good_with_feature / n_models_with_feature if n_models_with_feature > 0 else 0
        
        mean_q2_with = models_with_feature['q2'].mean()
        mean_q2_without = models_without_feature['q2'].mean()
        median_q2_with = models_with_feature['q2'].median()
        median_q2_without = models_without_feature['q2'].median()
        
        # Statistical tests
        # Mann-Whitney U test (non-parametric)
        u_stat, p_value_mw = stats.mannwhitneyu(
            models_with_feature['q2'], 
            models_without_feature['q2'],
            alternative='greater'  # Test if models with feature are better
        )
        
        # t-test
        t_stat, p_value_t = stats.ttest_ind(
            models_with_feature['q2'],
            models_without_feature['q2'],
            equal_var=False,  # Welch's t-test (doesn't assume equal variance)
            alternative='greater'  # Test if models with feature are better
        )
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(
            ((len(models_with_feature) - 1) * models_with_feature['q2'].std()**2 + 
             (len(models_without_feature) - 1) * models_without_feature['q2'].std()**2) / 
            (len(models_with_feature) + len(models_without_feature) - 2)
        )
        cohen_d = (mean_q2_with - mean_q2_without) / pooled_std if pooled_std > 0 else 0
        
        # Add to feature statistics
        feature_stats.append({
            'feature': feature,
            'n_models_with_feature': n_models_with_feature,
            'n_good_with_feature': n_good_with_feature,
            'pct_good_with_feature': pct_good_with_feature,
            'mean_q2_with': mean_q2_with,
            'mean_q2_without': mean_q2_without,
            'median_q2_with': median_q2_with,
            'median_q2_without': median_q2_without,
            'q2_diff': mean_q2_with - mean_q2_without,
            'p_value_mw': p_value_mw,
            'p_value_t': p_value_t,
            'cohen_d': cohen_d
        })
    
    # Convert to DataFrame and sort by effect on Q²
    feature_stats_df = pd.DataFrame(feature_stats)
    if not feature_stats_df.empty:
        feature_stats_df = feature_stats_df.sort_values('q2_diff', ascending=False)
        
        # Apply multiple testing correction
        if len(feature_stats_df) > 1:
            # Benjamini-Hochberg procedure for controlling false discovery rate
            _, p_corrected_mw, _, _ = multipletests(
                feature_stats_df['p_value_mw'], 
                alpha=significance_level, 
                method='fdr_bh'
            )
            
            _, p_corrected_t, _, _ = multipletests(
                feature_stats_df['p_value_t'], 
                alpha=significance_level, 
                method='fdr_bh'
            )
            
            feature_stats_df['p_value_mw_adjusted'] = p_corrected_mw
            feature_stats_df['p_value_t_adjusted'] = p_corrected_t
            
            # Determine statistical significance
            feature_stats_df['significant_mw'] = feature_stats_df['p_value_mw_adjusted'] < significance_level
            feature_stats_df['significant_t'] = feature_stats_df['p_value_t_adjusted'] < significance_level
        else:
            # Only one feature, no correction needed
            feature_stats_df['p_value_mw_adjusted'] = feature_stats_df['p_value_mw']
            feature_stats_df['p_value_t_adjusted'] = feature_stats_df['p_value_t']
            feature_stats_df['significant_mw'] = feature_stats_df['p_value_mw'] < significance_level
            feature_stats_df['significant_t'] = feature_stats_df['p_value_t'] < significance_level
    
    # Calculate feature frequency in top models
    top_10pct_idx = int(0.1 * len(results_list))
    if top_10pct_idx > 0:
        top_models = sorted(results_list, key=lambda x: x['metrics']['q2'], reverse=True)[:top_10pct_idx]
        
        # Count frequency of each feature in top models
        feature_counts = {i: 0 for i in range(len(feature_names))}
        for model in top_models:
            for idx in model['feature_indices']:
                feature_counts[idx] += 1
        
        # Calculate frequency as percentage
        feature_frequency = {
            feature_names[i]: {
                'count': count,
                'frequency': 100 * count / len(top_models) if len(top_models) > 0 else 0
            }
            for i, count in feature_counts.items()
        }
    else:
        feature_frequency = {feature: {'count': 0, 'frequency': 0} for feature in feature_names}
    
    # Fit multivariate regression to estimate feature contributions
    # This treats feature inclusion as predictors of model performance
    X_reg = all_results_df[[f'has_{feature}' for feature in feature_names]]
    y_reg = all_results_df['q2']
    
    # Add constant for intercept
    X_reg = sm.add_constant(X_reg)
    
    # Fit OLS model
    try:
        model = sm.OLS(y_reg, X_reg)
        results = model.fit()
        
        # Extract coefficients and p-values
        coef = results.params.values[1:]  # Skip intercept
        p_values = results.pvalues.values[1:]  # Skip intercept
        
        # Create regression results
        regression_results = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coef,
            'p_value': p_values,
            'significant': p_values < significance_level
        }).sort_values('coefficient', ascending=False)
    except Exception as e:
        logger.warning(f"Error fitting multivariate regression: {str(e)}")
        regression_results = pd.DataFrame()
    
    # Return comprehensive bootstrapping results
    return {
        'overall_stats': {
            'n_combinations': len(results_list),
            'q2_mean': q2_mean,
            'q2_std': q2_std,
            'q2_median': q2_median,
            'q2_min': q2_min,
            'q2_max': q2_max,
            'n_good_models': n_good_models,
            'pct_good_models': pct_good_models
        },
        'feature_stats': feature_stats_df,
        'feature_frequency': feature_frequency,
        'regression_results': regression_results,
        'all_results_df': all_results_df
    }

def create_feature_bootstrapping_visualizations(bootstrap_results, output_path, title="Feature Bootstrapping Analysis"):
    """
    Create comprehensive visualizations for feature bootstrapping analysis.
    
    Parameters
    ----------
    bootstrap_results : Dict
        Dictionary with bootstrapping analysis results.
    output_path : str
        Path to save the visualization PDF.
    title : str, default="Feature Bootstrapping Analysis"
        Title for the visualization dashboard.
    """
    with PdfPages(output_path) as pdf:
        # Page 1: Overall Performance Distribution
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        
        # Q² distribution
        sns.histplot(bootstrap_results['all_results_df']['q2'], kde=True, ax=axs[0])
        axs[0].set_title("Distribution of Q² Values Across All Models", fontweight='bold')
        axs[0].set_xlabel("Q² Value", fontweight='bold')
        axs[0].set_ylabel("Frequency", fontweight='bold')
        
        # Add median and mean lines
        axs[0].axvline(
            bootstrap_results['overall_stats']['q2_median'], 
            color='red', 
            linestyle='--', 
            label=f"Median: {bootstrap_results['overall_stats']['q2_median']:.3f}"
        )
        axs[0].axvline(
            bootstrap_results['overall_stats']['q2_mean'], 
            color='green', 
            linestyle='--', 
            label=f"Mean: {bootstrap_results['overall_stats']['q2_mean']:.3f}"
        )
        axs[0].legend()
        
        # RMSE distribution
        sns.histplot(bootstrap_results['all_results_df']['rmse'], kde=True, ax=axs[1])
        axs[1].set_title("Distribution of RMSE Values Across All Models", fontweight='bold')
        axs[1].set_xlabel("RMSE Value", fontweight='bold')
        axs[1].set_ylabel("Frequency", fontweight='bold')
        
        # Add overall title
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        
        # Page 2: Feature Impact on Q² (Effect Size)
        if not bootstrap_results['feature_stats'].empty:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Sort by effect on Q²
            sorted_df = bootstrap_results['feature_stats'].sort_values('q2_diff', ascending=True)
            
            # Create color mapping for significance
            colors = sorted_df['significant_mw'].map({True: 'green', False: 'gray'})
            
            # Create horizontal bar plot
            bars = ax.barh(sorted_df['feature'], sorted_df['q2_diff'], color=colors, alpha=0.7)
            
            # Add value labels
            for i, bar in enumerate(bars):
                ax.text(
                    bar.get_width() + 0.01 if bar.get_width() >= 0 else bar.get_width() - 0.03,
                    bar.get_y() + bar.get_height() / 2,
                    f"{sorted_df['q2_diff'].iloc[i]:.3f}",
                    va='center',
                    fontsize=9
                )
            
            ax.set_title("Impact of Features on Model Performance (Q²)", fontweight='bold')
            ax.set_xlabel("Mean Q² Difference (With Feature - Without Feature)", fontweight='bold')
            ax.set_ylabel("Feature", fontweight='bold')
            
            # Add legend for significance
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='green', alpha=0.7, label='Statistically Significant'),
                Patch(facecolor='gray', alpha=0.7, label='Not Significant')
            ]
            ax.legend(handles=legend_elements, loc='lower right')
            
            # Add zero line
            ax.axvline(0, color='black', linestyle='-', alpha=0.3)
            
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 3: Feature Frequency in Top Models
        if bootstrap_results['feature_frequency']:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Extract frequency data
            features = list(bootstrap_results['feature_frequency'].keys())
            frequencies = [bootstrap_results['feature_frequency'][f]['frequency'] for f in features]
            
            # Sort by frequency
            sorted_indices = np.argsort(frequencies)
            sorted_features = [features[i] for i in sorted_indices]
            sorted_frequencies = [frequencies[i] for i in sorted_indices]
            
            # Create horizontal bar plot
            bars = ax.barh(sorted_features, sorted_frequencies, color='skyblue', alpha=0.7)
            
            # Add value labels
            for i, bar in enumerate(bars):
                ax.text(
                    bar.get_width() + 1,
                    bar.get_y() + bar.get_height() / 2,
                    f"{sorted_frequencies[i]:.1f}%",
                    va='center',
                    fontsize=9
                )
            
            ax.set_title("Feature Frequency in Top 10% Models", fontweight='bold')
            ax.set_xlabel("Frequency (%)", fontweight='bold')
            ax.set_ylabel("Feature", fontweight='bold')
            ax.set_xlim(0, 100)
            
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        
        
        
        # Page 5: Conditional Q² Distributions
        if not bootstrap_results['feature_stats'].empty:
            # Take top N features by effect size
            top_n = min(4, len(bootstrap_results['feature_stats']))
            top_features = bootstrap_results['feature_stats'].nlargest(top_n, 'q2_diff')['feature'].tolist()
            
            fig, axs = plt.subplots(2, 2, figsize=(12, 10))
            axs = axs.flatten()
            
            for i, feature in enumerate(top_features):
                if i < len(axs):
                    # Split data by feature presence
                    with_feature = bootstrap_results['all_results_df'][bootstrap_results['all_results_df'][f'has_{feature}'] == 1]['q2']
                    without_feature = bootstrap_results['all_results_df'][bootstrap_results['all_results_df'][f'has_{feature}'] == 0]['q2']
                    
                    # Plot KDE
                    sns.kdeplot(with_feature, ax=axs[i], label=f"With {feature}", color='green')
                    sns.kdeplot(without_feature, ax=axs[i], label=f"Without {feature}", color='red')
                    
                    # Add mean lines
                    mean_with = with_feature.mean()
                    mean_without = without_feature.mean()
                    
                    axs[i].axvline(mean_with, color='green', linestyle='--', label=f"Mean: {mean_with:.3f}")
                    axs[i].axvline(mean_without, color='red', linestyle='--', label=f"Mean: {mean_without:.3f}")
                    
                    # Add statistical test result
                    feature_stats = bootstrap_results['feature_stats'][bootstrap_results['feature_stats']['feature'] == feature]
                    if not feature_stats.empty:
                        p_value = feature_stats['p_value_mw_adjusted'].values[0]
                        significant = p_value < 0.05
                        
                        axs[i].set_title(
                            f"Q² Distribution: {feature}" + 
                            f"\n(p={'<0.001' if p_value < 0.001 else f'{p_value:.3f}'}, " + 
                            f"{'Significant' if significant else 'Not Significant'})",
                            fontweight='bold'
                        )
                    else:
                        axs[i].set_title(f"Q² Distribution: {feature}", fontweight='bold')
                    
                    axs[i].set_xlabel("Q² Value", fontweight='bold')
                    axs[i].set_ylabel("Density", fontweight='bold')
                    axs[i].legend()
            
            # Hide empty subplots if any
            for j in range(i+1, len(axs)):
                axs[j].set_visible(False)
            
            fig.suptitle("Feature-Conditional Q² Distributions (Top Features)", fontsize=16, fontweight='bold')
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        
        # Page 6: Feature Correlation Matrix
        if not bootstrap_results['all_results_df'].empty:
            # Create correlation matrix for features in good models
            fig, ax = plt.subplots(figsize=(12, 10))
            
            # Extract feature columns
            feature_cols = [col for col in bootstrap_results['all_results_df'].columns if col.startswith('has_')]
            feature_names = [col.replace('has_', '') for col in feature_cols]
            
            # Calculate correlation matrix
            corr_matrix = bootstrap_results['all_results_df'][feature_cols].corr()
            
            # Rename index and columns
            corr_matrix.index = feature_names
            corr_matrix.columns = feature_names
            
            # Create heatmap
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            cmap = sns.diverging_palette(230, 20, as_cmap=True)
            
            sns.heatmap(
                corr_matrix, 
                mask=mask,
                cmap=cmap,
                vmax=1,
                vmin=-1,
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                annot=True,
                fmt=".2f",
                ax=ax
            )
            
            ax.set_title("Feature Co-occurrence Correlation Matrix", fontweight='bold')
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    
    logger.info(f"Feature bootstrapping visualizations saved to {output_path}")

def run_workflow():
    """Run the complete QSAR modeling workflow with feature bootstrapping analysis."""
    logger.info("Starting QSAR modeling workflow with feature bootstrapping analysis")

    # Step 1: Load and preprocess data
    logger.info("Step 1: Loading and preprocessing data")
    X, data_X, feature_names, scaler, original_df = load_features(FEATURES_FILE)
    feature_name_col = original_df.iloc[:, 0].name  # Get the column name first
    feature_sample_names = original_df[feature_name_col].values  # Then get the values
    y_df, target_columns, target_name_col = load_targets(TARGETS_FILE)
    
    # Create DataFrames for merging
    feature_df = pd.DataFrame(data_X, columns=feature_names)
    feature_df.insert(0, "Name", feature_sample_names)
    
    target_df = pd.DataFrame(y_df)
    target_df.insert(0, "Name", target_name_col)
    
    # Merge datasets
    merged_df, sample_names, _ = merge_features_targets(
        feature_df, target_df, "Name", "Name"
    )
    
    # Set the Name column as index to maintain sample identity
    merged_df.set_index("Name", inplace=True)
    
    # Add validation check for the first few samples to verify data alignment
    print("\n=== Checking sample names and target values ===")
    for i in range(min(5, len(merged_df.index))):
        print(f"Sample {i}: Name={merged_df.index[i]}")
        print(f"  Feature values: {merged_df[feature_names].iloc[i, 0:3].values}...")  # Show first 3 features
        for target in target_columns:
            print(f"  Target '{target}': {merged_df[target].iloc[i]}")
    print("============================================\n")
        
    # Define models to try
    models = [
        ("SVR", {"algorithm": "svm", "algorithm_params": {"kernel": "rbf", "C": 10.0}, "feature_selection": False, "optimize_hyperparams": False}),
        # ("Lasso", {"algorithm": "lasso", "algorithm_params": {"alpha": 0.1}, "feature_selection": False, "optimize_hyperparams": False}),
    ]
    
    # Config for feature combinations
    n_features_total = min(args.max_features, len(feature_names))  # Maximum number of features to consider
    n_features_to_select = args.n_features  # Number of features to select in each combination
    
    # Define cross-validation methods to use
    cv_methods = {
        "LOOCV": LeaveOneOut(),  # LOOCV - more rigorous but slower
        "KFold": KFold(n_splits=5, shuffle=True, random_state=42)  # 5-fold CV - faster
    }
    
    # Store all results for bootstrapping analysis
    all_bootstrap_results = {}
    
    # Loop through all target columns
    for target in target_columns:
        logger.info(f"Processing target: {target}")
        
        # Create target-specific results directory
        target_results_dir = os.path.join(RESULTS_DIR, target)
        os.makedirs(target_results_dir, exist_ok=True)
        
        # Work with pandas Series for the target
        y_series = merged_df[target]
        
        logger.info(f"Data loaded: {merged_df.shape[0]} samples, {len(feature_names)} features")
        logger.info(f"Target: {target}")
        
        # Select only the first n_features_total features for exhaustive search
        # to keep the computational cost manageable
        if len(feature_names) > n_features_total:
            logger.info(f"Limiting exhaustive search to first {n_features_total} features")
            selected_feature_indices = list(range(n_features_total))
            selected_feature_names = [feature_names[i] for i in selected_feature_indices]
            X_selected_df = merged_df[selected_feature_names]
        else:
            selected_feature_indices = list(range(len(feature_names)))
            selected_feature_names = feature_names.copy()
            X_selected_df = merged_df[feature_names]
            
        # Step 2: Generate all possible feature combinations
        logger.info(f"Step 2: Generating all possible combinations of {n_features_to_select} features")
        feature_combinations = list(itertools.combinations(range(len(selected_feature_names)), n_features_to_select))
        logger.info(f"Total combinations to evaluate: {len(feature_combinations)}")
        
        # Initialize results tracking for each CV method
        all_cv_results = {}
        
        # Loop through each CV method
        for cv_name, cv_method in cv_methods.items():
            logger.info(f"Using cross-validation method: {cv_name}")
            
            # Create CV-specific results directory
            cv_results_dir = os.path.join(target_results_dir, cv_name)
            os.makedirs(cv_results_dir, exist_ok=True)
            
            # Initialize tracking for ALL combinations and best result
            all_combination_results = []
            best_combination_results = {}
            
            # Step 3: Evaluate all feature combinations for each model
            logger.info(f"Step 3: Evaluating all feature combinations for each model using {cv_name}")
            
            for model_name, model_params in models:
                logger.info(f"Evaluating feature combinations for {model_name} with {cv_name}")
                
                # Create a partial function with fixed parameters
                evaluate_combo = partial(
                    evaluate_feature_combination,
                    X_df=X_selected_df,
                    y_series=y_series,
                    cv_method=cv_method,
                    model_params=model_params,
                    selected_feature_names=selected_feature_names
                )
                
                # Process combinations in parallel
                logger.info(f"Running parallel evaluation on {N_JOBS} cores")
                results = Parallel(n_jobs=N_JOBS, verbose=10)(
                    delayed(evaluate_combo)(combo_indices) for combo_indices in feature_combinations
                )
                
                # Store ALL results
                all_combination_results.extend([{**r, 'model': model_name} for r in results])
                
                # Find the best combination
                best_result = max(results, key=lambda x: x["metrics"]["q2"])
                best_q2 = best_result["metrics"]["q2"]
                best_combination = best_result["feature_indices"]
                best_combination_results_dict = best_result
                
                logger.info(f"Best Q² for {model_name} with {cv_name}: {best_q2:.3f}")
                
                # Store best combination for this model
                if best_combination is not None:
                    best_combination_results[model_name] = best_combination_results_dict
                    
                    # Fit final model on the entire dataset using best feature combination
                    best_feature_names = [selected_feature_names[i] for i in best_combination]
                    X_best_df = X_selected_df[best_feature_names]
                    
                    final_model = UncouplerQSARModel(**model_params)
                    final_model.fit(X_best_df.values, y_series.values, best_feature_names, X_best_df.index.tolist())
                    
                    # Add this line to calculate cv_metrics before Y-randomization
                    final_model.evaluate(X_best_df.values, y_series.values)
                    
                    # Calculate feature importance
                    importance = final_model.feature_importance(X_best_df.values, y_series.values)
                    
                    # Now perform Y-randomization
                    y_rand_results = final_model.perform_y_randomization(X_best_df.values, y_series.values, n_permutations=50)
                    
                    # Store additional results
                    best_combination_results[model_name]["model"] = final_model
                    best_combination_results[model_name]["importance"] = importance
                    best_combination_results[model_name]["y_rand_results"] = y_rand_results
                    
                    # Create visualizations for best combination
                    metrics = best_combination_results[model_name]["metrics"]
                    logger.info(f"Best feature combination for {model_name} with {cv_name}: {best_feature_names}")
                    logger.info(f"Metrics: Q²={metrics['q2']:.3f}, RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}")
                    
                    # Verify alignment of sample names and predictions
                    y_true_series = best_combination_results[model_name]["y_true"]
                    y_pred_series = best_combination_results[model_name]["y_pred"]
                    
                    # Ensure they have the same index
                    assert y_true_series.index.equals(y_pred_series.index), "Index mismatch between true and predicted values"
                    
                    # Plot actual vs predicted
                    fig1 = plot_actual_vs_predicted(
                        y_true_series.values,
                        y_pred_series.values,
                        sample_names=y_true_series.index.tolist(),
                        title=f"Actual vs. Predicted ({model_name} - Best {n_features_to_select} Features) - {target} - {cv_name}",
                        metrics=metrics
                    )
                    fig1.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_actual_vs_pred.png"), dpi=300)
                    plt.close(fig1)
                    
                    # Plot feature importance
                    fig2 = plot_feature_importance(
                        importance["importance_values"],
                        importance["feature_names"],
                        title=f"Feature Importance ({model_name} - Best {n_features_to_select} Features) - {target} - {cv_name}",
                        importance_type=importance["importance_type"],
                        horizontal=True,
                        error_bars=importance.get("importance_std")
                    )
                    fig2.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_feature_importance.png"), dpi=300)
                    plt.close(fig2)
                    
                    # Plot Y-randomization test
                    fig3 = plot_y_randomization_test(
                        y_rand_results,
                        title=f"Y-Randomization Test ({model_name} - Best {n_features_to_select} Features) - {target} - {cv_name}"
                    )
                    fig3.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_y_randomization.png"), dpi=300)
                    plt.close(fig3)
            
            # Step 4: Perform bootstrapping analysis on ALL combinations
            logger.info(f"Step 4: Performing bootstrapping analysis on all {len(all_combination_results)} combinations")
            
            bootstrap_results = analyze_feature_bootstrapping(
                all_combination_results, 
                selected_feature_names,
                min_q2_threshold=args.min_q2_threshold,
                significance_level=args.significance
            )
            
            # Store bootstrapping results
            all_bootstrap_results[f"{target}_{cv_name}"] = bootstrap_results
            
            # Create visualizations
            viz_output_path = os.path.join(cv_results_dir, "feature_bootstrapping_analysis.pdf")
            create_feature_bootstrapping_visualizations(
                bootstrap_results,
                viz_output_path,
                title=f"Feature Bootstrapping Analysis - {target} - {cv_name}"
            )
            
            # Save bootstrapping results to CSV
            if not bootstrap_results['feature_stats'].empty:
                bootstrap_results['feature_stats'].to_csv(
                    os.path.join(cv_results_dir, "feature_stats.csv"), 
                    index=False
                )
            
            if not bootstrap_results['regression_results'].empty:
                bootstrap_results['regression_results'].to_csv(
                    os.path.join(cv_results_dir, "regression_results.csv"), 
                    index=False
                )
            
            # Save all combination results
            combo_results_df = pd.DataFrame([
                {
                    'model': r['model'],
                    'features': ', '.join(r['feature_names']),
                    'q2': r['metrics']['q2'],
                    'rmse': r['metrics']['rmse'],
                    'mae': r['metrics']['mae']
                }
                for r in all_combination_results
            ])
            combo_results_df.to_csv(os.path.join(cv_results_dir, "all_combination_results.csv"), index=False)
            
            # Step 5: Compare models with their best feature combinations for this CV method
            logger.info(f"Step 5: Comparing models with their best feature combinations for target {target} using {cv_name}")
            
            # Create comparison DataFrame
            comparison_data = []
            for model_name, results in best_combination_results.items():
                metrics = results["metrics"]
                comparison_data.append({
                    "Model": model_name,
                    "Features": ", ".join(results["feature_names"]),
                    "Q²": metrics.get("q2", np.nan),
                    "RMSE": metrics.get("rmse", np.nan),
                    "MAE": metrics.get("mae", np.nan),
                    "Y-Rand p-value": results["y_rand_results"]["p_values"]["q2"],
                    "Configuration": f"{model_name}_Best{n_features_to_select}Features",
                    "Target": target,
                    "CV_Method": cv_name,
                    "Feature_Selection": "Exhaustive"
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df.to_csv(os.path.join(cv_results_dir, "best_feature_combo_comparison.csv"), index=False)
            logger.info(f"Model comparison for {target} using {cv_name}:\n" + str(comparison_df))
        
        logger.info(f"QSAR modeling workflow with feature bootstrapping analysis completed for target {target}")
    
    # Step 6: Compare bootstrapping results across targets
    logger.info("Step 6: Comparing bootstrapping results across targets")
    
    # Create directory for comparative results
    comparative_dir = os.path.join(RESULTS_DIR, "comparative_analysis")
    os.makedirs(comparative_dir, exist_ok=True)
    
    # Combine feature statistics from all targets
    all_feature_stats = []
    for key, results in all_bootstrap_results.items():
        if not results['feature_stats'].empty:
            target, cv_method = key.split('_', 1)
            
            # Add target and CV method to feature stats
            stats_df = results['feature_stats'].copy()
            stats_df['target'] = target
            stats_df['cv_method'] = cv_method
            
            all_feature_stats.append(stats_df)
    
    if all_feature_stats:
        # Combine all feature statistics
        combined_stats = pd.concat(all_feature_stats, ignore_index=True)
        
        # Save combined statistics
        combined_stats.to_csv(os.path.join(comparative_dir, "all_targets_feature_stats.csv"), index=False)
        
        # Create comparative visualizations
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate average Q² difference across targets for each feature
        avg_stats = combined_stats.groupby('feature')['q2_diff'].mean().sort_values(ascending=False)
        
        # Count number of targets where feature was significant
        sig_counts = combined_stats[combined_stats['significant_mw']].groupby('feature').size()
        total_targets = len(pd.unique(combined_stats['target']))
        
        # Add significance count to feature name
        feature_labels = [f"{feature} ({sig_counts.get(feature, 0)}/{total_targets})" 
                         for feature in avg_stats.index]
        
        # Create bar plot
        bars = ax.bar(feature_labels, avg_stats.values, color='skyblue', alpha=0.7)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.01 if height >= 0 else height - 0.03,
                f"{avg_stats.values[i]:.3f}",
                ha='center',
                va='bottom' if height >= 0 else 'top',
                fontsize=9
            )
        
        ax.set_title("Average Feature Impact on Q² Across All Targets", fontweight='bold')
        ax.set_xlabel("Feature (# targets significant / total)", fontweight='bold')
        ax.set_ylabel("Average Q² Difference", fontweight='bold')
        
        # Add zero line
        ax.axhline(0, color='black', linestyle='-', alpha=0.3)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(comparative_dir, "avg_feature_impact_all_targets.png"), dpi=300)
        plt.close(fig)
        
        # Create heatmap of feature impact across targets
        pivot_df = combined_stats.pivot_table(
            index='feature',
            columns='target',
            values='q2_diff',
            aggfunc='mean'
        )
        
        # Sort features by average impact
        pivot_df['avg'] = pivot_df.mean(axis=1)
        pivot_df = pivot_df.sort_values('avg', ascending=False)
        pivot_df = pivot_df.drop(columns=['avg'])
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create heatmap
        sns.heatmap(
            pivot_df,
            cmap='RdBu_r',
            center=0,
            annot=True,
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )
        
        ax.set_title("Feature Impact (Q² Difference) Across Targets", fontweight='bold')
        ax.set_ylabel("Feature", fontweight='bold')
        ax.set_xlabel("Target", fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(comparative_dir, "feature_impact_heatmap.png"), dpi=300)
        plt.close(fig)
    
    logger.info("Feature bootstrapping analysis workflow completed")

if __name__ == "__main__":
    try:
        run_workflow()
    except Exception as e:
        logger.exception(f"Error in workflow: {str(e)}")