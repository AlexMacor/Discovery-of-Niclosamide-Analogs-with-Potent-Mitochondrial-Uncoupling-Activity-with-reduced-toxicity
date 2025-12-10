#!/usr/bin/env python3
"""
Basic workflow example for UncouplerQSAR package.

This script demonstrates a complete workflow for QSAR modeling
of uncoupler compounds using the UncouplerQSAR package.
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

from uncoupler_qsar.data import (
    load_features, 
    load_targets, 
    merge_features_targets,
    analyze_feature_correlations,
    define_applicability_domain
)
from uncoupler_qsar.modeling import UncouplerQSARModel, ConsensusQSARModel
from uncoupler_qsar.validation import (
    perform_nested_cv, 
    perform_y_randomization_test,
    perform_bootstrap_validation,
    evaluate_applicability_domain
)
from uncoupler_qsar.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_chemical_space,
    plot_applicability_domain,
    plot_y_randomization_test,
    create_model_dashboard
)
from uncoupler_qsar.interpretation import (
    calculate_permutation_importance,
    calculate_shap_values,
    plot_shap_summary,
    analyze_model_errors
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run exhaustive combination QSAR workflow')
parser.add_argument('--features', type=str, default="data/updated_feature/nic_alessio_features-updated.csv",
                    help='Path to features file')
parser.add_argument('--targets', type=str, default="data/updated_feature/nic_all_activity_updated.csv",
                    help='Path to targets file')
parser.add_argument('--results', type=str, default="results/exhausive_comb_alessio_loo",
                    help='Path to results directory')
parser.add_argument('--n_jobs', type=int, default=multiprocessing.cpu_count(),
                    help='Number of CPU cores to use')
args = parser.parse_args()

# Set paths
DATA_DIR = "data"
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

def run_workflow():
    """Run the complete QSAR modeling workflow with exhaustive feature combination."""
    logger.info("Starting QSAR modeling workflow with exhaustive feature combination")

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
        # ("Random Forest", {"algorithm": "rf", "algorithm_params": {"n_estimators": 100}, "feature_selection": False, "optimize_hyperparams": False})
        
        ]
    
    # Config for feature combinations
    n_features_total = min(1000000, len(feature_names))  # Total features to consider (limit to 12)
    n_features_to_select = 6  # Number of features to select in each combination
    
    # Define cross-validation methods to use
    cv_methods = {
        "LOOCV": LeaveOneOut(),  # LOOCV - more rigorous but slower
        "KFold": KFold(n_splits=5, shuffle=True, random_state=42)  # 5-fold CV - faster
    }
    
    # Store all target comparisons for final visualization
    all_target_comparisons = {}
    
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
            
            # Initialize results tracking for this CV method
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
                        title=f"Actual vs. Predicted ({model_name} - Best 5 Features) - {target} - {cv_name}",
                        metrics=metrics
                    )
                    fig1.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_actual_vs_pred.png"), dpi=300)
                    plt.close(fig1)
                    
                    # Plot feature importance
                    fig2 = plot_feature_importance(
                        importance["importance_values"],
                        importance["feature_names"],
                        title=f"Feature Importance ({model_name} - Best 5 Features) - {target} - {cv_name}",
                        importance_type=importance["importance_type"],
                        horizontal=True,
                        error_bars=importance.get("importance_std")
                    )
                    fig2.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_feature_importance.png"), dpi=300)
                    plt.close(fig2)
                    
                    # Plot Y-randomization test
                    fig3 = plot_y_randomization_test(
                        y_rand_results,
                        title=f"Y-Randomization Test ({model_name} - Best 5 Features) - {target} - {cv_name}"
                    )
                    fig3.savefig(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_y_randomization.png"), dpi=300)
                    plt.close(fig3)
                    
                    # Create model dashboard
                    create_model_dashboard(
                        {
                            "model_name": f"{model_name} (Best 5 Features) - {cv_name}",
                            "algorithm": model_params["algorithm"],
                            "y_true": y_true_series.values,
                            "y_pred": y_pred_series.values,
                            "metrics": metrics,
                            "feature_importance": importance,
                            "y_randomization": y_rand_results,
                            "X": X_best_df.values,
                            "domain": final_model.domain,
                            "inside_domain": np.ones(X_best_df.shape[0], dtype=bool),
                            "domain_values": np.zeros(X_best_df.shape[0])
                        },
                        os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_dashboard.pdf"),
                        feature_names=best_feature_names,
                        sample_names=y_true_series.index.tolist(),
                        title=f"{model_name} QSAR Model (Best 5 Features) - {target} - {cv_name}"
                    )
                    
                    # Save best model
                    final_model.save(os.path.join(
                        cv_results_dir, 
                        f"{model_name.lower().replace(' ', '_')}_best_combo_model.joblib"
                    ))
                    
                    # Save feature set
                    with open(os.path.join(cv_results_dir, f"{model_name.lower().replace(' ', '_')}_best_combo_features.txt"), "w") as f:
                        f.write("Feature indices: " + str(list(best_combination)) + "\n")
                        f.write("Feature names: " + str(best_feature_names) + "\n")
                        f.write(f"Q²: {metrics['q2']:.4f}\n")
                        f.write(f"RMSE: {metrics['rmse']:.4f}\n")
                        f.write(f"MAE: {metrics['mae']:.4f}\n")
            
            # Step 4: Compare models with their best feature combinations for this CV method
            logger.info(f"Step 4: Comparing models with their best feature combinations for target {target} using {cv_name}")
            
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
                    "Configuration": f"{model_name}_Best5Features",
                    "Target": target,
                    "CV_Method": cv_name,
                    "Feature_Selection": "Exhaustive"
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df.to_csv(os.path.join(cv_results_dir, "best_feature_combo_comparison.csv"), index=False)
            logger.info(f"Model comparison for {target} using {cv_name}:\n" + str(comparison_df))
            
            # Store results for this CV method
            all_cv_results[cv_name] = {
                "best_combination_results": best_combination_results,
                "comparison_df": comparison_df
            }
            
            # Store comparison for final visualization
            all_target_comparisons[f"{target}_{cv_name}"] = comparison_df
            
            # Select best model based on Q²
            best_model_name = comparison_df.loc[comparison_df["Q²"].idxmax()]["Model"]
            best_features = comparison_df.loc[comparison_df["Q²"].idxmax()]["Features"]
            best_q2 = comparison_df.loc[comparison_df["Q²"].idxmax()]["Q²"]
            
            logger.info(f"Best model for {target} using {cv_name}: {best_model_name} with features: {best_features}")
            logger.info(f"Best Q² = {best_q2:.4f}")
            
            # Save overall best model and feature summary for this CV method
            with open(os.path.join(cv_results_dir, "best_model_summary.txt"), "w") as f:
                f.write(f"Target: {target}\n")
                f.write(f"CV Method: {cv_name}\n")
                f.write(f"Best Model: {best_model_name}\n")
                f.write(f"Best Features: {best_features}\n")
                f.write(f"Q²: {best_q2:.4f}\n")
        
        # Compare results across CV methods for this target
        logger.info(f"Comparing CV methods for target {target}")
        
        # Create a comparison DataFrame for CV methods
        cv_comparison_data = []
        for cv_name, cv_results in all_cv_results.items():
            best_idx = cv_results["comparison_df"]["Q²"].idxmax()
            best_row = cv_results["comparison_df"].loc[best_idx]
            cv_comparison_data.append({
                "CV_Method": cv_name,
                "Best_Model": best_row["Model"],
                "Best_Features": best_row["Features"],
                "Q²": best_row["Q²"],
                "RMSE": best_row["RMSE"],
                "MAE": best_row["MAE"],
                "Y-Rand p-value": best_row["Y-Rand p-value"]
            })
        
        cv_comparison_df = pd.DataFrame(cv_comparison_data)
        cv_comparison_df.to_csv(os.path.join(target_results_dir, "cv_methods_comparison.csv"), index=False)
        logger.info(f"CV methods comparison for {target}:\n" + str(cv_comparison_df))
        
        # Create a bar plot comparing CV methods
        plt.figure(figsize=(10, 6))
        sns.barplot(x="CV_Method", y="Q²", data=cv_comparison_df)
        plt.title(f"Q² Performance by CV Method for {target}")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(os.path.join(target_results_dir, "cv_methods_q2_comparison.png"), dpi=300)
        plt.close()
        
        logger.info(f"QSAR modeling workflow with exhaustive feature combination completed for target {target}")
    
    # Step 6: Create comparison visualizations across all targets and CV methods
    logger.info("Step 6: Creating comparison visualizations across all targets and CV methods")
    
    # Combine all comparison DataFrames
    all_configs_df = pd.concat(all_target_comparisons.values(), ignore_index=True)
    all_configs_df.to_csv(os.path.join(RESULTS_DIR, "all_configurations_comparison.csv"), index=False)
    
    # Define consistent color scales for each metric
    color_scales = {
        "Q²": {"vmin": -0.2, "vmax": 1, "cmap": "viridis"},
        "RMSE": {"vmin": 0, "vmax": 0.5, "cmap": "coolwarm_r"},
        "MAE": {"vmin": 0, "vmax": 0.5, "cmap": "coolwarm_r"}
    }
    
    # Create heatmap of performance metrics across targets, CV methods, and models
    metrics_to_plot = ["Q²", "RMSE", "MAE"]
    fig, axes = plt.subplots(len(metrics_to_plot), 1, figsize=(14, 5 * len(metrics_to_plot)))
    
    for i, metric in enumerate(metrics_to_plot):
        # Create pivot table for heatmap
        pivot_df = all_configs_df.pivot_table(
            index=["Target", "CV_Method"],
            columns=["Feature_Selection", "Model"],
            values=metric
        )
        
        # Plot heatmap using predefined color scales
        sns.heatmap(
            pivot_df,
            annot=True,
            fmt=".3f",
            cmap=color_scales[metric]["cmap"],
            vmin=color_scales[metric]["vmin"],
            vmax=color_scales[metric]["vmax"],
            ax=axes[i],
            cbar_kws={"label": metric}
        )
        axes[i].set_title(f"{metric} by Target, CV Method, and Feature Selection Method")
        axes[i].set_ylabel("Target / CV Method")
        axes[i].set_xlabel("Feature Selection Method / Model")
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "configuration_performance_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    # Create a facet grid for more detailed visualization
    g = sns.FacetGrid(
        all_configs_df, 
        col="Target", 
        row="CV_Method",
        height=4, 
        aspect=1.2,
        sharex=False,
        sharey=False
    )
    
    # Plot Q² values as bar plots
    g.map_dataframe(
        sns.barplot, 
        x="Model", 
        y="Q²", 
        hue="Feature_Selection",
        errorbar=None
    )
    
    # Add value labels on top of bars
    def show_values(ax, orient="v"):
        for p in ax.patches:
            if orient == "v":
                ax.text(p.get_x() + p.get_width()/2., p.get_height() + 0.02, f'{p.get_height():.3f}', 
                        ha='center', fontsize=8)
            else:
                ax.text(p.get_width() + 0.02, p.get_y() + p.get_height()/2., f'{p.get_width():.3f}', 
                        va='center', fontsize=8)
    
    for ax in g.axes.flat:
        show_values(ax)
        ax.set_title(ax.get_title(), fontsize=10)
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    
    g.fig.suptitle("Q² Performance by Target, CV Method, and Model", fontsize=16, y=1.02)
    g.fig.tight_layout()
    g.savefig(os.path.join(RESULTS_DIR, "q2_performance_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)
    
    # Create a radar chart for the best configurations of each target and CV method
    best_configs = pd.DataFrame()
    for key, comparison_df in all_target_comparisons.items():
        best_idx = comparison_df["Q²"].idxmax()
        best_row = comparison_df.loc[best_idx].copy()
        target, cv_method = key.split('_', 1) if '_' in key else (key, "Unknown")
        best_row["Target"] = target
        best_row["CV_Method"] = cv_method
        best_configs = pd.concat([best_configs, pd.DataFrame([best_row])], ignore_index=True)
    
    # Radar chart for best configurations
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, polar=True)
    
    # Number of metrics to plot
    metrics_to_plot = ["Q²", "1-RMSE", "1-MAE"]
    num_metrics = len(metrics_to_plot)
    
    # Compute angles for each metric
    angles = np.linspace(0, 2*np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the loop
    
    # Prepare data for radar chart
    for _, row in best_configs.iterrows():
        values = [row["Q²"], 1-row["RMSE"], 1-row["MAE"]]
        values += values[:1]  # Close the loop
        
        # Plot values
        ax.plot(angles, values, linewidth=2, label=f"{row['Target']} ({row['Model']}, {row['CV_Method']})")
        ax.fill(angles, values, alpha=0.1)
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_to_plot)
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    
    plt.title("Best Configuration Performance Comparison Across Targets and CV Methods", size=15)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "best_configurations_radar.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    # Create a comparison of CV methods across all targets
    cv_comparison = best_configs.pivot_table(
        index=["Target", "Model"],
        columns=["CV_Method"],
        values=["Q²", "RMSE", "MAE"]
    )
    
    cv_comparison.to_csv(os.path.join(RESULTS_DIR, "cv_methods_comparison_all_targets.csv"))
    
    # Create a heatmap comparing CV methods
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cv_comparison["Q²"],
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=-0.2,
        vmax=1
    )
    plt.title("Q² Comparison Across Targets and CV Methods")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cv_methods_q2_heatmap.png"), dpi=300)
    plt.close()
    
    logger.info("Comprehensive performance comparison visualization completed")

if __name__ == "__main__":
    try:
        run_workflow()
    except Exception as e:
        logger.exception(f"Error in workflow: {str(e)}")