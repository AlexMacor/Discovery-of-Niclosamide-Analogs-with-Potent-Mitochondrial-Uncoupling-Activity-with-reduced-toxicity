#!/usr/bin/env python3
"""
Basic workflow example for UncouplerQSAR package with parallel execution.

This script demonstrates a complete workflow for QSAR modeling
of uncoupler compounds using the UncouplerQSAR package with parallel processing.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import seaborn as sns
import multiprocessing
from multiprocessing import Pool, cpu_count
from functools import partial
import matplotlib
import argparse
matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing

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

def process_target(args):
    """Process a single target column with all configurations."""
    target, X_aligned, merged_df, feature_names, sample_names, cv_methods, feature_selection_methods, results_dir = args
    
    # Create copies of data to avoid multiprocessing issues
    X_aligned = X_aligned.copy()
    merged_df = merged_df.copy()
    feature_names = feature_names.copy()
    sample_names = sample_names.copy()
    
    logger.info(f"Processing target: {target}")
    
    # Create target-specific results directory
    target_results_dir = os.path.join(results_dir, target)
    os.makedirs(target_results_dir, exist_ok=True)
    
    y_aligned = merged_df[target].values
    
    logger.info(f"Data loaded: {X_aligned.shape[0]} samples, {X_aligned.shape[1]} features")
    logger.info(f"Target: {target}")
    
    # Step 2: Analyze data and features
    logger.info("Step 2: Analyzing data and features")
    
    # Handle feature correlation analysis with error catching
    try:
        # Replace inf and nan values before correlation analysis
        X_aligned_clean = np.nan_to_num(X_aligned, nan=0.0, posinf=1e6, neginf=-1e6)
        corr_matrix, corr_fig = analyze_feature_correlations(X_aligned_clean, feature_names)
        corr_fig.savefig(os.path.join(target_results_dir, "feature_correlations.png"), dpi=300)
        plt.close(corr_fig)
    except Exception as e:
        logger.warning(f"Error in feature correlation analysis for target {target}: {str(e)}")
        # Continue without correlation analysis if it fails
        logger.info("Continuing without feature correlation analysis")
    
    # Visualize chemical space with error handling
    try:
        cs_fig, pca = plot_chemical_space(
            X_aligned_clean if 'X_aligned_clean' in locals() else X_aligned, 
            y_aligned, 
            feature_names=feature_names, 
            title=f"Chemical Space of Uncoupler Compounds - {target}"
        )
        cs_fig.savefig(os.path.join(target_results_dir, "chemical_space.png"), dpi=300)
        plt.close(cs_fig)
    except Exception as e:
        logger.warning(f"Error in chemical space visualization for target {target}: {str(e)}")
        logger.info("Continuing without chemical space visualization")
    
    # Step 3: Create and evaluate models with all configurations
    logger.info("Step 3: Creating and evaluating models with all configurations")
    
    # Initialize dictionary to store all results
    all_model_results = {}
    
    # Generate all combinations of CV methods and feature selection methods
    for cv_method, fs_method in itertools.product(cv_methods, feature_selection_methods):
        config_name = f"SVR_{cv_method}_{fs_method}"
        config_dir = os.path.join(target_results_dir, config_name)
        os.makedirs(config_dir, exist_ok=True)
        
        logger.info(f"Training and evaluating model with configuration: {config_name}")
        
        # Define model parameters for this configuration
        model_params = {
            "algorithm": "svm",
            "algorithm_params": {
                "kernel": "rbf", 
                "C": 10.0,
                "epsilon": 0.01
            },
            "cv_method": cv_method,
            "nested_cv": True,
            "n_cv_folds": 5,
            "n_repeats": 10,
            "feature_selection": True,
            "feature_selector_params": {
                "method": fs_method,
                "threshold": 0.8,
                "max_features": None
            },
            "optimize_hyperparams": True,
            "optimizer_params": {
                "n_trials": 50,
                "cv": 5,
                "scoring": "neg_mean_squared_error"
            },
            "applicability_domain_method": "leverage",
            "random_state": 42
        }
        
        # Create model
        model = UncouplerQSARModel(**model_params)
        
        # Train model
        model.fit(X_aligned, y_aligned, feature_names, sample_names)
        
        # Evaluate with cross-validation
        cv_results = model.evaluate(X_aligned, y_aligned)
        
        # Get feature importance
        importance = model.feature_importance(X_aligned, y_aligned)
        
        # Perform Y-randomization test
        y_rand_results = model.perform_y_randomization(X_aligned, y_aligned, n_permutations=50)
        
        # Store results
        all_model_results[config_name] = {
            "model": model,
            "cv_results": cv_results,
            "importance": importance,
            "y_rand_results": y_rand_results
        }
        
        # Create visualizations
        fig1 = plot_actual_vs_predicted(
            cv_results["y_true"], cv_results["y_pred"],
            sample_names=sample_names,
            title=f"Actual vs. Predicted ({config_name}) - {target}",
            metrics=cv_results["metrics"]
        )
        fig1.savefig(os.path.join(config_dir, "actual_vs_pred.png"), dpi=300)
        plt.close(fig1)
        
        fig2 = plot_feature_importance(
            importance["importance_values"],
            importance["feature_names"],
            title=f"Feature Importance ({config_name}) - {target}",
            importance_type=importance["importance_type"],
            top_n=10,  # Show only top 10 features
            horizontal=True,  # Use horizontal bars
            error_bars=importance.get("importance_std")  # Add error bars if available
        )
        fig2.savefig(os.path.join(config_dir, "feature_importance.png"), dpi=300)
        plt.close(fig2)
        
        fig3 = plot_y_randomization_test(
            y_rand_results,
            title=f"Y-Randomization Test ({config_name}) - {target}"
        )
        fig3.savefig(os.path.join(config_dir, "y_randomization.png"), dpi=300)
        plt.close(fig3)
        
        # Create model dashboard
        create_model_dashboard(
            {
                "model_name": config_name,
                "algorithm": model_params["algorithm"],
                "y_true": cv_results["y_true"],
                "y_pred": cv_results["y_pred"],
                "metrics": cv_results["metrics"],
                "feature_importance": importance,
                "y_randomization": y_rand_results,
                "X": X_aligned,
                "domain": model.domain,
                "inside_domain": np.ones(X_aligned.shape[0], dtype=bool),  # All training compounds
                "domain_values": np.zeros(X_aligned.shape[0])  # Placeholder
            },
            os.path.join(config_dir, "dashboard.pdf"),
            feature_names=feature_names,
            sample_names=sample_names,
            title=f"{config_name} QSAR Model Dashboard - {target}"
        )
        
        # Save model
        model.save(os.path.join(config_dir, "model.joblib"))
    
    # Step 4: Compare all configurations and select best
    logger.info(f"Step 4: Comparing all configurations and selecting best for target {target}")
    
    # Create comparison DataFrame
    comparison_data = []
    for config_name, results in all_model_results.items():
        metrics = results["cv_results"]["metrics"]
        comparison_data.append({
            "Configuration": config_name,
            "R²": metrics.get("r2", np.nan),
            "Q²": metrics.get("q2", np.nan),
            "RMSE": metrics.get("rmse", np.nan),
            "MAE": metrics.get("mae", np.nan),
            "Y-Rand p-value": results["y_rand_results"]["p_values"]["q2"]
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(os.path.join(target_results_dir, "configuration_comparison.csv"), index=False)
    logger.info(f"Configuration comparison for {target}:\n" + str(comparison_df))
    
    # Select best configuration based on Q²
    best_config_name = comparison_df.loc[comparison_df["Q²"].idxmax()]["Configuration"]
    best_model = all_model_results[best_config_name]["model"]
    logger.info(f"Best configuration for {target}: {best_config_name} (Q² = {comparison_df.loc[comparison_df['Configuration'] == best_config_name, 'Q²'].values[0]:.3f})")
    
    # Step 5: Create ensemble model from top configurations
    logger.info(f"Step 5: Creating ensemble model for target {target}")
    
    # Create ensemble from top 3 configurations
    top_configs = comparison_df.nlargest(3, "Q²")["Configuration"].values
    logger.info(f"Creating ensemble from: {', '.join(top_configs)}")
    
    ensemble = ConsensusQSARModel()
    for config_name in top_configs:
        ensemble.add_model(all_model_results[config_name]["model"])
    
    # Evaluate ensemble model
    ensemble_results = ensemble.evaluate(X_aligned, y_aligned)
    
    # Create visualizations for ensemble
    fig4 = plot_actual_vs_predicted(
        ensemble_results["y_true"],
        ensemble_results["y_pred_ensemble"],
        sample_names=sample_names,
        title=f"Actual vs. Predicted (Ensemble Model) - {target}",
        metrics=ensemble_results["ensemble_metrics"]
    )
    fig4.savefig(os.path.join(target_results_dir, "ensemble_actual_vs_pred.png"), dpi=300)
    plt.close(fig4)
    
    # Step 6: Advanced interpretation of best model
    logger.info(f"Step 6: Advanced interpretation of best model for target {target}")
    
    # Calculate SHAP values
    try:
        shap_result = calculate_shap_values(
            best_model.model, X_aligned, feature_names
        )
        
        # Create SHAP summary plot
        fig5 = plot_shap_summary(
            shap_result, X_aligned,
            title=f"SHAP Feature Importance ({best_config_name}) - {target}"
        )
        fig5.savefig(os.path.join(target_results_dir, "shap_summary.png"), dpi=300)
        plt.close(fig5)
        
        logger.info(f"SHAP analysis completed for target {target}")
    except Exception as e:
        logger.warning(f"Error in SHAP analysis for target {target}: {str(e)}")
    
    # Analyze model errors
    error_analysis = analyze_model_errors(
        ensemble_results["y_true"],
        ensemble_results["y_pred_ensemble"],
        X_aligned,
        feature_names=feature_names,
        sample_names=sample_names
    )
    
    # Find extreme outliers
    if len(error_analysis["outlier_info"]) > 0:
        logger.info(f"Top outliers for target {target}:")
        for outlier in error_analysis["outlier_info"][:3]:  # Top 3 outliers
            if "sample" in outlier:
                logger.info(f"  {outlier['sample']}: True = {outlier['true_value']:.3f}, Pred = {outlier['predicted_value']:.3f}, Error = {outlier['error']:.3f}")
    
    # Step 7: Save final models
    logger.info(f"Step 7: Saving final models for target {target}")
    
    # Save best individual model
    best_model.save(os.path.join(target_results_dir, f"best_model_{best_config_name.lower().replace(' ', '_')}.joblib"))
    
    # Save ensemble model
    ensemble.save(os.path.join(target_results_dir, "ensemble_model.joblib"))
    
    logger.info(f"QSAR modeling workflow completed successfully for target {target}")
    
    return target, comparison_df


def run_workflow(features_file, targets_file, results_dir, n_jobs=None):
    """Run the complete QSAR modeling workflow with parallel execution."""
    # Create output directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)
    
    logger.info("Starting QSAR modeling workflow")
    logger.info(f"Features file: {features_file}")
    logger.info(f"Targets file: {targets_file}")
    logger.info(f"Results directory: {results_dir}")

    # Step 1: Load and preprocess data
    logger.info("Step 1: Loading and preprocessing data")
    X, data_X, feature_names, scaler, original_df = load_features(features_file)
    feature_name_col = original_df.iloc[:, 0]
    y_df, target_columns, target_name_col = load_targets(targets_file)
    
    # Create DataFrames for merging
    feature_df = pd.DataFrame(data_X, columns=feature_names)
    feature_df.insert(0, "Name", feature_name_col.values)
    
    target_df = pd.DataFrame(y_df)
    target_df.insert(0, "Name", target_name_col)
    
    # Merge datasets
    merged_df, sample_names, _ = merge_features_targets(
        feature_df, target_df, "Name", "Name"
    )

    # Extract aligned data
    X_aligned = merged_df[feature_names].values
    sample_names = merged_df["Name"].values
    
    # Define all possible configurations to test
    cv_methods = ["loocv", "kfold"]
    feature_selection_methods = ["vif", "correlation", "mutual_info", "lasso", "mrmr", "sis", "ensemble"]
    
    # Prepare arguments for parallel processing
    target_args = [(target, X_aligned, merged_df, feature_names, sample_names, cv_methods, feature_selection_methods, results_dir) 
                   for target in target_columns]
    
    # Use parallel processing with proper initialization
    if n_jobs is None:
        num_processes = min(cpu_count(), len(target_columns))
    else:
        num_processes = min(n_jobs, cpu_count(), len(target_columns))
    
    logger.info(f"Using {num_processes} processes for parallel execution")
    
    # Set start method to 'fork' to avoid serialization issues
    try:
        import multiprocessing
        multiprocessing.set_start_method('fork', force=True)
    except RuntimeError:
        pass  # Ignore if already set
    
    # Use Pool with maxtasksperchild to avoid memory issues
    with Pool(processes=num_processes, maxtasksperchild=1) as pool:
        try:
            results = pool.map(process_target, target_args)
        except Exception as e:
            logger.error(f"Error in parallel processing: {str(e)}")
            # Fallback to sequential processing if parallel fails
            logger.info("Falling back to sequential processing")
            results = []
            for target_arg in target_args:
                try:
                    result = process_target(target_arg)
                    results.append(result)
                except Exception as target_error:
                    logger.error(f"Error processing target {target_arg[0]}: {str(target_error)}")
                    continue
    
    # Convert results to dictionary
    all_target_comparisons = dict(results)
    
    # Step 8: Create comprehensive performance comparison visualization
    logger.info("Step 8: Creating comprehensive performance comparison visualization")
    
    # Create a combined dataframe for all targets
    all_configs_df = pd.DataFrame()
    for target, comparison_df in all_target_comparisons.items():
        # Add target column to the comparison dataframe
        comparison_df = comparison_df.copy()
        comparison_df["Target"] = target
        all_configs_df = pd.concat([all_configs_df, comparison_df], ignore_index=True)
    
    # Extract CV method and feature selection method from configuration name
    config_parts = []
    for config in all_configs_df["Configuration"]:
        parts = config.split("_")
        if len(parts) >= 3:
            config_parts.append({"Model": parts[0], "CV_Method": parts[1], "Feature_Selection": parts[2]})
        else:
            config_parts.append({"Model": parts[0], "CV_Method": parts[1] if len(parts) > 1 else "unknown", 
                                "Feature_Selection": parts[2] if len(parts) > 2 else "unknown"})
    
    # Add the extracted parts as new columns
    config_parts_df = pd.DataFrame(config_parts)
    all_configs_df = pd.concat([all_configs_df, config_parts_df], axis=1)
    
    # Save the combined dataframe
    all_configs_df.to_csv(os.path.join(results_dir, "all_configurations_comparison.csv"), index=False)
    
    # Create a multi-panel figure for comprehensive visualization
    metrics = ["Q²", "RMSE", "MAE"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 5 * len(metrics)), constrained_layout=True)
    
    # Define consistent color scales for each metric
    color_scales = {
        "Q²": {"vmin": -0.2, "vmax": 1, "cmap": "viridis"},
        "RMSE": {"vmin": 0, "vmax": 0.5, "cmap": "coolwarm_r"},
        "MAE": {"vmin": 0, "vmax": 0.5, "cmap": "coolwarm_r"}
    }
    
    # Plot each metric
    for i, metric in enumerate(metrics):
        # Create a pivot table for the heatmap
        pivot_df = all_configs_df.pivot_table(
            index=["Target", "CV_Method"], 
            columns="Feature_Selection", 
            values=metric,
            aggfunc="mean"
        )
        
        # Plot heatmap with consistent color scale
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
        axes[i].set_xlabel("Feature Selection Method")
    
    plt.savefig(os.path.join(results_dir, "configuration_performance_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    # Create a facet grid for more detailed visualization
    g = sns.FacetGrid(
        all_configs_df, 
        col="Target", 
        row="CV_Method",
        height=4, 
        aspect=1.2,
        sharex=False,
        sharey=True  # Share y-axis for consistent comparison
    )
    
    # Plot Q² values as bar plots with consistent y-axis limits
    g.map_dataframe(
        sns.barplot, 
        x="Feature_Selection", 
        y="Q²", 
        hue="Feature_Selection",
        legend=False,
        errorbar=None
    )
    
    # Set consistent y-axis limits for all subplots
    for ax in g.axes.flat:
        ax.set_ylim(-0.2, 1.0)  # Consistent with the heatmap Q² range
    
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
    
    g.fig.suptitle("Q² Performance by Target, CV Method, and Feature Selection Method", fontsize=16, y=1.02)
    g.fig.tight_layout()
    g.savefig(os.path.join(results_dir, "q2_performance_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(g.fig)
    
    # Create a radar chart for the best configurations of each target
    best_configs = pd.DataFrame()
    for target, comparison_df in all_target_comparisons.items():
        best_idx = comparison_df["Q²"].idxmax()
        best_row = comparison_df.loc[best_idx].copy()
        best_row["Target"] = target
        best_configs = pd.concat([best_configs, pd.DataFrame([best_row])], ignore_index=True)
    
    # Radar chart for best configurations - focusing only on Q² and cross-validation metrics
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)
    
    # Number of metrics to plot - only Q² and cross-validation related metrics
    metrics_to_plot = ["Q²", "1-RMSE", "1-MAE"]
    num_metrics = len(metrics_to_plot)
    
    # Compute angles for each metric
    angles = np.linspace(0, 2*np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the loop
    
    # Set consistent limits for radar chart
    ax.set_ylim(0, 1)
    
    # Prepare data for radar chart
    for _, row in best_configs.iterrows():
        # Normalize RMSE and MAE to 0-1 scale for radar chart
        max_rmse = all_configs_df["RMSE"].max()
        max_mae = all_configs_df["MAE"].max()
        
        normalized_rmse = 1 - min(row["RMSE"] / max_rmse, 1)
        normalized_mae = 1 - min(row["MAE"] / max_mae, 1)
        
        values = [row["Q²"], normalized_rmse, normalized_mae]
        values += values[:1]  # Close the loop
        
        # Plot values
        ax.plot(angles, values, linewidth=2, label=f"{row['Target']} ({row['Configuration']})")
        ax.fill(angles, values, alpha=0.1)
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_to_plot)
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    
    plt.title("Best Configuration Cross-Validation Performance Across Targets", size=15)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "best_configurations_radar.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    logger.info("Comprehensive performance comparison visualization completed")


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run QSAR modeling workflow with parallel execution.')
    parser.add_argument('--features', type=str, required=True, help='Path to features file')
    parser.add_argument('--targets', type=str, required=True, help='Path to targets file')
    parser.add_argument('--results', type=str, default='test_results', help='Directory to save results')
    parser.add_argument('--n_jobs', type=int, help='Number of parallel jobs to run')
    args = parser.parse_args()
    
    try:
        run_workflow(
            features_file=args.features,
            targets_file=args.targets,
            results_dir=args.results,
            n_jobs=args.n_jobs
        )
    except Exception as e:
        logger.exception(f"Error in workflow: {str(e)}")