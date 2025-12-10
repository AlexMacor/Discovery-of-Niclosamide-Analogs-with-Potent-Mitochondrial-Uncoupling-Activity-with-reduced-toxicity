#!/usr/bin/env python3
"""
Advanced validation and interpretation example for UncouplerQSAR package.

This script demonstrates rigorous validation techniques and in-depth
model interpretation for QSAR models of uncoupler compounds.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from uncoupler_qsar.data import (
    load_features, 
    load_targets, 
    merge_features_targets,
    analyze_feature_correlations,
    perform_feature_transformation,
    DescriptorSelector
)
from uncoupler_qsar.validation import (
    perform_nested_cv,
    perform_y_randomization_test,
    perform_bootstrap_validation
)
from uncoupler_qsar.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_y_randomization_test,
    create_model_dashboard,
    plot_chemical_space
)
from uncoupler_qsar.interpretation import (
    calculate_permutation_importance,
    calculate_shap_values,
    plot_shap_summary,
    plot_shap_dependence,
    plot_partial_dependence,
    create_mechanism_interpretation
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Set paths
DATA_DIR = "data"
RESULTS_DIR = "results/advanced"
FEATURES_FILE = os.path.join(DATA_DIR, "1um_unc_AllCombine.csv")
TARGETS_FILE = os.path.join(DATA_DIR, "nic_uncoupler-all_activity.csv")

# Create output directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)


def create_model_factory(algorithm, **params):
    """Create a model factory function."""
    def model_factory():
        if algorithm == "svm":
            return SVR(**params)
        elif algorithm == "rf":
            return RandomForestRegressor(**params)
        elif algorithm == "gp":
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            return GaussianProcessRegressor(kernel=kernel, **params)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    return model_factory


def create_feature_selector(method, **params):
    """Create a feature selector function."""
    def feature_selector(X, y):
        selector = DescriptorSelector(method=method, **params)
        selector.fit(X, y, np.array([f"Feature_{i}" for i in range(X.shape[1])]))
        return selector.selected_indices
    return feature_selector


def run_advanced_validation():
    """Run advanced validation workflow."""
    logger.info("Starting advanced validation workflow")

    # Step 1: Load and preprocess data
    logger.info("Step 1: Loading and preprocessing data")
    X, data_X, feature_names, scaler, original_df = load_features(FEATURES_FILE)
    feature_name_col = original_df.iloc[:, 0]
    y_df, target_columns, target_name_col = load_targets(TARGETS_FILE)
    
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
    
    # Process all targets instead of just the first one
    for target_idx, target in enumerate(target_columns):
        logger.info(f"Processing target {target_idx+1}/{len(target_columns)}: {target}")
        
        # Create target-specific results directory
        target_results_dir = os.path.join(RESULTS_DIR, f"target_{target}")
        os.makedirs(target_results_dir, exist_ok=True)
        
        y_aligned = merged_df[target].values
        
        logger.info(f"Data loaded: {X_aligned.shape[0]} samples, {X_aligned.shape[1]} features")
        logger.info(f"Target: {target}")
        
        # Step 2: Perform feature transformation
        logger.info("Step 2: Performing feature transformation")
        
        # Try different transformations
        transformations = {
            "none": X_aligned,
            "pca": None,
            "kpca": None
        }
        
        transformed_features = {}
        
        for method in ["pca", "kpca"]:
            X_transformed, transformer, new_feature_names = perform_feature_transformation(
                X_aligned, method=method, feature_names=feature_names
            )
            
            transformations[method] = X_transformed
            transformed_features[method] = {
                "X": X_transformed,
                "feature_names": new_feature_names,
                "transformer": transformer
            }
            
            # Visualize transformed space
            fig, _ = plot_chemical_space(
                X_transformed, y_aligned,
                labels=sample_names,
                feature_names=new_feature_names,
                title=f"Chemical Space ({method.upper()}) - {target}"
            )
            fig.savefig(os.path.join(target_results_dir, f"chemical_space_{method}.png"), dpi=300)
            plt.close(fig)
        
        # Step 3: Perform nested cross-validation with different models
        logger.info("Step 3: Performing nested cross-validation")
        
        # Define models to evaluate
        models = [
            ("SVR", {"algorithm": "svm", "algorithm_params": {"kernel": "rbf", "C": 10.0}}),
            ("Random Forest", {"algorithm": "rf", "algorithm_params": {"n_estimators": 100}}),
            # ("XGBoost", {"algorithm": "xgb", "algorithm_params": {"n_estimators": 100}}),
            ("Linear", {"algorithm": "linear"}),
            ("Ridge", {"algorithm": "ridge", "algorithm_params": {"alpha": 1.0}}),
            ("Lasso", {"algorithm": "lasso", "algorithm_params": {"alpha": 0.1}}),
            ("Elastic Net", {"algorithm": "elastic_net", "algorithm_params": {"alpha": 0.1, "l1_ratio": 0.5}}),
            ("Gaussian Process", {"algorithm": "gp"}),
            ("Huber", {"algorithm": "huber"}),
            ("Gradient Boosting", {"algorithm": "gbm", "algorithm_params": {"n_estimators": 100}})
        ]
        
        # Define feature selection methods
        feature_selectors = [
            ("NoSelection", None),
            ("VIF", create_feature_selector("vif", max_features=7)),
            ("Correlation", create_feature_selector("correlation", threshold=0.8, max_features=7)),
            ("Lasso", create_feature_selector("lasso", max_features=7))
        ]
        
        # Define data transformations
        data_transforms = [
            ("Original", "none"),
            ("PCA", "pca"),
            ("KernelPCA", "kpca")
        ]
        
        # Results storage
        all_results = {}
        
        # Loop through all combinations
        for model_name, model_params in models:
            algorithm = model_params["algorithm"]
            for fs_name, feature_selector in feature_selectors:
                for trans_name, transform in data_transforms:
                    # Skip some combinations to reduce computation
                    if fs_name != "NoSelection" and trans_name != "Original":
                        continue  # Skip feature selection on transformed data
                    
                    # Create unique ID for this combination
                    config_id = f"{model_name}_{fs_name}_{trans_name}"
                    logger.info(f"Evaluating: {config_id}")
                    
                    # Get data for this transformation
                    if transform == "none":
                        X_data = X_aligned
                        feat_names = feature_names
                    else:
                        X_data = transformed_features[transform]["X"]
                        feat_names = transformed_features[transform]["feature_names"]
                    
                    # Create model factory
                    algorithm_params = model_params.get("algorithm_params", {})
                    model_factory = create_model_factory(algorithm, **algorithm_params)
                    
                    # Perform nested CV
                    try:
                        nested_cv_results = perform_nested_cv(
                            X_data, y_aligned,
                            model_factory=model_factory,
                            feature_selector=feature_selector,
                            n_outer_folds=5,
                            n_inner_folds=5,
                            n_repeats=3,
                            random_state=42,
                            verbose=True
                        )
                        
                        # Store results
                        all_results[config_id] = {
                            "model_name": model_name,
                            "feature_selection": fs_name,
                            "transformation": trans_name,
                            "nested_cv_results": nested_cv_results,
                            "feature_names": feat_names
                        }
                        
                        # Create visualizations
                        fig = plot_actual_vs_predicted(
                            nested_cv_results["y_true"],
                            nested_cv_results["y_pred"],
                            sample_names=sample_names,
                            title=f"Nested CV: {config_id} - {target}",
                            metrics=nested_cv_results["overall_metrics"]
                        )
                        fig.savefig(os.path.join(target_results_dir, f"nested_cv_{config_id}.png"), dpi=300)
                        plt.close(fig)
                        
                    except Exception as e:
                        logger.error(f"Error in nested CV for {config_id}: {str(e)}")
        
        # Step 4: Compare nested CV results
        logger.info("Step 4: Comparing nested CV results")
        
        # Create comparison DataFrame
        comparison_data = []
        for config_id, results in all_results.items():
            metrics = results["nested_cv_results"]["overall_metrics"]
            comparison_data.append({
                "Configuration": config_id,
                "Model": results["model_name"],
                "Feature Selection": results["feature_selection"],
                "Transformation": results["transformation"],
                "Q² (Mean Fold)": metrics["mean_fold_q2"],
                "Q² (Std)": metrics["std_fold_q2"],
                "R² (Mean Fold)": metrics["mean_fold_r2"],
                "R² (Std)": metrics["std_fold_r2"],
                "RMSE (Mean Fold)": metrics["mean_fold_rmse"],
                "RMSE (Std)": metrics["std_fold_rmse"]
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df.to_csv(os.path.join(target_results_dir, "nested_cv_comparison.csv"), index=False)
        logger.info(f"Nested CV comparison for {target}:\n" + str(comparison_df.sort_values("Q² (Mean Fold)", ascending=False).head()))
        
        # Step 5: Y-randomization tests for best configurations
        logger.info("Step 5: Y-randomization tests for best configurations")
        
        # Select top 3 configurations
        top_configs = comparison_df.nlargest(3, "Q² (Mean Fold)")["Configuration"].values
        
        y_rand_results = {}
        
        for config_id in top_configs:
            logger.info(f"Y-randomization test for {config_id}")
            
            # Get configuration details
            config = all_results[config_id]
            model_name = config["model_name"]
            model_params_dict = next((m[1] for m in models if m[0] == model_name), {})
            algorithm = model_params_dict.get("algorithm")
            algorithm_params = model_params_dict.get("algorithm_params", {})
            
            # Create model factory
            model_factory = create_model_factory(algorithm, **algorithm_params)
            
            # Get data
            if config["transformation"] == "Original":
                X_data = X_aligned
            else:
                transform = next((t[1] for t in data_transforms if t[0] == config["transformation"]), "none")
                X_data = transformations[transform]
            
            # Perform Y-randomization test
            try:
                y_rand = perform_y_randomization_test(
                    X_data, y_aligned,
                    model_factory=model_factory,
                    n_permutations=50,
                    cv_method="loocv",
                    random_state=42,
                    verbose=True
                )
                
                # Store results
                y_rand_results[config_id] = y_rand
                
                # Create visualization
                fig = plot_y_randomization_test(
                    y_rand,
                    title=f"Y-Randomization Test: {config_id} - {target}"
                )
                fig.savefig(os.path.join(target_results_dir, f"y_rand_{config_id}.png"), dpi=300)
                plt.close(fig)
                
            except Exception as e:
                logger.error(f"Error in Y-randomization test for {config_id}: {str(e)}")
        
        # Step 6: Bootstrap validation for the best configuration
        logger.info("Step 6: Bootstrap validation for the best configuration")
        
        # Get best configuration
        best_config_id = comparison_df.nlargest(1, "Q² (Mean Fold)")["Configuration"].values[0]
        best_config = all_results[best_config_id]
        
        logger.info(f"Best configuration: {best_config_id}")
        
        # Get model details
        best_model_name = best_config["model_name"]
        best_model_params_dict = next((m[1] for m in models if m[0] == best_model_name), {})
        best_algorithm = best_model_params_dict.get("algorithm")
        best_algorithm_params = best_model_params_dict.get("algorithm_params", {})
        
        # Create model factory
        best_model_factory = create_model_factory(best_algorithm, **best_algorithm_params)
        # Get data
        if best_config["transformation"] == "Original":
            best_X_data = X_aligned
            best_feature_names = feature_names
        else:
            transform = next((t[1] for t in data_transforms if t[0] == best_config["transformation"]), "none")
            best_X_data = transformations[transform]
            best_feature_names = transformed_features[transform]["feature_names"]
        
        # Perform bootstrap validation
        try:
            bootstrap_results = perform_bootstrap_validation(
                best_X_data, y_aligned,
                model_factory=best_model_factory,
                n_bootstraps=500,
                random_state=42,
                verbose=True
            )
            
            # Create visualization of bootstrap results
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Distribution of R² values
            r2_values = [m["r2"] for m in bootstrap_results["bootstrap_metrics"]]
            ax.hist(r2_values, bins=20, alpha=0.7, color='blue', edgecolor='black')
            
            # Add vertical line for mean
            ax.axvline(bootstrap_results["metrics"]["mean_boot_r2"], color='red', linestyle='--', linewidth=2,
                       label=f'Mean R² = {bootstrap_results["metrics"]["mean_boot_r2"]:.3f}')
            
            # Add confidence interval
            ci_low, ci_high = bootstrap_results["metrics"]["ci_boot_r2"]
            ax.axvline(ci_low, color='green', linestyle='--', linewidth=1,
                       label=f'95% CI: [{ci_low:.3f}, {ci_high:.3f}]')
            ax.axvline(ci_high, color='green', linestyle='--', linewidth=1)
            
            # Formatting
            ax.set_xlabel('R² Value', fontweight='bold')
            ax.set_ylabel('Frequency', fontweight='bold')
            ax.set_title(f'Bootstrap Distribution of R² Values for {best_config_id} - {target}', fontweight='bold', pad=20)
            ax.legend()
            ax.grid(alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            plt.savefig(os.path.join(target_results_dir, f"bootstrap_{best_config_id}.png"), dpi=300)
            plt.close(fig)
            
            # If feature importance is available, plot its bootstrap distribution
            if bootstrap_results["feature_importance"] is not None:
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Get feature importance data
                fi_mean = bootstrap_results["feature_importance"]["mean"]
                fi_std = bootstrap_results["feature_importance"]["std"]
                fi_lower = bootstrap_results["feature_importance"]["lower_ci"]
                fi_upper = bootstrap_results["feature_importance"]["upper_ci"]
                fi_indices = bootstrap_results["feature_importance"]["feature_indices"]
                
                # Get feature names
                fi_names = best_feature_names[fi_indices]
                
                # Sort by importance
                sort_idx = np.argsort(-fi_mean)
                fi_mean = fi_mean[sort_idx]
                fi_std = fi_std[sort_idx]
                fi_lower = fi_lower[sort_idx]
                fi_upper = fi_upper[sort_idx]
                fi_names = fi_names[sort_idx]
                
                                # Limit to top 10 features
                if len(fi_names) > 10:
                    fi_mean = fi_mean[:10]
                    fi_std = fi_std[:10]
                    fi_lower = fi_lower[:10]
                    fi_upper = fi_upper[:10]
                    fi_names = fi_names[:10]
                
                # Plot feature importance with error bars
                y_pos = np.arange(len(fi_names))
                ax.barh(y_pos, fi_mean, xerr=fi_std, color='skyblue', 
                        alpha=0.7, capsize=5, edgecolor='black')
                
                # Add confidence intervals
                for i, (low, high) in enumerate(zip(fi_lower, fi_upper)):
                    ax.plot([low, high], [i, i], color='green', linewidth=2)
                    ax.plot([low, low], [i-0.2, i+0.2], color='green', linewidth=2)
                    ax.plot([high, high], [i-0.2, i+0.2], color='green', linewidth=2)
                
                # Formatting
                ax.set_yticks(y_pos)
                ax.set_yticklabels(fi_names)
                ax.set_xlabel('Feature Importance', fontweight='bold')
                ax.set_ylabel('Feature', fontweight='bold')
                ax.set_title(f'Bootstrap Feature Importance with 95% CI for {best_config_id} - {target}', fontweight='bold', pad=20)
                ax.grid(alpha=0.3, linestyle='--')
                
                plt.tight_layout()
                plt.savefig(os.path.join(target_results_dir, f"bootstrap_feature_importance_{best_config_id}.png"), dpi=300)
                plt.close(fig)
                
        except Exception as e:
            logger.error(f"Error in bootstrap validation for {best_config_id}: {str(e)}")
        
        # Step 7: Advanced model interpretation for best model
        logger.info("Step 7: Advanced model interpretation for best model")
        
        # Create and train the best model on all data
        best_model = best_model_factory()
        best_model.fit(best_X_data, y_aligned)
        
        # SHAP interpretation
        try:
            logger.info("Calculating SHAP values")
            shap_result = calculate_shap_values(
                best_model, best_X_data,
                feature_names=best_feature_names
            )
            
            # Create SHAP summary plot
            fig = plot_shap_summary(
                shap_result, best_X_data,
                title=f"SHAP Feature Importance for {best_config_id} - {target}"
            )
            fig.savefig(os.path.join(target_results_dir, f"shap_summary_{best_config_id}.png"), dpi=300)
            plt.close(fig)
            
            # Create SHAP dependence plots for top features
            top_feature_idx = np.argsort(-np.abs(shap_result["shap_values"]).mean(axis=0))[:5]
            
            for i, feat_idx in enumerate(top_feature_idx):
                try:
                    fig = plot_shap_dependence(
                        shap_result, best_X_data,
                        feature_idx=feat_idx,
                        title=f"SHAP Dependence: {best_feature_names[feat_idx]} - {target}"
                    )
                    fig.savefig(os.path.join(target_results_dir, f"shap_dependence_{best_config_id}_{i}.png"), dpi=300)
                    plt.close(fig)
                except Exception as e:
                    logger.error(f"Error creating SHAP dependence plot for feature {i}: {str(e)}")
            
        except Exception as e:
            logger.error(f"Error in SHAP analysis: {str(e)}")
        
        # Partial dependence plots
        try:
            logger.info("Creating partial dependence plots")
            
            # Get top 5 features from bootstrap or permutation importance
            if bootstrap_results.get("feature_importance") is not None:
                top_indices = bootstrap_results["feature_importance"]["feature_indices"][:5]
            else:
                # Fallback to permutation importance
                perm_importance = calculate_permutation_importance(
                    best_model, best_X_data, y_aligned,
                    feature_names=best_feature_names
                )
                top_indices = perm_importance["feature_indices"][:5]
            
            # Create 1D partial dependence plots
            for i, feat_idx in enumerate(top_indices):
                try:
                    fig = plot_partial_dependence(
                        best_model, best_X_data,
                        feature_idx=feat_idx,
                        feature_names=best_feature_names,
                        title=f"Partial Dependence: {best_feature_names[feat_idx]} - {target}"
                    )
                    fig.savefig(os.path.join(target_results_dir, f"pdp_{best_config_id}_{i}.png"), dpi=300)
                    plt.close(fig)
                except Exception as e:
                    logger.error(f"Error creating partial dependence plot for feature {i}: {str(e)}")
            
            # Create a 2D partial dependence plot for top 2 features
            try:
                fig = plot_partial_dependence(
                    best_model, best_X_data,
                    feature_idx=top_indices[:2].tolist(),
                    feature_names=best_feature_names,
                    title=f"2D Partial Dependence: {best_feature_names[top_indices[0]]} vs {best_feature_names[top_indices[1]]} - {target}"
                )
                fig.savefig(os.path.join(target_results_dir, f"pdp_2d_{best_config_id}.png"), dpi=300)
                plt.close(fig)
            except Exception as e:
                logger.error(f"Error creating 2D partial dependence plot: {str(e)}")
            
        except Exception as e:
            logger.error(f"Error in partial dependence analysis: {str(e)}")
        
        # Step 8: Mechanistic interpretation
        logger.info("Step 8: Mechanistic interpretation")
        
        # Define a simple mechanism mapping (placeholder - customize for your features)
        mechanism_mapping = {}
        for name in best_feature_names:
            # Simple logic based on feature name patterns (customize based on your actual features)
            if "HOMO" in name or "LUMO" in name:
                mechanism_mapping[name] = "Electron transfer"
            elif "logP" in name or "logD" in name or "lipophil" in name:
                mechanism_mapping[name] = "Membrane permeability"
            elif "pKa" in name or "acid" in name or "base" in name:
                mechanism_mapping[name] = "Proton transfer"
            elif "energy" in name or "stabil" in name:
                mechanism_mapping[name] = "Conformational stability"
            elif "dipole" in name or "charge" in name:
                mechanism_mapping[name] = "Electrostatic interactions"
            else:
                mechanism_mapping[name] = "Unknown mechanism"
        
        # Get feature importance values (from bootstrap, SHAP, or permutation importance)
        if bootstrap_results.get("feature_importance") is not None:
            importance_values = bootstrap_results["feature_importance"]["mean"]
            importance_feature_indices = bootstrap_results["feature_importance"]["feature_indices"]
            importance_feature_names = best_feature_names[importance_feature_indices]
        elif 'shap_result' in locals():
            importance_values = np.mean(np.abs(shap_result["shap_values"]), axis=0)
            importance_feature_names = best_feature_names
        else:
            # Fallback to permutation importance
            perm_importance = calculate_permutation_importance(
                best_model, best_X_data, y_aligned,
                feature_names=best_feature_names
            )
            importance_values = perm_importance["importance_values"]
            importance_feature_names = perm_importance["feature_names"]
        
        # Create mechanistic interpretation
        mech_df = create_mechanism_interpretation(
            importance_values,
            importance_feature_names,
            mechanism_mapping=mechanism_mapping
        )
        
        # Save mechanistic interpretation
        mech_df.to_csv(os.path.join(target_results_dir, f"mechanism_interpretation_{best_config_id}.csv"), index=False)
        
        # Create visualization of mechanisms
        try:
            # Group by mechanism and calculate total importance
            mech_grouped = mech_df.groupby("Mechanism")["Importance_pct"].sum().reset_index()
            mech_grouped = mech_grouped.sort_values("Importance_pct", ascending=False)
            
            # Create pie chart
            fig, ax = plt.subplots(figsize=(10, 8))
            wedges, texts, autotexts = ax.pie(
                mech_grouped["Importance_pct"],
                labels=mech_grouped["Mechanism"],
                autopct='%1.1f%%',
                startangle=90,
                shadow=False,
                wedgeprops={'edgecolor': 'black', 'linewidth': 1, 'alpha': 0.7}
            )
            
            # Equal aspect ratio ensures that pie is drawn as a circle
            ax.set_aspect('equal')
            ax.set_title(f"Mechanistic Contributions for {best_config_id} - {target}", fontweight='bold', pad=20)
            
            plt.tight_layout()
            plt.savefig(os.path.join(target_results_dir, f"mechanism_pie_chart_{best_config_id}.png"), dpi=300)
            plt.close(fig)
            
        except Exception as e:
            logger.error(f"Error creating mechanism pie chart: {str(e)}")
        
        logger.info(f"Advanced validation and interpretation workflow completed successfully for target: {target}")

    # Create a summary of all targets
    logger.info("Creating summary of all targets")
    try:
        # Collect best model performance for each target
        target_summary = []
        for target in target_columns:
            target_results_dir = os.path.join(RESULTS_DIR, f"target_{target}")
            comparison_file = os.path.join(target_results_dir, "nested_cv_comparison.csv")
            
            if os.path.exists(comparison_file):
                comparison_df = pd.read_csv(comparison_file)
                best_config = comparison_df.nlargest(1, "Q² (Mean Fold)")
                
                target_summary.append({
                    "Target": target,
                    "Best Configuration": best_config["Configuration"].values[0],
                    "Q²": best_config["Q² (Mean Fold)"].values[0],
                    "R²": best_config["R² (Mean Fold)"].values[0],
                    "RMSE": best_config["RMSE (Mean Fold)"].values[0]
                })
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(target_summary)
        summary_df.to_csv(os.path.join(RESULTS_DIR, "all_targets_summary.csv"), index=False)
        
        # Create summary visualization
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Bar plot of Q² values
        targets = summary_df["Target"].values
        q2_values = summary_df["Q²"].values
        
        bars = ax.bar(targets, q2_values, color='skyblue', alpha=0.7, edgecolor='black')
        
        # Add value labels on top of bars
        for bar, value in zip(bars, q2_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Formatting
        ax.set_xlabel('Target', fontweight='bold')
        ax.set_ylabel('Q² Value', fontweight='bold')
        ax.set_title('Model Performance Across All Targets', fontweight='bold', pad=20)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim(0, max(q2_values) * 1.2)  # Add some space for labels
        
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "all_targets_performance.png"), dpi=300)
        plt.close(fig)
        
    except Exception as e:
        logger.error(f"Error creating targets summary: {str(e)}")

    logger.info("Advanced validation and interpretation workflow completed successfully for all targets")


if __name__ == "__main__":
    try:
        run_advanced_validation()
    except Exception as e:
        logger.exception(f"Error in workflow: {str(e)}")