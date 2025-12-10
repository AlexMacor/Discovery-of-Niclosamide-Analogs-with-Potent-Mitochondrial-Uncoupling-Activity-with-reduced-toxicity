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

# Set paths
DATA_DIR = "data"
RESULTS_DIR = "results"
FEATURES_FILE = os.path.join(DATA_DIR, "1um_unc_AllCombine.csv")
TARGETS_FILE = os.path.join(DATA_DIR, "nic_uncoupler-all_activity.csv")

# Create output directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_workflow():
    """Run the complete QSAR modeling workflow."""
    logger.info("Starting QSAR modeling workflow")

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
    
    # Loop through all target columns
    for target in target_columns:
        # # Skip targets that are not 2uM_inhibitor
        # if target != "2uM_inhibitor":
        #     continue
        
        logger.info(f"Processing target: {target}")
        
        # Create target-specific results directory
        target_results_dir = os.path.join(RESULTS_DIR, target)
        os.makedirs(target_results_dir, exist_ok=True)
        
        y_aligned = merged_df[target].values
        
        logger.info(f"Data loaded: {X_aligned.shape[0]} samples, {X_aligned.shape[1]} features")
        logger.info(f"Target: {target}")
        
        # Step 2: Analyze data and features
        logger.info("Step 2: Analyzing data and features")
        
        # Analyze feature correlations
        corr_matrix, corr_fig = analyze_feature_correlations(X_aligned, feature_names)
        corr_fig.savefig(os.path.join(target_results_dir, "feature_correlations.png"), dpi=300)
        plt.close()
        
        # Visualize chemical space
        cs_fig, pca = plot_chemical_space(
            X_aligned, y_aligned, 
            feature_names=feature_names, 
            title=f"Chemical Space of Uncoupler Compounds - {target}"
        )
        cs_fig.savefig(os.path.join(target_results_dir, "chemical_space.png"), dpi=300)
        plt.close()
        
        # Step 3: Create and evaluate individual models
        logger.info("Step 3: Creating and evaluating individual models")
        
        # Define models to try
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
        # Initialize dictionary to store results
        model_results = {}
        
        # Train and evaluate each model
        for model_name, model_params in models:
            logger.info(f"Training and evaluating {model_name} model for target {target}")
            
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
            model_results[model_name] = {
                "model": model,
                "cv_results": cv_results,
                "importance": importance,
                "y_rand_results": y_rand_results
            }
            
            # Create visualizations
            fig1 = plot_actual_vs_predicted(
                cv_results["y_true"], cv_results["y_pred"],
                sample_names=sample_names,
                title=f"Actual vs. Predicted ({model_name}) - {target}",
                metrics=cv_results["metrics"]
            )
            fig1.savefig(os.path.join(target_results_dir, f"{model_name.lower().replace(' ', '_')}_actual_vs_pred.png"), dpi=300)
            plt.close(fig1)
            
            fig2 = plot_feature_importance(
                importance["importance_values"],
                importance["feature_names"],
                title=f"Feature Importance ({model_name}) - {target}",
                importance_type=importance["importance_type"],
                top_n=10,  # Show only top 10 features
                horizontal=True,  # Use horizontal bars
                error_bars=importance.get("importance_std")  # Add error bars if available
            )
            fig2.savefig(os.path.join(target_results_dir, f"{model_name.lower().replace(' ', '_')}_feature_importance.png"), dpi=300)
            plt.close(fig2)
            
            fig3 = plot_y_randomization_test(
                y_rand_results,
                title=f"Y-Randomization Test ({model_name}) - {target}"
            )
            fig3.savefig(os.path.join(target_results_dir, f"{model_name.lower().replace(' ', '_')}_y_randomization.png"), dpi=300)
            plt.close(fig3)
            
            # Create model dashboard
            create_model_dashboard(
                {
                    "model_name": model_name,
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
                os.path.join(target_results_dir, f"{model_name.lower().replace(' ', '_')}_dashboard.pdf"),
                feature_names=feature_names,
                sample_names=sample_names,
                title=f"{model_name} QSAR Model Dashboard - {target}"
            )
        
        # Step 4: Compare models and select best
        logger.info(f"Step 4: Comparing models and selecting best for target {target}")
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in model_results.items():
            metrics = results["cv_results"]["metrics"]
            comparison_data.append({
                "Model": model_name,
                "R²": metrics.get("r2", np.nan),
                "Q²": metrics.get("q2", np.nan),
                "RMSE": metrics.get("rmse", np.nan),
                "MAE": metrics.get("mae", np.nan),
                "Y-Rand p-value": results["y_rand_results"]["p_values"]["q2"]
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df.to_csv(os.path.join(target_results_dir, "model_comparison.csv"), index=False)
        logger.info(f"Model comparison for {target}:\n" + str(comparison_df))
        
        # Select best model based on Q²
        best_model_name = comparison_df.loc[comparison_df["Q²"].idxmax()]["Model"]
        best_model = model_results[best_model_name]["model"]
        logger.info(f"Best model for {target}: {best_model_name} (Q² = {comparison_df.loc[comparison_df['Model'] == best_model_name, 'Q²'].values[0]:.3f})")
        
        # Step 5: Create ensemble model
        logger.info(f"Step 5: Creating ensemble model for target {target}")
        
        # Create ensemble from top 3 models
        top_models = comparison_df.nlargest(3, "Q²")["Model"].values
        logger.info(f"Creating ensemble from: {', '.join(top_models)}")
        
        ensemble = ConsensusQSARModel()
        for model_name in top_models:
            ensemble.add_model(model_results[model_name]["model"])
        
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
                title=f"SHAP Feature Importance ({best_model_name}) - {target}"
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
        best_model.save(os.path.join(target_results_dir, f"best_model_{best_model_name.lower().replace(' ', '_')}.joblib"))
        
        # Save ensemble model
        ensemble.save(os.path.join(target_results_dir, "ensemble_model.joblib"))
        
        logger.info(f"QSAR modeling workflow completed successfully for target {target}")


if __name__ == "__main__":
    try:
        run_workflow()
    except Exception as e:
        logger.exception(f"Error in workflow: {str(e)}")