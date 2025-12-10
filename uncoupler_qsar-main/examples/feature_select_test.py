import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

from uncoupler_qsar.data import DescriptorSelector, analyze_feature_correlations
from uncoupler_qsar.data import load_features, load_targets, merge_features_targets

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def feature_selection_test(
    features_file: str,
    targets_file: str,
    target_column: str,
    output_dir: str = "feature_selection_results",
    methods: list = None,
    max_features: int = None,
    threshold: float = 0.8
):
    """
    Test and compare different feature selection methods before modeling.
    
    Parameters
    ----------
    features_file : str
        Path to features CSV file.
    targets_file : str
        Path to targets CSV file.
    target_column : str
        Name of the target column to predict.
    output_dir : str
        Directory to save results.
    methods : list, optional
        List of feature selection methods to test.
        Defaults to ["vif", "correlation", "mutual_info", "lasso", "mrmr", "sis", "ensemble"].
    max_features : int, optional
        Maximum number of features to select. If None, will be determined automatically.
    threshold : float, default=0.8
        Correlation threshold for feature selection.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Default methods if not specified
    if methods is None:
        methods = ["vif", "correlation", "mutual_info", "lasso", "mrmr", "sis", "ensemble"]
    
    # Step 1: Load and preprocess data
    logger.info("Loading and preprocessing data")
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
    y_aligned = merged_df[target_column].values if target_column in merged_df else None
    
    if y_aligned is None:
        logger.error(f"Target column '{target_column}' not found. Available columns: {list(merged_df.columns)}")
        return
    
    # Step 2: Analyze feature correlations
    logger.info("Analyzing feature correlations")
    corr_df, _ = analyze_feature_correlations(X_aligned, feature_names, threshold, plot=True)
    
    # Save correlation matrix
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    sns.heatmap(corr_df, mask=mask, cmap="coolwarm", annot=False, 
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=300)
    plt.close()
    
    # Save high correlation pairs to CSV
    high_corr_pairs = []
    for i in range(len(feature_names)):
        for j in range(i+1, len(feature_names)):
            r = corr_df.iloc[i, j]
            if abs(r) >= threshold:
                high_corr_pairs.append({
                    "Feature1": feature_names[i],
                    "Feature2": feature_names[j],
                    "Correlation": r
                })
    
    if high_corr_pairs:
        high_corr_df = pd.DataFrame(high_corr_pairs)
        high_corr_df.to_csv(os.path.join(output_dir, "high_correlation_pairs.csv"), index=False)
        logger.info(f"Found {len(high_corr_pairs)} highly correlated feature pairs (|r| >= {threshold})")
    
    # Step 3: Apply different feature selection methods
    logger.info("Applying different feature selection methods")
    
    # Results storage
    all_selections = {}
    importance_data = []
    
    for method in methods:
        try:
            logger.info(f"Testing feature selection method: {method}")
            selector = DescriptorSelector(
                method=method,
                threshold=threshold,
                max_features=max_features
            )
            
            # Fit selector
            selector.fit(X_aligned, y_aligned, feature_names)
            
            # Store results
            selected_indices = selector.selected_indices
            selected_names = selector.selected_names
            
            all_selections[method] = {
                "indices": selected_indices,
                "names": selected_names
            }
            
            # Log results
            logger.info(f"{method} selected {len(selected_names)} features: {selected_names}")
            
            # Store for importance visualization
            for i, feature in enumerate(selected_names):
                importance_data.append({
                    "Method": method,
                    "Feature": feature,
                    "Rank": i+1
                })
        except Exception as e:
            logger.error(f"Error in {method} method: {str(e)}")
    
    # Step 4: Calculate feature selection frequency
    feature_frequency = {feature: 0 for feature in feature_names}
    for method, selection in all_selections.items():
        for feature in selection["names"]:
            feature_frequency[feature] += 1
    
    # Sort by frequency
    feature_frequency = {k: v for k, v in sorted(feature_frequency.items(), 
                                                key=lambda item: item[1], reverse=True)}
    
    # Create frequency DataFrame
    freq_df = pd.DataFrame([
        {"Feature": k, "Selection_Frequency": v, "Frequency_Percent": (v / len(methods)) * 100} 
        for k, v in feature_frequency.items() if v > 0
    ])
    
    # Save frequency data
    freq_df.to_csv(os.path.join(output_dir, "feature_selection_frequency.csv"), index=False)
    
    # Step 5: Create result tables
    results_table = pd.DataFrame(index=feature_names)
    for method in methods:
        if method in all_selections:
            selection = all_selections[method]
            results_table[method] = [1 if feature in selection["names"] else 0 for feature in feature_names]
    
    results_table["Total_Count"] = results_table.sum(axis=1)
    results_table["Selection_Percent"] = (results_table["Total_Count"] / len(methods)) * 100
    
    # Sort by selection frequency
    results_table = results_table.sort_values(by="Total_Count", ascending=False)
    
    # Save results table
    results_table.to_csv(os.path.join(output_dir, "feature_selection_comparison.csv"))
    
    # Step 6: Visualizations
    # Plot selection frequency
    plt.figure(figsize=(12, 8))
    top_features = freq_df.head(20) if len(freq_df) > 20 else freq_df
    sns.barplot(x="Frequency_Percent", y="Feature", data=top_features, palette="viridis")
    plt.title("Feature Selection Frequency Across Methods")
    plt.xlabel("Selection Frequency (%)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_selection_frequency.png"), dpi=300)
    plt.close()
    
    # Create importance DataFrame
    importance_df = pd.DataFrame(importance_data)
    
    if not importance_df.empty:
        # Plot feature rankings by method
        plt.figure(figsize=(14, 10))
        
        # Get top 15 features by frequency
        top_features = freq_df.head(15)["Feature"].tolist() if len(freq_df) > 15 else freq_df["Feature"].tolist()
        
        # Filter importance data to top features
        plot_df = importance_df[importance_df["Feature"].isin(top_features)]
        
        if not plot_df.empty:
            grid = sns.catplot(
                data=plot_df, x="Method", y="Feature", 
                hue="Rank", palette="viridis", 
                kind="swarm", height=8, aspect=1.5
            )
            plt.title("Feature Selection Rankings by Method")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "feature_selection_rankings.png"), dpi=300)
            plt.close()
    
    logger.info(f"Results saved to {output_dir}")
    return all_selections, results_table

# Example usage
if __name__ == "__main__":
    # Example paths - update these to point to your data files
    features_file = os.path.join("data", "updated_feature", "nic_all_combined_features.csv")
    targets_file = os.path.join("data", "updated_feature", "nic_all_activity_updated.csv")
    target_column = "2uM_uncouple"  # Replace with your target column name
    
    # Run feature selection test
    feature_selection_test(
        features_file=features_file,
        targets_file=targets_file,
        target_column=target_column,
        output_dir="feature_selection_results",
        methods=["vif", "correlation", "mutual_info", "lasso", "mrmr", "sis", "ensemble"],
        max_features=7,  # Limit to 7 features per method
        threshold=0.8
    )