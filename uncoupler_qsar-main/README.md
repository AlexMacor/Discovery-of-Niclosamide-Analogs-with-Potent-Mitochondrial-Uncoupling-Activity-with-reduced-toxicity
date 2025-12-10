# uncoupler_qsar

Robust QSAR modeling for mitochondrial uncoupler compounds with small datasets.

## Overview

This repository contains Python code for developing and validating Quantitative Structure-Activity Relationship (QSAR) models for mitochondrial uncoupler compounds. It is specifically designed to address the challenges of working with small datasets (n ≈ 30) while maintaining scientific rigor and interpretability.

## Key Features

- **Statistical Rigor**: Implementation of proper nested cross-validation to avoid data leakage
- **Multiple Validation Approaches**: LOOCV, repeated k-fold CV, Y-randomization, and applicability domain assessment
- **Multiple Algorithms**: Support for various regression techniques with hyperparameter optimization
- **Feature Selection**: Principled approaches to feature selection with minimal risk of overfitting
- **Mechanistic Interpretation**: Tools for interpreting model decisions and relating them to uncoupling mechanisms
- **Visualization**: Publication-quality visualizations for model performance and feature importance
- **Documentation**: Comprehensive documentation and example workflows

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/uncoupler_qsar.git
cd uncoupler_qsar

# Install the package
pip install -e .
```

## Quick Start

```python
from uncoupler_qsar.data import load_features, load_targets
from uncoupler_qsar.modeling import uncoupler_qsarModel
from uncoupler_qsar.visualization import plot_actual_vs_predicted

# Load your data
X, feature_names, sample_names = load_features('path/to/features.csv')
y, target_names = load_targets('path/to/targets.csv')

# Create and train a model with default settings
model = uncoupler_qsarModel()
model.fit(X, y)

# Evaluate model performance with proper validation
results = model.evaluate()
print(f"Q² (LOOCV): {results['q2_loocv']:.3f}")
print(f"RMSE (LOOCV): {results['rmse_loocv']:.3f}")
print(f"Q² (Repeated 5-fold CV): {results['q2_repeated_cv']:.3f} ± {results['q2_std']:.3f}")

# Visualize results
plot_actual_vs_predicted(results['y_true'], results['y_pred'], 
                        sample_names, "My QSAR Model")

# Get feature importance
importance = model.feature_importance()
```

## Documentation

For detailed documentation, including examples and API reference, see the [docs](./docs) directory.

## Data Format

Input feature files should be CSV files with the first column containing compound identifiers and subsequent columns containing descriptor values. Target files should also be CSV format with the first column matching the compound identifiers in the feature file.

## Directory Structure

```
uncoupler_qsar/
├── data/                # Example datasets
├── docs/                # Documentation
├── examples/            # Example scripts
├── notebooks/           # Jupyter notebooks with tutorials
├── src/                 # Source code
│   └── uncoupler_qsar/   # Main package
│       ├── data.py      # Data loading and preprocessing
│       ├── modeling.py  # Core modeling functionality
│       ├── validation.py # Validation techniques
│       ├── visualization.py # Visualization utilities
│       └── interpretation.py # Model interpretation tools
└── tests/               # Unit tests
```

## Citation

If you use this software in your research, please cite:

```
@software{uncoupler_qsar2025,
  author = {Your Name},
  title = {uncoupler_qsar: Robust QSAR Modeling for Small Datasets},
  year = {2025},
  url = {https://github.com/yourusername/uncoupler_qsar}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.