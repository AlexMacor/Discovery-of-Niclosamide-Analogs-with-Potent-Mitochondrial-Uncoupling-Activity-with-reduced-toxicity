"""
UncouplerQSAR: Robust QSAR Modeling for Small Molecular Datasets

A specialized Python package for developing robust 
Quantitative Structure-Activity Relationship (QSAR) models 
with small chemical datasets, focusing on mitochondrial uncoupler compounds.

Main modules:
- data: Data loading, preprocessing, and handling
- modeling: Core QSAR model building functionality
- validation: Rigorous statistical validation techniques
- visualization: Publication-quality visualization utilities
- interpretation: Model interpretation and mechanistic analysis
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
__license__ = "MIT"
__all__ = ["data", "modeling", "validation", "visualization", "interpretation"]

import logging

# Set up package-level logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a console handler if none exists
if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

# Import key modules
from . import data
from . import modeling
from . import validation
from . import visualization
from . import interpretation