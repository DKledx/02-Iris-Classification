"""
Iris Classification Project - Source Package

This package contains utilities for the Iris Classification project including:
- Data loading and preprocessing
- Model training and management
- Model evaluation and metrics
- Visualization tools
"""

from .data_loader import (
    load_iris_data,
    load_processed_data,
    encode_target,
    save_data,
    load_trained_model,
    get_data_info
)

from .models import (
    ModelTrainer,
    get_model_hyperparameters
)

from .evaluation import (
    ModelEvaluator,
    calculate_additional_metrics
)

from .visualization import (
    DataVisualizer,
    ModelVisualizer,
    create_interactive_plot,
    save_all_plots
)

__version__ = "1.0.0"
__author__ = "ML Portfolio Project"
__email__ = "your.email@example.com"

__all__ = [
    # Data loading
    'load_iris_data',
    'load_processed_data', 
    'encode_target',
    'save_data',
    'load_trained_model',
    'get_data_info',
    
    # Models
    'ModelTrainer',
    'get_model_hyperparameters',
    
    # Evaluation
    'ModelEvaluator',
    'calculate_additional_metrics',
    
    # Visualization
    'DataVisualizer',
    'ModelVisualizer',
    'create_interactive_plot',
    'save_all_plots'
]
