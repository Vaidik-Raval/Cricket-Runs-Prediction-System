"""
Cricket Runs Prediction Package

A comprehensive machine learning system for predicting cricket player runs.
"""

__version__ = "1.0.0"
__author__ = "Cricket ML Team"
__email__ = "cricket.ml@example.com"

from .data_preprocessing import clean_batting_stats, add_feature_engineering, prepare_features_target
from .model_training import CricketPredictor, plot_model_performance, plot_feature_importance
from .visualization import plot_batting_statistics_overview, plot_runs_distribution
from .utils import setup_logging, validate_player_data, format_prediction_output
from .config import get_config

__all__ = [
    'clean_batting_stats',
    'add_feature_engineering', 
    'prepare_features_target',
    'CricketPredictor',
    'plot_model_performance',
    'plot_feature_importance',
    'plot_batting_statistics_overview',
    'plot_runs_distribution',
    'setup_logging',
    'validate_player_data',
    'format_prediction_output',
    'get_config'
]