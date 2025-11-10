"""
Cricket Prediction Configuration Module

This module contains configuration settings for the cricket runs prediction system.
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DOCS_DIR = PROJECT_ROOT / "docs"

# Data file paths
DATA_FILES = {
    'odi_batsman_raw': DATA_DIR / 'odb.csv',
    'odi_batsman_processed': DATA_DIR / 'updated_odb.csv',
    't20_batsman': DATA_DIR / 'twb.csv',
    'test_batsman': DATA_DIR / 'tb.csv'
}

# Model configuration
MODEL_CONFIG = {
    'random_state': 42,
    'test_size': 0.2,
    'linear_regression': {
        'fit_intercept': True,
        'normalize': False
    },
    'random_forest': {
        'n_estimators': 300,
        'max_depth': 20,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42
    },
    'grid_search': {
        'cv': 5,
        'scoring': 'neg_mean_squared_error',
        'param_grid': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    }
}

# Feature engineering configuration
FEATURE_CONFIG = {
    'target_column': 'Runs',
    'drop_columns': ['Player', 'Span', 'Unnamed: 0'],
    'engineered_features': {
        'consistency': {
            'formula': 'Mat / Inns',
            'handle_division_by_zero': True,
            'fill_na_with': 0
        }
    },
    'required_features': [
        'Mat', 'Inns', 'NO', 'HS', 'Ave', 'BF', 'SR', 
        '100', '50', '0', '4s', '6s', 'out', 'Consistency'
    ]
}

# Data cleaning configuration
CLEANING_CONFIG = {
    'hs_field_cleaning': {
        'remove_asterisk': True,
        'mark_out_status': True
    },
    'boundary_fields_cleaning': {
        'fields': ['4s', '6s'],
        'remove_plus_sign': True
    },
    'missing_values': {
        'strategy': 'fill_zero',  # Options: 'fill_zero', 'drop', 'mean', 'median'
        'fill_value': 0
    }
}

# Visualization configuration
VIZ_CONFIG = {
    'figure_size': (15, 10),
    'colors': {
        'primary': 'skyblue',
        'secondary': 'lightgreen',
        'accent': 'orange',
        'comparison': ['lightcoral', 'lightblue', 'lightgreen']
    },
    'style': {
        'dpi': 300,
        'alpha': 0.7,
        'edge_color': 'black'
    },
    'save_format': 'png'
}

# Example player data templates
EXAMPLE_PLAYERS = {
    'ravindra_jadeja': {
        "Player": "Ravindra Jadeja",
        "Mat": 204, "Inns": 137, "NO": 51, "HS": 87, "Ave": 32.63,
        "BF": 0, "SR": 85.44, "100": 0, "50": 13, "0": 0, 
        "4s": 405, "6s": 54, "out": 0
    },
    'rinku_singh': {
        "Player": "Rinku Singh",
        "Mat": 2, "Inns": 2, "NO": 0, "HS": 27.5, "Ave": 27.5,
        "BF": 134, "SR": 134.15, "100": 0, "50": 0, "0": 0,
        "4s": 3, "6s": 1, "out": 0
    }
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'handlers': ['console', 'file'],
    'file_path': PROJECT_ROOT / 'logs' / 'cricket_prediction.log'
}

# Validation rules
VALIDATION_RULES = {
    'required_columns': {
        'training': ['Mat', 'Inns', 'NO', 'HS', 'Ave', 'SR', '100', '50', '0', '4s', '6s', 'Runs'],
        'prediction': ['Mat', 'Inns', 'NO', 'HS', 'Ave', 'SR', '100', '50', '0', '4s', '6s']
    },
    'data_types': {
        'numeric_columns': ['Mat', 'Inns', 'NO', 'HS', 'Ave', 'BF', 'SR', '100', '50', '0', '4s', '6s', 'Runs']
    },
    'value_ranges': {
        'Mat': {'min': 0, 'max': 1000},
        'Inns': {'min': 0, 'max': 1000},
        'HS': {'min': 0, 'max': 500},
        'Ave': {'min': 0, 'max': 200},
        'SR': {'min': 0, 'max': 500}
    }
}


def get_config(section: str = None) -> Dict[str, Any]:
    """
    Get configuration settings.
    
    Args:
        section: Specific configuration section to retrieve
        
    Returns:
        Configuration dictionary or specific section
    """
    config = {
        'paths': {
            'project_root': PROJECT_ROOT,
            'data_dir': DATA_DIR,
            'models_dir': MODELS_DIR,
            'notebooks_dir': NOTEBOOKS_DIR,
            'docs_dir': DOCS_DIR
        },
        'data_files': DATA_FILES,
        'model': MODEL_CONFIG,
        'features': FEATURE_CONFIG,
        'cleaning': CLEANING_CONFIG,
        'visualization': VIZ_CONFIG,
        'examples': EXAMPLE_PLAYERS,
        'logging': LOGGING_CONFIG,
        'validation': VALIDATION_RULES
    }
    
    if section:
        return config.get(section, {})
    
    return config


def create_directories() -> None:
    """Create necessary project directories if they don't exist."""
    directories = [DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR, DOCS_DIR, 
                  PROJECT_ROOT / 'logs', PROJECT_ROOT / 'tests']
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# Create directories when module is imported
create_directories()