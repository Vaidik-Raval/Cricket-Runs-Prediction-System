"""
Cricket Prediction Utilities Module

This module contains utility functions for the cricket prediction system.
"""

import pandas as pd
import numpy as np
import logging
import os
import json
from typing import Dict, Any, List, Optional
from pathlib import Path
import joblib
from .config import get_config, LOGGING_CONFIG


def setup_logging() -> logging.Logger:
    """
    Set up logging configuration for the application.
    
    Returns:
        Configured logger instance
    """
    config = LOGGING_CONFIG
    
    # Create logs directory if it doesn't exist
    log_file = Path(config['file_path'])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config['level']),
        format=config['format'],
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file)
        ]
    )
    
    return logging.getLogger(__name__)


def validate_player_data(player_data: Dict[str, Any], required_fields: List[str] = None) -> bool:
    """
    Validate player data before prediction.
    
    Args:
        player_data: Dictionary containing player statistics
        required_fields: List of required field names
        
    Returns:
        True if valid, False otherwise
    """
    if required_fields is None:
        config = get_config('validation')
        required_fields = config['required_columns']['prediction']
    
    # Check if all required fields are present
    missing_fields = [field for field in required_fields if field not in player_data]
    if missing_fields:
        print(f"Missing required fields: {missing_fields}")
        return False
    
    # Check data types and ranges
    validation_config = get_config('validation')
    value_ranges = validation_config.get('value_ranges', {})
    
    for field, value in player_data.items():
        if field in value_ranges:
            range_config = value_ranges[field]
            if not (range_config['min'] <= value <= range_config['max']):
                print(f"Value for {field} ({value}) is outside valid range "
                      f"[{range_config['min']}, {range_config['max']}]")
                return False
    
    return True


def load_data(file_path: str, validate: bool = True) -> Optional[pd.DataFrame]:
    """
    Load and validate CSV data.
    
    Args:
        file_path: Path to the CSV file
        validate: Whether to perform data validation
        
    Returns:
        Loaded DataFrame or None if loading fails
    """
    logger = setup_logging()
    
    try:
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return None
        
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded data from {file_path}. Shape: {df.shape}")
        
        if validate:
            if not validate_dataframe(df):
                logger.warning("Data validation failed")
                
        return df
        
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {str(e)}")
        return None


def validate_dataframe(df: pd.DataFrame, data_type: str = 'training') -> bool:
    """
    Validate DataFrame structure and content.
    
    Args:
        df: DataFrame to validate
        data_type: Type of data ('training' or 'prediction')
        
    Returns:
        True if valid, False otherwise
    """
    config = get_config('validation')
    required_columns = config['required_columns'].get(data_type, [])
    
    # Check required columns
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns: {missing_columns}")
        return False
    
    # Check for empty dataframe
    if df.empty:
        print("DataFrame is empty")
        return False
    
    # Check numeric columns
    numeric_columns = config['data_types']['numeric_columns']
    for col in numeric_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                print(f"Column {col} should be numeric but isn't")
                return False
    
    return True


def save_model_metadata(model_path: str, metadata: Dict[str, Any]) -> None:
    """
    Save model metadata as JSON.
    
    Args:
        model_path: Path where model is saved
        metadata: Dictionary containing model metadata
    """
    metadata_path = model_path.replace('.pkl', '_metadata.json')
    
    try:
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4, default=str)
    except Exception as e:
        print(f"Error saving metadata: {str(e)}")


def load_model_metadata(model_path: str) -> Optional[Dict[str, Any]]:
    """
    Load model metadata from JSON file.
    
    Args:
        model_path: Path where model is saved
        
    Returns:
        Metadata dictionary or None if loading fails
    """
    metadata_path = model_path.replace('.pkl', '_metadata.json')
    
    try:
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading metadata: {str(e)}")
    
    return None


def format_prediction_output(predictions: Dict[str, float], player_name: str = "Player") -> str:
    """
    Format prediction results for display.
    
    Args:
        predictions: Dictionary containing model predictions
        player_name: Name of the player
        
    Returns:
        Formatted prediction string
    """
    output_lines = [f"\n🏏 Cricket Runs Prediction for {player_name} 🏏"]
    output_lines.append("=" * 50)
    
    for model_name, prediction in predictions.items():
        model_display = model_name.replace('_', ' ').title()
        output_lines.append(f"{model_display}: {prediction:.2f} runs")
    
    # Add interpretation
    if len(predictions) > 1:
        avg_prediction = np.mean(list(predictions.values()))
        output_lines.append("-" * 30)
        output_lines.append(f"Average Prediction: {avg_prediction:.2f} runs")
    
    return "\n".join(output_lines)


def get_sample_player_data(player_name: str = "ravindra_jadeja") -> Optional[Dict[str, Any]]:
    """
    Get sample player data for testing.
    
    Args:
        player_name: Name of the sample player
        
    Returns:
        Player data dictionary or None if not found
    """
    examples = get_config('examples')
    return examples.get(player_name)


def create_project_summary() -> str:
    """
    Create a summary of the project structure and capabilities.
    
    Returns:
        Project summary string
    """
    summary = """
🏏 Cricket Runs Prediction System 🏏
=====================================

This system predicts cricket player runs using machine learning models.

📁 Project Structure:
├── src/                    # Source code modules
│   ├── config.py          # Configuration settings
│   ├── data_preprocessing.py  # Data cleaning & feature engineering
│   ├── model_training.py   # ML model training & evaluation
│   ├── visualization.py    # Data visualization functions
│   └── utils.py           # Utility functions
├── data/                   # Data files
├── models/                 # Trained model files
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
└── docs/                  # Documentation

🔧 Key Features:
• Data preprocessing and cleaning
• Feature engineering (Consistency metric)
• Multiple ML models (Linear Regression, Random Forest)
• Model comparison and evaluation
• Prediction for new players
• Comprehensive visualizations
• Configuration management
• Model persistence

📊 Supported Models:
• Linear Regression
• Random Forest Regressor (with hyperparameter tuning)

📈 Evaluation Metrics:
• Mean Absolute Error (MAE)
• Mean Squared Error (MSE)
• R-squared (R²) Score

🎯 Usage:
1. Train models using historical batting data
2. Evaluate model performance
3. Make predictions for new players
4. Visualize results and feature importance
"""
    return summary


def print_model_comparison(results: Dict[str, Any]) -> None:
    """
    Print a formatted comparison of model results.
    
    Args:
        results: Dictionary containing model training results
    """
    print("\n" + "="*60)
    print("          MODEL PERFORMANCE COMPARISON")
    print("="*60)
    
    models_to_compare = [k for k in results.keys() if k != 'test_data']
    
    for model_name in models_to_compare:
        if isinstance(results[model_name], dict):
            metrics = results[model_name]
            model_display = model_name.replace('_', ' ').title()
            
            print(f"\n{model_display}:")
            print(f"  • MAE:  {metrics.get('mae', 'N/A'):.4f}")
            print(f"  • MSE:  {metrics.get('mse', 'N/A'):.2f}")
            print(f"  • R²:   {metrics.get('r2', 'N/A'):.4f}")
    
    print("\n" + "="*60)
    
    # Determine best model
    if len(models_to_compare) > 1:
        best_model = min(models_to_compare, 
                        key=lambda x: results[x].get('mse', float('inf')))
        best_model_display = best_model.replace('_', ' ').title()
        print(f"🏆 Best Model (lowest MSE): {best_model_display}")
        print("="*60)