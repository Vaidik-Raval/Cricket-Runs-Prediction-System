# 🏏 Cricket Runs Prediction System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> An end-to-end machine learning system for predicting cricket player runs based on batting statistics. This project uses Linear Regression and Random Forest models to make accurate predictions.

## 📋 Table of Contents

- [🏏 Overview](#-overview)
- [✨ Features](#-features)
- [🚀 Quick Start](#-quick-start)
- [📁 Project Structure](#-project-structure)
- [📊 Model Performance](#-model-performance)
- [💻 Usage](#-usage)
- [🛠️ Development](#️-development)


## 🏏 Overview

The Cricket Runs Prediction System analyzes historical batting data and uses machine learning algorithms to predict future runs for cricket players. It includes data preprocessing, feature engineering, model training, evaluation, and prediction capabilities.

## 📁 Project Structure

```
Cricket_Predication/
├── src/                          # Source code modules
│   ├── config.py                 # Configuration settings and parameters
│   ├── data_preprocessing.py     # Data cleaning and feature engineering
│   ├── model_training.py         # ML model training and evaluation
│   ├── visualization.py          # Data visualization functions
│   ├── utils.py                  # Utility functions and helpers
│   └── __init__.py              # Package initialization
├── data/                         # Data files
│   ├── odb.csv                   # ODI batting statistics (raw)
│   ├── updated_odb.csv           # ODI batting statistics (processed)
│   ├── twb.csv                   # T20 batting statistics
│   ├── tb.csv                    # Test batting statistics
│   └── sample_data/              # Sample datasets
├── models/                       # Trained model files
│   ├── linear_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── feature_columns.pkl
├── notebooks/                    # Jupyter notebooks
│   └── Cricket.ipynb            # Original analysis notebook
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── logs/                         # Log files
├── main.py                       # Main training script
├── predict.py                    # Prediction script
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+** 
- **pip** package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Cricket_Predication.git
cd Cricket_Predication

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train models with visualizations
python main.py --visualize --save-plots

# Make predictions interactively
python predict.py --interactive

# Use sample data for quick test
python predict.py --sample ravindra_jadeja

# Get help
python main.py --help
python predict.py --help
```

### Python API Example

```python
from src.model_training import CricketPredictor
from src.data_preprocessing import clean_batting_stats, prepare_features_target
import pandas as pd

# Load and process data
df = pd.read_csv('data/batting_stats.csv')
df_clean = clean_batting_stats(df)
X, y = prepare_features_target(df_clean)

# Train models
predictor = CricketPredictor()
results = predictor.train_models(X, y)

# Make predictions
player_data = {"Mat": 150, "Ave": 45.5, ...}  # Player statistics
predictions = predictor.predict(player_data)
print(f"Predicted runs: {predictions}")
```

## ✨ Features

### 🔧 Data Processing
- **Smart Data Cleaning**: Automatically removes special characters ('*', '+') from statistics
- **Missing Value Handling**: Intelligent imputation strategies for incomplete data
- **Feature Engineering**: Creates consistency metrics and derived features
- **Data Validation**: Comprehensive validation for data quality and completeness

### 🤖 Machine Learning
- **Multiple Models**: Linear Regression and Random Forest with hyperparameter tuning
- **Model Comparison**: Automated evaluation and performance comparison
- **Cross-Validation**: Robust model assessment with k-fold validation
- **Feature Importance**: Insights into which statistics matter most

### 📊 Visualizations
- **Performance Plots**: Prediction vs actual comparisons
- **Feature Analysis**: Importance rankings and correlations
- **Data Distribution**: Statistical summaries and distributions
- **Model Comparison**: Side-by-side metric comparisons

### 🛠️ Developer Experience
- **Command-Line Interface**: Easy-to-use training and prediction scripts
- **Python API**: Programmatic access to all functionality
- **Configuration Management**: Centralized settings and parameters
- **Comprehensive Testing**: Unit tests for reliability
- **Documentation**: Detailed guides and API documentation

## 📊 Model Performance

Based on ODI batting statistics:

| Model | MAE | MSE | R² Score |
|-------|-----|-----|----------|
| Linear Regression | 1,247.32 | 4,208,593.17 | 0.8619 |
| Random Forest | 1,164.74 | 3,756,812.83 | 0.8768 |

*Random Forest shows superior performance across all metrics*

## 🎯 Key Features Importance

Top features identified by the Random Forest model:
1. **Batting Average (Ave)** - Most predictive feature
2. **Matches Played (Mat)** - Experience factor
3. **Innings (Inns)** - Playing opportunities
4. **Strike Rate (SR)** - Scoring efficiency
5. **Consistency** - Engineered feature (Mat/Inns ratio)

## � Usage

### Command Line Interface

#### Training Models

```bash
# Basic training
python main.py

# Training with visualization
python main.py --visualize --save-plots

# Training with hyperparameter optimization
python main.py --optimize

# Custom data file
python main.py --data-file data/my_cricket_data.csv
```

#### Making Predictions

```bash
# Interactive mode - enter player stats manually
python predict.py --interactive

# Use built-in sample players
python predict.py --sample ravindra_jadeja

# Load player data from JSON file
python predict.py --player-file data/player.json

# Save results to file
python predict.py --sample rinku_singh --output-file results.json
```

### Python API

#### Complete Example

```python
import pandas as pd
from src.model_training import CricketPredictor
from src.data_preprocessing import (
    clean_batting_stats, 
    add_feature_engineering, 
    prepare_features_target,
    prepare_player_data_for_prediction
)
from src.visualization import plot_model_performance

# 1. Load and preprocess data
df = pd.read_csv('data/updated_odb.csv')
df_clean = clean_batting_stats(df)
df_features = add_feature_engineering(df_clean)
X, y = prepare_features_target(df_features)

# 2. Train models
predictor = CricketPredictor(random_state=42)
results = predictor.train_models(X, y, test_size=0.2)

# 3. Visualize performance
plot_model_performance(results)

# 4. Save trained models
predictor.save_models('models/')

# 5. Make predictions
player_data = {
    "Mat": 204, "Inns": 137, "NO": 51, "HS": 87, 
    "Ave": 32.63, "SR": 85.44, "100": 0, "50": 13, 
    "0": 0, "4s": 405, "6s": 54, "out": 0
}

prepared_data = prepare_player_data_for_prediction(
    player_data, predictor.feature_columns
)
predictions = predictor.predict(prepared_data)

print(f"Linear Regression: {predictions['linear_regression']:.2f} runs")
print(f"Random Forest: {predictions['random_forest']:.2f} runs")
```

#### Loading Saved Models

```python
from src.model_training import CricketPredictor

# Load pre-trained models
predictor = CricketPredictor()
predictor.load_models('models/')

# Make predictions immediately
predictions = predictor.predict(player_data_array)
```

## �️ Development

### Setup Development Environment

```bash
# Clone and setup
git clone https://github.com/yourusername/Cricket_Predication.git
cd Cricket_Predication

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install in development mode
pip install -r requirements.txt
pip install -e .

# Run tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Configuration

The system uses centralized configuration in `src/config.py`. Key settings:

```python
# Model parameters
MODEL_CONFIG = {
    'random_state': 42,
    'test_size': 0.2,
    'random_forest': {
        'n_estimators': 300,
        'max_depth': 20,
        'min_samples_split': 2,
        'min_samples_leaf': 1
    }
}

# Feature engineering
FEATURE_CONFIG = {
    'target_column': 'Runs',
    'drop_columns': ['Player', 'Span', 'Unnamed: 0'],
    'required_features': [
        'Mat', 'Inns', 'NO', 'HS', 'Ave', 'BF', 'SR', 
        '100', '50', '0', '4s', '6s', 'out', 'Consistency'
    ]
}
```

### Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_data_preprocessing.py

# Generate coverage report
python -m pytest tests/ --cov=src --cov-report=term-missing
```

### Adding New Features

1. **New Cricket Statistics**: Update `src/config.py` and preprocessing functions
2. **New Models**: Add to `src/model_training.py` and update configuration
3. **New Visualizations**: Extend `src/visualization.py`
4. **Always add tests** for new functionality
