# Cricket Runs Prediction - Quick Start Guide

## Installation and Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "from src import utils; print('✅ Installation successful!')"
   ```

## Quick Examples

### Train Models
```bash
# Basic training
python main.py

# Training with visualization
python main.py --visualize --save-plots

# Training with hyperparameter optimization
python main.py --optimize
```

### Make Predictions
```bash
# Interactive mode
python predict.py --interactive

# Use sample data
python predict.py --sample ravindra_jadeja

# Specific player (requires input)
python predict.py --player "Virat Kohli"
```

### Python API Usage

```python
# Import modules
from src.model_training import CricketPredictor
from src.data_preprocessing import clean_batting_stats, add_feature_engineering, prepare_features_target
import pandas as pd

# Load and preprocess data
df = pd.read_csv('data/updated_odb.csv')
df_clean = clean_batting_stats(df)
df_features = add_feature_engineering(df_clean)
X, y = prepare_features_target(df_features)

# Train models
predictor = CricketPredictor()
results = predictor.train_models(X, y)

# Make predictions
player_data = {
    "Mat": 204, "Inns": 137, "NO": 51, "HS": 87, "Ave": 32.63,
    "BF": 0, "SR": 85.44, "100": 0, "50": 13, "0": 0, 
    "4s": 405, "6s": 54, "out": 0
}

from src.data_preprocessing import prepare_player_data_for_prediction
prepared_data = prepare_player_data_for_prediction(player_data, predictor.feature_columns)
predictions = predictor.predict(prepared_data)
print(predictions)
```

## Project Structure

```
Cricket_Predication/
├── src/                    # Source code
├── data/                   # Data files
├── models/                 # Trained models
├── notebooks/              # Jupyter notebooks
├── tests/                  # Unit tests
├── main.py                 # Training script
├── predict.py              # Prediction script
├── requirements.txt        # Dependencies
└── README.md              # Full documentation
```

## Key Features

- **Data Preprocessing**: Automatic cleaning and feature engineering
- **Multiple Models**: Linear Regression and Random Forest
- **Model Evaluation**: Comprehensive metrics and visualizations
- **Easy Predictions**: Command-line and Python API
- **Configuration**: Centralized settings management