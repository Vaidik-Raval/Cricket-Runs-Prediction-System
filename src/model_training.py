"""
Cricket Model Training Module

This module contains functions for training and evaluating machine learning models
for cricket runs prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Tuple, Dict, Any
import joblib
import os


class CricketPredictor:
    """
    Cricket runs prediction model class that handles training and evaluation
    of multiple ML algorithms.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the CricketPredictor.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.linear_regression = None
        self.random_forest = None
        self.feature_columns = None
        self.is_trained = False
        
    def train_models(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict[str, Any]:
        """
        Train both Linear Regression and Random Forest models.
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary containing training results and metrics
        """
        # Store feature columns for later use
        self.feature_columns = list(X.columns)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        
        # Train Linear Regression
        self.linear_regression = LinearRegression()
        self.linear_regression.fit(X_train, y_train)
        
        # Train Random Forest with optimized parameters
        self.random_forest = RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=self.random_state
        )
        self.random_forest.fit(X_train, y_train)
        
        # Make predictions
        y_pred_lr = self.linear_regression.predict(X_test)
        y_pred_rf = self.random_forest.predict(X_test)
        
        # Calculate metrics
        results = {
            'linear_regression': {
                'mae': mean_absolute_error(y_test, y_pred_lr),
                'mse': mean_squared_error(y_test, y_pred_lr),
                'r2': r2_score(y_test, y_pred_lr)
            },
            'random_forest': {
                'mae': mean_absolute_error(y_test, y_pred_rf),
                'mse': mean_squared_error(y_test, y_pred_rf),
                'r2': r2_score(y_test, y_pred_rf)
            },
            'test_data': {
                'X_test': X_test,
                'y_test': y_test,
                'y_pred_lr': y_pred_lr,
                'y_pred_rf': y_pred_rf
            }
        }
        
        self.is_trained = True
        return results
    
    def optimize_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        """
        Optimize Random Forest hyperparameters using Grid Search.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Best Random Forest model
        """
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestRegressor(random_state=self.random_state)
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        
        return grid_search.best_estimator_
    
    def predict(self, player_data: np.ndarray, model_type: str = 'both') -> Dict[str, float]:
        """
        Make predictions for new player data.
        
        Args:
            player_data: Preprocessed player statistics
            model_type: 'linear', 'random_forest', or 'both'
            
        Returns:
            Dictionary with predictions
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before making predictions")
        
        predictions = {}
        
        if model_type in ['linear', 'both'] and self.linear_regression:
            predictions['linear_regression'] = self.linear_regression.predict(player_data)[0]
        
        if model_type in ['random_forest', 'both'] and self.random_forest:
            predictions['random_forest'] = self.random_forest.predict(player_data)[0]
        
        return predictions
    
    def save_models(self, model_dir: str) -> None:
        """
        Save trained models to disk.
        
        Args:
            model_dir: Directory to save models
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before saving")
        
        os.makedirs(model_dir, exist_ok=True)
        
        if self.linear_regression:
            joblib.dump(self.linear_regression, os.path.join(model_dir, 'linear_regression_model.pkl'))
        
        if self.random_forest:
            joblib.dump(self.random_forest, os.path.join(model_dir, 'random_forest_model.pkl'))
        
        # Save feature columns
        joblib.dump(self.feature_columns, os.path.join(model_dir, 'feature_columns.pkl'))
    
    def load_models(self, model_dir: str) -> None:
        """
        Load trained models from disk.
        
        Args:
            model_dir: Directory containing saved models
        """
        lr_path = os.path.join(model_dir, 'linear_regression_model.pkl')
        rf_path = os.path.join(model_dir, 'random_forest_model.pkl')
        features_path = os.path.join(model_dir, 'feature_columns.pkl')
        
        if os.path.exists(lr_path):
            self.linear_regression = joblib.load(lr_path)
        
        if os.path.exists(rf_path):
            self.random_forest = joblib.load(rf_path)
        
        if os.path.exists(features_path):
            self.feature_columns = joblib.load(features_path)
        
        self.is_trained = True


def plot_model_performance(results: Dict[str, Any], save_path: str = None) -> None:
    """
    Create visualizations for model performance comparison.
    
    Args:
        results: Results dictionary from model training
        save_path: Optional path to save plots
    """
    test_data = results['test_data']
    y_test = test_data['y_test']
    y_pred_lr = test_data['y_pred_lr']
    y_pred_rf = test_data['y_pred_rf']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Prediction vs Actual plots
    axes[0, 0].scatter(y_test, y_pred_lr, color='blue', alpha=0.6)
    axes[0, 0].plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'k--', lw=2)
    axes[0, 0].set_xlabel('Actual Runs')
    axes[0, 0].set_ylabel('Predicted Runs (Linear Regression)')
    axes[0, 0].set_title('Linear Regression: Prediction vs Actual')
    
    axes[0, 1].scatter(y_test, y_pred_rf, color='green', alpha=0.6)
    axes[0, 1].plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'k--', lw=2)
    axes[0, 1].set_xlabel('Actual Runs')
    axes[0, 1].set_ylabel('Predicted Runs (Random Forest)')
    axes[0, 1].set_title('Random Forest: Prediction vs Actual')
    
    # Residual plots
    axes[1, 0].scatter(y_pred_lr, y_pred_lr - y_test, color='blue', alpha=0.6)
    axes[1, 0].axhline(y=0, color='k', linestyle='--')
    axes[1, 0].set_xlabel('Predicted Runs (Linear Regression)')
    axes[1, 0].set_ylabel('Residuals')
    axes[1, 0].set_title('Linear Regression: Residuals')
    
    axes[1, 1].scatter(y_pred_rf, y_pred_rf - y_test, color='green', alpha=0.6)
    axes[1, 1].axhline(y=0, color='k', linestyle='--')
    axes[1, 1].set_xlabel('Predicted Runs (Random Forest)')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Random Forest: Residuals')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_feature_importance(model: RandomForestRegressor, feature_names: list, save_path: str = None) -> None:
    """
    Plot feature importance for Random Forest model.
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    feature_importances = model.feature_importances_
    sorted_idx = np.argsort(feature_importances)
    
    plt.barh(range(len(sorted_idx)), feature_importances[sorted_idx], align='center')
    plt.yticks(range(len(sorted_idx)), np.array(feature_names)[sorted_idx])
    plt.xlabel('Feature Importance')
    plt.title('Random Forest: Feature Importance')
    
    if save_path:
        plt.savefig(save_path)
    plt.show()