"""
Cricket Data Visualization Module

This module contains functions for creating visualizations of cricket data
and model performance.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Optional


def plot_batting_statistics_overview(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Create overview plots for batting statistics data.
    
    Args:
        df: DataFrame containing batting statistics
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Histogram of 4s
    if '4s' in df.columns:
        axes[0, 0].hist(df['4s'], bins=20, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Distribution of 4s')
        axes[0, 0].set_xlabel('Number of 4s')
        axes[0, 0].set_ylabel('Frequency')
    
    # Plot 2: Scatter plot between 4s and 6s
    if '4s' in df.columns and '6s' in df.columns:
        axes[0, 1].scatter(df['4s'], df['6s'], color='green', alpha=0.6)
        axes[0, 1].set_title('4s vs 6s')
        axes[0, 1].set_xlabel('Number of 4s')
        axes[0, 1].set_ylabel('Number of 6s')
    
    # Plot 3: Box plot for Highest Score
    if 'HS' in df.columns:
        sns.boxplot(x=df['HS'], ax=axes[1, 0], color='orange')
        axes[1, 0].set_title('Distribution of Highest Score (HS)')
        axes[1, 0].set_xlabel('Highest Score')
    
    # Plot 4: Correlation heatmap
    numeric_columns = df.select_dtypes(include=[np.number]).columns[:10]  # Limit to first 10 numeric columns
    if len(numeric_columns) > 1:
        corr_matrix = df[numeric_columns].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=axes[1, 1], 
                   fmt='.2f', square=True)
        axes[1, 1].set_title('Correlation Heatmap')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_runs_distribution(df: pd.DataFrame, target_col: str = 'Runs', save_path: str = None) -> None:
    """
    Plot distribution of runs (target variable).
    
    Args:
        df: DataFrame containing the data
        target_col: Name of the target column
        save_path: Optional path to save the plot
    """
    if target_col not in df.columns:
        print(f"Warning: Column '{target_col}' not found in DataFrame")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Histogram
    axes[0].hist(df[target_col], bins=30, color='lightblue', edgecolor='black', alpha=0.7)
    axes[0].set_title(f'Distribution of {target_col}')
    axes[0].set_xlabel(target_col)
    axes[0].set_ylabel('Frequency')
    
    # Box plot
    sns.boxplot(y=df[target_col], ax=axes[1], color='lightgreen')
    axes[1].set_title(f'{target_col} - Box Plot')
    axes[1].set_ylabel(target_col)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_feature_relationships(df: pd.DataFrame, features: List[str], 
                             target_col: str = 'Runs', save_path: str = None) -> None:
    """
    Plot relationships between key features and target variable.
    
    Args:
        df: DataFrame containing the data
        features: List of feature names to plot
        target_col: Name of the target column
        save_path: Optional path to save the plot
    """
    # Filter features that exist in the dataframe
    available_features = [f for f in features if f in df.columns]
    
    if not available_features or target_col not in df.columns:
        print("Warning: Required columns not found in DataFrame")
        return
    
    n_features = len(available_features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_features > 1 else [axes]
    
    for i, feature in enumerate(available_features):
        row = i // n_cols
        col = i % n_cols
        
        if n_rows == 1:
            ax = axes[col] if n_features > 1 else axes
        else:
            ax = axes[row, col]
        
        ax.scatter(df[feature], df[target_col], alpha=0.6)
        ax.set_xlabel(feature)
        ax.set_ylabel(target_col)
        ax.set_title(f'{feature} vs {target_col}')
    
    # Hide empty subplots
    if n_features < n_rows * n_cols:
        for i in range(n_features, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            if n_rows == 1:
                ax = axes[col] if n_features > 1 else axes
            else:
                ax = axes[row, col]
            ax.set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_player_comparison(players_data: List[dict], metrics: List[str], save_path: str = None) -> None:
    """
    Create comparison plots for multiple players.
    
    Args:
        players_data: List of player data dictionaries
        metrics: List of metrics to compare
        save_path: Optional path to save the plot
    """
    if not players_data or not metrics:
        print("Warning: No data provided for comparison")
        return
    
    # Convert to DataFrame for easier plotting
    df_players = pd.DataFrame(players_data)
    
    # Filter metrics that exist in the data
    available_metrics = [m for m in metrics if m in df_players.columns]
    
    if not available_metrics:
        print("Warning: None of the specified metrics found in player data")
        return
    
    n_metrics = len(available_metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
    
    if n_metrics == 1:
        axes = [axes]
    
    for i, metric in enumerate(available_metrics):
        ax = axes[i]
        
        # Bar plot
        player_names = df_players.get('Player', [f'Player {i+1}' for i in range(len(players_data))])
        ax.bar(player_names, df_players[metric], color='skyblue', alpha=0.7)
        ax.set_title(f'Comparison: {metric}')
        ax.set_ylabel(metric)
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_model_comparison_chart(results: dict, save_path: str = None) -> None:
    """
    Create a comparison chart for model performance metrics.
    
    Args:
        results: Dictionary containing model results
        save_path: Optional path to save the plot
    """
    models = []
    mae_scores = []
    mse_scores = []
    r2_scores = []
    
    for model_name, metrics in results.items():
        if isinstance(metrics, dict) and 'mae' in metrics:
            models.append(model_name.replace('_', ' ').title())
            mae_scores.append(metrics['mae'])
            mse_scores.append(metrics['mse'])
            r2_scores.append(metrics['r2'])
    
    if not models:
        print("Warning: No valid model results found")
        return
    
    # Create comparison plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # MAE comparison
    bars1 = axes[0].bar(models, mae_scores, color='lightcoral', alpha=0.7)
    axes[0].set_title('Mean Absolute Error (MAE)')
    axes[0].set_ylabel('MAE')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars1, mae_scores):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mae_scores)*0.01,
                    f'{value:.2f}', ha='center', va='bottom')
    
    # MSE comparison
    bars2 = axes[1].bar(models, mse_scores, color='lightblue', alpha=0.7)
    axes[1].set_title('Mean Squared Error (MSE)')
    axes[1].set_ylabel('MSE')
    axes[1].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars2, mse_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_scores)*0.01,
                    f'{value:.0f}', ha='center', va='bottom')
    
    # R² comparison
    bars3 = axes[2].bar(models, r2_scores, color='lightgreen', alpha=0.7)
    axes[2].set_title('R² Score')
    axes[2].set_ylabel('R²')
    axes[2].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars3, r2_scores):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(r2_scores)*0.01,
                    f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()