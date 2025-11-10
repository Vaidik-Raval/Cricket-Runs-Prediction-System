"""
Cricket Data Preprocessing Module

This module contains functions for cleaning and preprocessing cricket batting statistics data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


def clean_batting_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean batting statistics data by:
    - Removing '*' from HS (Highest Score) field and marking 'out' status
    - Removing '+' from 4s and 6s fields
    - Handling missing values
    
    Args:
        df: Raw batting statistics DataFrame
        
    Returns:
        Cleaned DataFrame with additional 'out' column
    """
    df_clean = df.copy()
    
    # Initialize 'out' column
    df_clean['out'] = False
    
    # Clean HS field and determine out status
    if 'HS' in df_clean.columns:
        df_clean['HS'] = df_clean['HS'].astype(str)
        df_clean['out'] = df_clean['HS'].str.contains('*', na=False)
        df_clean['HS'] = df_clean['HS'].str.replace('*', '', regex=False)
        df_clean['HS'] = pd.to_numeric(df_clean['HS'], errors='coerce')
    
    # Clean 4s and 6s fields
    for col in ['4s', '6s']:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.replace('+', '', regex=False)
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    # Convert 'out' boolean to integer (0/1)
    df_clean['out'] = df_clean['out'].astype(int)
    
    # Fill missing values with 0
    df_clean = df_clean.fillna(0)
    
    return df_clean


def add_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to the batting statistics DataFrame.
    
    Args:
        df: Cleaned batting statistics DataFrame
        
    Returns:
        DataFrame with additional engineered features
    """
    df_engineered = df.copy()
    
    # Add Consistency feature (Matches/Innings ratio)
    if 'Mat' in df_engineered.columns and 'Inns' in df_engineered.columns:
        df_engineered['Consistency'] = df_engineered['Mat'] / df_engineered['Inns'].replace(0, 1)
        df_engineered['Consistency'] = df_engineered['Consistency'].fillna(0)
    
    return df_engineered


def prepare_features_target(df: pd.DataFrame, target_col: str = 'Runs', 
                          drop_cols: list = None) -> tuple:
    """
    Prepare features and target variable for machine learning.
    
    Args:
        df: Processed DataFrame
        target_col: Name of target column
        drop_cols: List of columns to drop from features
        
    Returns:
        Tuple of (X_features, y_target)
    """
    if drop_cols is None:
        drop_cols = ['Player', 'Span', 'Unnamed: 0']
    
    # Remove specified columns if they exist
    features_df = df.copy()
    existing_drop_cols = [col for col in drop_cols if col in features_df.columns]
    if existing_drop_cols:
        features_df = features_df.drop(columns=existing_drop_cols)
    
    # Separate features and target
    if target_col in features_df.columns:
        X = features_df.drop(columns=[target_col])
        y = features_df[target_col]
    else:
        X = features_df
        y = None
    
    return X, y


def prepare_player_data_for_prediction(player_data: Dict[str, Any], feature_columns: list) -> np.ndarray:
    """
    Prepare new player data for prediction by ensuring feature order and engineering.
    
    Args:
        player_data: Dictionary containing player statistics
        feature_columns: List of feature column names in correct order
        
    Returns:
        numpy array ready for model prediction
    """
    # Calculate consistency feature if not present
    if 'Consistency' not in player_data:
        consistency = player_data.get("Mat", 0) / player_data.get("Inns", 1) if player_data.get("Inns", 0) != 0 else 0
        player_data['Consistency'] = consistency
    
    # Extract features in correct order
    feature_values = []
    for col in feature_columns:
        if col in player_data:
            feature_values.append(player_data[col])
        else:
            feature_values.append(0)  # Default value for missing features
    
    return np.array([feature_values])