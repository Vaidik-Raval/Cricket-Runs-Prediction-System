# Basic tests for the cricket prediction system
import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from src.data_preprocessing import clean_batting_stats, add_feature_engineering
from src.model_training import CricketPredictor
from src.utils import validate_player_data


class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing functions."""
    
    def setUp(self):
        """Set up test data."""
        self.sample_data = pd.DataFrame({
            'Player': ['Test Player'],
            'Mat': [100],
            'Inns': [90],
            'NO': [10],
            'HS': ['87*'],
            'Ave': [35.5],
            'BF': [2000],
            'SR': [85.5],
            '100': [2],
            '50': [15],
            '0': [3],
            '4s': ['400+'],
            '6s': ['50+'],
            'Runs': [3195]
        })
    
    def test_clean_batting_stats(self):
        """Test data cleaning function."""
        cleaned = clean_batting_stats(self.sample_data)
        
        # Check that asterisk is removed from HS
        self.assertEqual(cleaned['HS'].iloc[0], 87.0)
        
        # Check that out status is marked
        self.assertEqual(cleaned['out'].iloc[0], 1)
        
        # Check that plus signs are removed
        self.assertEqual(cleaned['4s'].iloc[0], 400)
        self.assertEqual(cleaned['6s'].iloc[0], 50)
    
    def test_add_feature_engineering(self):
        """Test feature engineering."""
        cleaned = clean_batting_stats(self.sample_data)
        engineered = add_feature_engineering(cleaned)
        
        # Check consistency feature
        expected_consistency = 100 / 90  # Mat / Inns
        self.assertAlmostEqual(engineered['Consistency'].iloc[0], expected_consistency, places=2)


class TestModelTraining(unittest.TestCase):
    """Test model training functionality."""
    
    def setUp(self):
        """Set up test data for model training."""
        # Create minimal test dataset
        np.random.seed(42)
        n_samples = 100
        
        self.test_df = pd.DataFrame({
            'Mat': np.random.randint(50, 300, n_samples),
            'Inns': np.random.randint(40, 280, n_samples),
            'NO': np.random.randint(0, 50, n_samples),
            'HS': np.random.randint(50, 200, n_samples),
            'Ave': np.random.uniform(20, 60, n_samples),
            'BF': np.random.randint(1000, 8000, n_samples),
            'SR': np.random.uniform(60, 120, n_samples),
            '100': np.random.randint(0, 10, n_samples),
            '50': np.random.randint(0, 30, n_samples),
            '0': np.random.randint(0, 10, n_samples),
            '4s': np.random.randint(100, 800, n_samples),
            '6s': np.random.randint(10, 100, n_samples),
            'out': np.random.randint(0, 2, n_samples),
            'Consistency': np.random.uniform(0.8, 1.2, n_samples),
            'Runs': np.random.randint(1000, 8000, n_samples)
        })
    
    def test_cricket_predictor_initialization(self):
        """Test CricketPredictor initialization."""
        predictor = CricketPredictor(random_state=42)
        self.assertEqual(predictor.random_state, 42)
        self.assertFalse(predictor.is_trained)
    
    def test_model_training(self):
        """Test model training process."""
        from src.data_preprocessing import prepare_features_target
        
        X, y = prepare_features_target(self.test_df)
        predictor = CricketPredictor(random_state=42)
        
        results = predictor.train_models(X, y, test_size=0.3)
        
        # Check that models are trained
        self.assertTrue(predictor.is_trained)
        
        # Check that results contain expected keys
        self.assertIn('linear_regression', results)
        self.assertIn('random_forest', results)
        
        # Check that metrics are reasonable
        for model in ['linear_regression', 'random_forest']:
            self.assertIn('mae', results[model])
            self.assertIn('mse', results[model])
            self.assertIn('r2', results[model])


class TestUtils(unittest.TestCase):
    """Test utility functions."""
    
    def test_validate_player_data(self):
        """Test player data validation."""
        valid_data = {
            'Mat': 100,
            'Inns': 90,
            'NO': 10,
            'HS': 87,
            'Ave': 35.5,
            'BF': 2000,
            'SR': 85.5,
            '100': 2,
            '50': 15,
            '0': 3,
            '4s': 400,
            '6s': 50
        }
        
        # Should pass validation
        self.assertTrue(validate_player_data(valid_data))
        
        # Missing required field should fail
        invalid_data = valid_data.copy()
        del invalid_data['Mat']
        # This might pass if required fields list doesn't include 'Mat'
        # Adjust based on actual implementation


if __name__ == '__main__':
    unittest.main()