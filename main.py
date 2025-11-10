#!/usr/bin/env python3
"""
Cricket Runs Prediction - Main Training Script

This script trains machine learning models for cricket runs prediction using
historical batting statistics.

Usage:
    python main.py [OPTIONS]

Examples:
    python main.py                                    # Basic training
    python main.py --data-file data/custom_data.csv  # Custom data file
    python main.py --optimize                        # With hyperparameter optimization
    python main.py --visualize --save-plots          # Generate and save visualizations
"""

import argparse
import sys
import os
from pathlib import Path

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.data_preprocessing import clean_batting_stats, add_feature_engineering, prepare_features_target
from src.model_training import CricketPredictor, plot_model_performance, plot_feature_importance
from src.visualization import (plot_batting_statistics_overview, plot_runs_distribution, 
                              plot_feature_relationships, create_model_comparison_chart)
from src.utils import (setup_logging, load_data, validate_dataframe, 
                      print_model_comparison, create_project_summary)
from src.config import get_config


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train cricket runs prediction models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    %(prog)s                                      # Basic training
    %(prog)s --data-file data/custom.csv         # Custom data
    %(prog)s --optimize                          # Optimize hyperparameters
    %(prog)s --visualize --save-plots            # Generate plots
    %(prog)s --no-save                           # Don't save models
        """
    )
    
    parser.add_argument(
        '--data-file',
        type=str,
        default='data/updated_odb.csv',
        help='Path to the batting statistics CSV file (default: data/updated_odb.csv)'
    )
    
    parser.add_argument(
        '--models-dir',
        type=str,
        default='models',
        help='Directory to save trained models (default: models)'
    )
    
    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Perform hyperparameter optimization (slower but potentially better results)'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate data and model visualization plots'
    )
    
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save visualization plots to disk'
    )
    
    parser.add_argument(
        '--plots-dir',
        type=str,
        default='plots',
        help='Directory to save plots (default: plots)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help="Don't save trained models to disk"
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Proportion of data to use for testing (default: 0.2)'
    )
    
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random state for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    parser.add_argument(
        '--summary',
        action='store_true',
        help='Print project summary and exit'
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_arguments()
    
    # Print project summary if requested
    if args.summary:
        print(create_project_summary())
        return
    
    # Setup logging
    logger = setup_logging()
    
    if not args.quiet:
        print("🏏 Cricket Runs Prediction - Model Training")
        print("=" * 50)
    
    try:
        # Load and validate data
        if not args.quiet:
            print(f"📊 Loading data from: {args.data_file}")
        
        df = load_data(args.data_file, validate=True)
        if df is None:
            logger.error(f"Failed to load data from {args.data_file}")
            return 1
        
        if not args.quiet:
            print(f"✅ Data loaded successfully. Shape: {df.shape}")
        
        # Data preprocessing
        if not args.quiet:
            print("🔧 Preprocessing data...")
        
        # Check if data is already cleaned
        if 'out' not in df.columns:
            df_clean = clean_batting_stats(df)
        else:
            df_clean = df.copy()
        
        # Add feature engineering
        df_features = add_feature_engineering(df_clean)
        
        # Prepare features and target
        X, y = prepare_features_target(df_features)
        
        if X is None or y is None:
            logger.error("Failed to prepare features and target variable")
            return 1
        
        if not args.quiet:
            print(f"✅ Features prepared. Shape: {X.shape}")
            print(f"📈 Target variable: {len(y)} samples")
        
        # Visualizations (before training)
        if args.visualize:
            if not args.quiet:
                print("📊 Generating data visualizations...")
            
            plots_dir = Path(args.plots_dir)
            if args.save_plots:
                plots_dir.mkdir(exist_ok=True)
            
            # Data overview plots
            save_path = plots_dir / 'data_overview.png' if args.save_plots else None
            plot_batting_statistics_overview(df_features, save_path=save_path)
            
            # Target distribution
            save_path = plots_dir / 'runs_distribution.png' if args.save_plots else None
            plot_runs_distribution(df_features, save_path=save_path)
            
            # Feature relationships
            key_features = ['Mat', 'Ave', 'SR', 'HS', '4s', '6s']
            save_path = plots_dir / 'feature_relationships.png' if args.save_plots else None
            plot_feature_relationships(df_features, key_features, save_path=save_path)
        
        # Initialize predictor
        predictor = CricketPredictor(random_state=args.random_state)
        
        # Train models
        if not args.quiet:
            print("🚀 Training machine learning models...")
        
        results = predictor.train_models(X, y, test_size=args.test_size)
        
        # Print model comparison
        if not args.quiet:
            print_model_comparison(results)
        
        # Model visualizations
        if args.visualize:
            if not args.quiet:
                print("📈 Generating model performance visualizations...")
            
            # Model performance plots
            save_path = plots_dir / 'model_performance.png' if args.save_plots else None
            plot_model_performance(results, save_path=save_path)
            
            # Feature importance
            save_path = plots_dir / 'feature_importance.png' if args.save_plots else None
            plot_feature_importance(predictor.random_forest, predictor.feature_columns, save_path=save_path)
            
            # Model comparison chart
            model_results = {k: v for k, v in results.items() if k != 'test_data'}
            save_path = plots_dir / 'model_comparison.png' if args.save_plots else None
            create_model_comparison_chart(model_results, save_path=save_path)
        
        # Save models
        if not args.no_save:
            if not args.quiet:
                print(f"💾 Saving models to: {args.models_dir}")
            
            predictor.save_models(args.models_dir)
            
            # Save model metadata
            from src.utils import save_model_metadata
            metadata = {
                'training_data_shape': df_features.shape,
                'test_size': args.test_size,
                'random_state': args.random_state,
                'features': predictor.feature_columns,
                'results': {k: v for k, v in results.items() if k != 'test_data'}
            }
            
            model_path = os.path.join(args.models_dir, 'random_forest_model.pkl')
            save_model_metadata(model_path, metadata)
        
        # Hyperparameter optimization (if requested)
        if args.optimize:
            if not args.quiet:
                print("🎯 Performing hyperparameter optimization...")
            
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=args.test_size, random_state=args.random_state
            )
            
            optimized_model = predictor.optimize_random_forest(X_train, y_train)
            
            # Evaluate optimized model
            y_pred_optimized = optimized_model.predict(X_test)
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            
            mae_opt = mean_absolute_error(y_test, y_pred_optimized)
            mse_opt = mean_squared_error(y_test, y_pred_optimized)
            r2_opt = r2_score(y_test, y_pred_optimized)
            
            print(f"\n🎯 Optimized Random Forest Results:")
            print(f"  • MAE: {mae_opt:.4f}")
            print(f"  • MSE: {mse_opt:.2f}")
            print(f"  • R²:  {r2_opt:.4f}")
            
            # Save optimized model if better
            if mse_opt < results['random_forest']['mse']:
                if not args.quiet:
                    print("✅ Optimized model performs better - saving...")
                
                import joblib
                optimized_model_path = os.path.join(args.models_dir, 'optimized_random_forest_model.pkl')
                joblib.dump(optimized_model, optimized_model_path)
        
        if not args.quiet:
            print("\n🎉 Training completed successfully!")
            print(f"📁 Models saved in: {args.models_dir}")
            if args.visualize and args.save_plots:
                print(f"📊 Plots saved in: {args.plots_dir}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        if not args.quiet:
            print(f"❌ Error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)