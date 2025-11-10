#!/usr/bin/env python3
"""
Cricket Runs Prediction - Prediction Script

This script uses trained models to predict runs for cricket players.

Usage:
    python predict.py [OPTIONS]

Examples:
    python predict.py --interactive                   # Interactive mode
    python predict.py --player "Virat Kohli"         # Predict for sample player
    python predict.py --player-file player_data.json # Load player data from file
    python predict.py --sample ravindra_jadeja       # Use built-in sample data
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.model_training import CricketPredictor
from src.data_preprocessing import prepare_player_data_for_prediction
from src.utils import (setup_logging, validate_player_data, 
                      format_prediction_output, get_sample_player_data)
from src.config import get_config


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict cricket runs using trained models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    %(prog)s --interactive                      # Interactive input mode
    %(prog)s --player "Virat Kohli"            # Quick prediction
    %(prog)s --player-file data.json           # Load from JSON file
    %(prog)s --sample ravindra_jadeja          # Use sample data
    %(prog)s --model-type random_forest        # Use specific model
        """
    )
    
    parser.add_argument(
        '--models-dir',
        type=str,
        default='models',
        help='Directory containing trained models (default: models)'
    )
    
    parser.add_argument(
        '--player',
        type=str,
        help='Player name for prediction (requires manual input of stats)'
    )
    
    parser.add_argument(
        '--player-file',
        type=str,
        help='JSON file containing player statistics'
    )
    
    parser.add_argument(
        '--sample',
        type=str,
        choices=['ravindra_jadeja', 'rinku_singh'],
        help='Use built-in sample player data'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Interactive mode for entering player statistics'
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['linear', 'random_forest', 'both'],
        default='both',
        help='Which model to use for prediction (default: both)'
    )
    
    parser.add_argument(
        '--output-file',
        type=str,
        help='Save prediction results to file'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        choices=['text', 'json'],
        default='text',
        help='Output format (default: text)'
    )
    
    return parser.parse_args()


def get_player_input_interactive() -> Dict[str, Any]:
    """Get player statistics through interactive input."""
    print("\n🏏 Enter Player Statistics")
    print("-" * 30)
    
    player_data = {}
    
    # Required fields with prompts
    fields = [
        ('Player', 'Player Name', str),
        ('Mat', 'Matches Played', int),
        ('Inns', 'Innings Batted', int),
        ('NO', 'Not Out', int),
        ('HS', 'Highest Score', float),
        ('Ave', 'Batting Average', float),
        ('BF', 'Balls Faced', int),
        ('SR', 'Strike Rate', float),
        ('100', 'Centuries', int),
        ('50', 'Half Centuries', int),
        ('0', 'Ducks', int),
        ('4s', 'Fours Hit', int),
        ('6s', 'Sixes Hit', int),
        ('out', 'Out (1) or Not Out (0)', int)
    ]
    
    for field, prompt, field_type in fields:
        while True:
            try:
                value = input(f"{prompt}: ")
                if field_type == str:
                    player_data[field] = value
                else:
                    player_data[field] = field_type(value)
                break
            except ValueError:
                print(f"Invalid input. Please enter a valid {field_type.__name__}.")
    
    return player_data


def load_player_from_file(file_path: str) -> Optional[Dict[str, Any]]:
    """Load player data from JSON file."""
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading player data from {file_path}: {e}")
        return None


def create_sample_player_data(player_name: str) -> Dict[str, Any]:
    """Create sample player data for demonstration."""
    print(f"\n📝 Creating sample data for {player_name}...")
    print("Please enter the following statistics:")
    
    sample_data = {
        'Player': player_name,
        'Mat': int(input("Matches Played: ") or "50"),
        'Inns': int(input("Innings Batted: ") or "45"),
        'NO': int(input("Not Out: ") or "5"),
        'HS': float(input("Highest Score: ") or "100.0"),
        'Ave': float(input("Batting Average: ") or "35.0"),
        'BF': int(input("Balls Faced: ") or "0"),
        'SR': float(input("Strike Rate: ") or "85.0"),
        '100': int(input("Centuries: ") or "1"),
        '50': int(input("Half Centuries: ") or "5"),
        '0': int(input("Ducks: ") or "2"),
        '4s': int(input("Fours Hit: ") or "200"),
        '6s': int(input("Sixes Hit: ") or "20"),
        'out': int(input("Out (1) or Not Out (0): ") or "0")
    }
    
    return sample_data


def save_results(results: Dict[str, Any], file_path: str) -> None:
    """Save prediction results to file."""
    try:
        with open(file_path, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"💾 Results saved to: {file_path}")
    except Exception as e:
        print(f"Error saving results: {e}")


def main():
    """Main prediction function."""
    args = parse_arguments()
    
    # Setup logging
    logger = setup_logging()
    
    if not args.quiet:
        print("🏏 Cricket Runs Prediction")
        print("=" * 30)
    
    try:
        # Load trained models
        if not args.quiet:
            print(f"📂 Loading models from: {args.models_dir}")
        
        predictor = CricketPredictor()
        predictor.load_models(args.models_dir)
        
        if not predictor.is_trained:
            print("❌ Error: No trained models found. Please run main.py first.")
            return 1
        
        if not args.quiet:
            print("✅ Models loaded successfully")
        
        # Get player data
        player_data = None
        
        if args.sample:
            if not args.quiet:
                print(f"📊 Using sample data for: {args.sample}")
            player_data = get_sample_player_data(args.sample)
            
        elif args.player_file:
            if not args.quiet:
                print(f"📁 Loading player data from: {args.player_file}")
            player_data = load_player_from_file(args.player_file)
            
        elif args.player:
            player_data = create_sample_player_data(args.player)
            
        elif args.interactive:
            player_data = get_player_input_interactive()
            
        else:
            print("❌ Error: No player data provided. Use --interactive, --sample, --player, or --player-file")
            return 1
        
        if not player_data:
            print("❌ Error: Failed to load player data")
            return 1
        
        # Validate player data
        if not validate_player_data(player_data):
            print("❌ Error: Invalid player data")
            return 1
        
        if not args.quiet:
            print(f"✅ Player data validated for: {player_data.get('Player', 'Unknown Player')}")
        
        # Prepare data for prediction
        feature_columns = predictor.feature_columns
        prepared_data = prepare_player_data_for_prediction(player_data, feature_columns)
        
        # Make prediction
        if not args.quiet:
            print("🔮 Making predictions...")
        
        predictions = predictor.predict(prepared_data, model_type=args.model_type)
        
        # Format and display results
        player_name = player_data.get('Player', 'Unknown Player')
        
        if args.format == 'json':
            results = {
                'player': player_name,
                'input_data': player_data,
                'predictions': predictions,
                'model_type': args.model_type
            }
            
            print(json.dumps(results, indent=4))
            
        else:
            # Text format
            output = format_prediction_output(predictions, player_name)
            print(output)
            
            # Show input data summary
            if not args.quiet:
                print(f"\n📊 Input Statistics Summary:")
                print(f"  • Matches: {player_data.get('Mat', 'N/A')}")
                print(f"  • Innings: {player_data.get('Inns', 'N/A')}")
                print(f"  • Average: {player_data.get('Ave', 'N/A')}")
                print(f"  • Strike Rate: {player_data.get('SR', 'N/A')}")
                print(f"  • Highest Score: {player_data.get('HS', 'N/A')}")
        
        # Save results if requested
        if args.output_file:
            results = {
                'player': player_name,
                'input_data': player_data,
                'predictions': predictions,
                'model_type': args.model_type
            }
            save_results(results, args.output_file)
        
        return 0
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        if not args.quiet:
            print(f"❌ Error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)