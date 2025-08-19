#!/usr/bin/env python3
"""
Titanic Survival Prediction - Main Application

This script provides an easy interface for training models and making predictions
on the Titanic survival dataset.
"""

import argparse
import os
import sys
import pandas as pd
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from train import main as train_main
from predict import main as predict_main
from features import engineer_features, select_model_features


def create_sample_data():
    """Create a sample passenger for testing predictions."""
    sample_data = {
        'PassengerId': [1001, 1002, 1003],
        'Pclass': [1, 3, 2],
        'Name': [
            'Smith, Mr. John',
            'Johnson, Mrs. Mary',
            'Brown, Master. James'
        ],
        'Sex': ['male', 'female', 'male'],
        'Age': [30, 25, 8],
        'SibSp': [0, 1, 2],
        'Parch': [0, 0, 1],
        'Ticket': ['12345', '67890', '11111'],
        'Fare': [50.0, 7.5, 25.0],
        'Cabin': ['A1', '', 'B2'],
        'Embarked': ['S', 'Q', 'C']
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv('sample_passengers.csv', index=False)
    print("Created sample_passengers.csv with 3 example passengers")
    return 'sample_passengers.csv'


def analyze_data():
    """Analyze the Titanic dataset and show basic statistics."""
    try:
        df = pd.read_csv('data/Titanic.csv')
        print("\n=== Titanic Dataset Analysis ===")
        print(f"Total passengers: {len(df)}")
        print(f"Survival rate: {df['Survived'].mean():.2%}")
        print(f"Missing values:")
        for col in df.columns:
            missing = df[col].isnull().sum()
            if missing > 0:
                print(f"  {col}: {missing} ({missing/len(df):.1%})")
        
        print(f"\nSurvival by class:")
        for pclass in sorted(df['Pclass'].unique()):
            class_data = df[df['Pclass'] == pclass]
            survival_rate = class_data['Survived'].mean()
            print(f"  Class {pclass}: {survival_rate:.2%} ({len(class_data)} passengers)")
        
        print(f"\nSurvival by gender:")
        for sex in df['Sex'].unique():
            sex_data = df[df['Sex'] == sex]
            survival_rate = sex_data['Survived'].mean()
            print(f"  {sex.title()}: {survival_rate:.2%} ({len(sex_data)} passengers)")
            
    except FileNotFoundError:
        print("Error: data/Titanic.csv not found!")
        return False
    except Exception as e:
        print(f"Error analyzing data: {e}")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Titanic Survival Prediction - Main Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train                    # Train the model
  python main.py predict sample.csv       # Make predictions
  python main.py analyze                  # Analyze the dataset
  python main.py demo                     # Run demo with sample data
        """
    )
    
    parser.add_argument('action', choices=['train', 'predict', 'analyze', 'demo'],
                       help='Action to perform')
    parser.add_argument('input_file', nargs='?', 
                       help='Input CSV file for prediction (required for predict action)')
    parser.add_argument('--output', '-o', default='predictions.csv',
                       help='Output file for predictions (default: predictions.csv)')
    parser.add_argument('--model', '-m', default='models/model_titanic.pkl',
                       help='Model file path (default: models/model_titanic.pkl)')
    
    args = parser.parse_args()
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    if args.action == 'analyze':
        analyze_data()
        
    elif args.action == 'train':
        print("Training Titanic survival prediction model...")
        # Create a mock args object for train.py
        class TrainArgs:
            def __init__(self):
                self.input_csv = "data/Titanic.csv"
                self.output_model = "models/model_titanic.pkl"
                self.test_size = 0.2
        
        train_args = TrainArgs()
        train_main(train_args)
        print("\nTraining completed! Model saved to models/model_titanic.pkl")
        
    elif args.action == 'predict':
        if not args.input_file:
            print("Error: Input file is required for prediction!")
            print("Usage: python main.py predict <input_file.csv>")
            return
        
        if not os.path.exists(args.model):
            print(f"Error: Model file {args.model} not found!")
            print("Please train the model first: python main.py train")
            return
        
        if not os.path.exists(args.input_file):
            print(f"Error: Input file {args.input_file} not found!")
            return
        
        print(f"Making predictions on {args.input_file}...")
        # Create a mock args object for predict.py
        class PredictArgs:
            def __init__(self):
                self.model_path = args.model
                self.input_csv = args.input_file
                self.output_csv = args.output
                self.threshold = 0.5
        
        predict_args = PredictArgs()
        predict_main(predict_args)
        print(f"\nPredictions saved to {args.output}")
        
    elif args.action == 'demo':
        print("Running Titanic survival prediction demo...")
        
        # First train the model if it doesn't exist
        if not os.path.exists('models/model_titanic.pkl'):
            print("Training model first...")
            class TrainArgs:
                def __init__(self):
                    self.input_csv = "data/Titanic.csv"
                    self.output_model = "models/model_titanic.pkl"
                    self.test_size = 0.2
            
            train_args = TrainArgs()
            train_main(train_args)
        
        # Create sample data
        sample_file = create_sample_data()
        
        # Make predictions
        print("\nMaking predictions on sample data...")
        class PredictArgs:
            def __init__(self):
                self.model_path = "models/model_titanic.pkl"
                self.input_csv = sample_file
                self.output_csv = "demo_predictions.csv"
                self.threshold = 0.5
        
        predict_args = PredictArgs()
        predict_main(predict_args)
        
        # Show results
        print("\n=== Demo Results ===")
        results = pd.read_csv("demo_predictions.csv")
        for _, row in results.iterrows():
            name = row['Name']
            prob = row['Survival_Prob']
            pred = row['Survival_Pred']
            status = "SURVIVED" if pred == 1 else "DIED"
            print(f"{name}: {prob:.1%} chance of survival → {status}")
        
        print(f"\nFull results saved to demo_predictions.csv")


if __name__ == "__main__":
    main()
