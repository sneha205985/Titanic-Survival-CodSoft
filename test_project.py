#!/usr/bin/env python3
"""
Test script for Titanic Survival Prediction Project

This script validates that all components of the project work correctly.
"""

import os
import sys
import pandas as pd
import joblib
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from features import engineer_features, select_model_features


def test_data_loading():
    """Test that the Titanic dataset can be loaded correctly."""
    print("Testing data loading...")
    
    try:
        df = pd.read_csv('data/Titanic.csv')
        print(f"✓ Dataset loaded successfully: {len(df)} passengers")
        
        # Check required columns
        required_cols = ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 
                        'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"✗ Missing required columns: {missing_cols}")
            return False
        else:
            print("✓ All required columns present")
        
        # Check data quality
        print(f"✓ Survival rate: {df['Survived'].mean():.2%}")
        print(f"✓ Missing values: {df.isnull().sum().sum()} total")
        
        return True
        
    except FileNotFoundError:
        print("✗ data/Titanic.csv not found!")
        return False
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False


def test_feature_engineering():
    """Test that feature engineering works correctly."""
    print("\nTesting feature engineering...")
    
    try:
        # Load sample data
        df = pd.read_csv('data/Titanic.csv').head(10)
        
        # Test feature engineering
        df_feat = engineer_features(df)
        print("✓ Feature engineering completed")
        
        # Test feature selection
        X = select_model_features(df_feat)
        print(f"✓ Feature selection completed: {X.shape[1]} features")
        
        # Check that all expected features are present
        expected_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                           'Embarked', 'FamilySize', 'IsAlone', 'Title', 'Deck', 'TicketPrefix']
        
        missing_features = [feat for feat in expected_features if feat not in X.columns]
        if missing_features:
            print(f"✗ Missing engineered features: {missing_features}")
            return False
        else:
            print("✓ All expected features present")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in feature engineering: {e}")
        return False


def test_model_training():
    """Test that model training works correctly."""
    print("\nTesting model training...")
    
    try:
        # Import training function
        from train import main as train_main
        
        # Create test arguments
        class TestArgs:
            def __init__(self):
                self.input_csv = "data/Titanic.csv"
                self.output_model = "models/test_model.pkl"
                self.test_size = 0.2
        
        # Train model
        train_main(TestArgs())
        
        # Check if model was saved
        if os.path.exists("models/test_model.pkl"):
            print("✓ Model training completed successfully")
            
            # Test model loading
            model = joblib.load("models/test_model.pkl")
            print("✓ Model loaded successfully")
            
            # Clean up test model
            os.remove("models/test_model.pkl")
            print("✓ Test model cleaned up")
            
            return True
        else:
            print("✗ Model file not created")
            return False
            
    except Exception as e:
        print(f"✗ Error in model training: {e}")
        return False


def test_prediction():
    """Test that prediction works correctly."""
    print("\nTesting prediction...")
    
    try:
        # First train a model
        from train import main as train_main
        
        class TrainArgs:
            def __init__(self):
                self.input_csv = "data/Titanic.csv"
                self.output_model = "models/test_model.pkl"
                self.test_size = 0.2
        
        train_main(TrainArgs())
        
        # Create test data
        test_data = {
            'PassengerId': [9999],
            'Pclass': [1],
            'Name': ['Test, Mr. John'],
            'Sex': ['male'],
            'Age': [30],
            'SibSp': [0],
            'Parch': [0],
            'Ticket': ['TEST123'],
            'Fare': [50.0],
            'Cabin': ['A1'],
            'Embarked': ['S']
        }
        
        df_test = pd.DataFrame(test_data)
        df_test.to_csv('test_passenger.csv', index=False)
        
        # Test prediction
        from predict import main as predict_main
        
        class PredictArgs:
            def __init__(self):
                self.model_path = "models/test_model.pkl"
                self.input_csv = "test_passenger.csv"
                self.output_csv = "test_predictions.csv"
                self.threshold = 0.5
        
        predict_main(PredictArgs())
        
        # Check predictions
        if os.path.exists("test_predictions.csv"):
            pred_df = pd.read_csv("test_predictions.csv")
            if 'Survival_Prob' in pred_df.columns and 'Survival_Pred' in pred_df.columns:
                print("✓ Prediction completed successfully")
                print(f"✓ Survival probability: {pred_df['Survival_Prob'].iloc[0]:.3f}")
                print(f"✓ Prediction: {pred_df['Survival_Pred'].iloc[0]}")
                
                # Clean up test files
                os.remove("models/test_model.pkl")
                os.remove("test_passenger.csv")
                os.remove("test_predictions.csv")
                print("✓ Test files cleaned up")
                
                return True
            else:
                print("✗ Prediction columns missing")
                return False
        else:
            print("✗ Prediction file not created")
            return False
            
    except Exception as e:
        print(f"✗ Error in prediction: {e}")
        return False


def main():
    """Run all tests."""
    print("=== Titanic Survival Prediction Project - Test Suite ===\n")
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Feature Engineering", test_feature_engineering),
        ("Model Training", test_model_training),
        ("Prediction", test_prediction)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running {test_name} test...")
        if test_func():
            passed += 1
        print()
    
    print("=== Test Results ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The project is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
