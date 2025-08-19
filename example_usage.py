#!/usr/bin/env python3
"""
Example Usage of Titanic Survival Prediction Model

This script demonstrates how to use the trained model programmatically
for making predictions on new passenger data.
"""

import pandas as pd
import joblib
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from features import engineer_features, select_model_features


def predict_survival(passenger_data, model_path="models/model_titanic.pkl"):
    """
    Predict survival probability for a single passenger or list of passengers.
    
    Args:
        passenger_data (dict or list): Passenger information
        model_path (str): Path to the trained model
    
    Returns:
        dict: Prediction results with survival probability and prediction
    """
    try:
        # Load the trained model
        model = joblib.load(model_path)
        
        # Convert to DataFrame if it's a single passenger
        if isinstance(passenger_data, dict):
            df = pd.DataFrame([passenger_data])
        else:
            df = pd.DataFrame(passenger_data)
        
        # Engineer features
        df_feat = engineer_features(df)
        X = select_model_features(df_feat)
        
        # Make prediction
        survival_prob = model.predict_proba(X)[:, 1]
        survival_pred = (survival_prob >= 0.5).astype(int)
        
        # Prepare results
        results = []
        for i, (prob, pred) in enumerate(zip(survival_prob, survival_pred)):
            result = {
                'PassengerId': df.iloc[i].get('PassengerId', f'Passenger_{i+1}'),
                'Name': df.iloc[i].get('Name', 'Unknown'),
                'Survival_Probability': prob,
                'Survival_Prediction': pred,
                'Survival_Status': 'SURVIVED' if pred == 1 else 'DIED'
            }
            results.append(result)
        
        return results[0] if isinstance(passenger_data, dict) else results
        
    except FileNotFoundError:
        print(f"Error: Model file {model_path} not found!")
        print("Please train the model first: python main.py train")
        return None
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None


def main():
    """Example usage of the Titanic survival prediction model."""
    
    print("=== Titanic Survival Prediction - Example Usage ===\n")
    
    # Example 1: Single passenger prediction
    print("Example 1: Single Passenger Prediction")
    print("-" * 40)
    
    passenger = {
        'PassengerId': 1001,
        'Pclass': 1,
        'Name': 'Smith, Mr. John',
        'Sex': 'male',
        'Age': 30,
        'SibSp': 0,
        'Parch': 0,
        'Ticket': '12345',
        'Fare': 50.0,
        'Cabin': 'A1',
        'Embarked': 'S'
    }
    
    result = predict_survival(passenger)
    if result:
        print(f"Passenger: {result['Name']}")
        print(f"Survival Probability: {result['Survival_Probability']:.1%}")
        print(f"Prediction: {result['Survival_Status']}")
    
    print("\n" + "="*50 + "\n")
    
    # Example 2: Multiple passengers prediction
    print("Example 2: Multiple Passengers Prediction")
    print("-" * 40)
    
    passengers = [
        {
            'PassengerId': 1002,
            'Pclass': 3,
            'Name': 'Johnson, Mrs. Mary',
            'Sex': 'female',
            'Age': 25,
            'SibSp': 1,
            'Parch': 0,
            'Ticket': '67890',
            'Fare': 7.5,
            'Cabin': '',
            'Embarked': 'Q'
        },
        {
            'PassengerId': 1003,
            'Pclass': 2,
            'Name': 'Brown, Master. James',
            'Sex': 'male',
            'Age': 8,
            'SibSp': 2,
            'Parch': 1,
            'Ticket': '11111',
            'Fare': 25.0,
            'Cabin': 'B2',
            'Embarked': 'C'
        },
        {
            'PassengerId': 1004,
            'Pclass': 1,
            'Name': 'Wilson, Miss. Sarah',
            'Sex': 'female',
            'Age': 22,
            'SibSp': 0,
            'Parch': 0,
            'Ticket': '22222',
            'Fare': 100.0,
            'Cabin': 'C1',
            'Embarked': 'S'
        }
    ]
    
    results = predict_survival(passengers)
    if results:
        for result in results:
            print(f"{result['Name']}: {result['Survival_Probability']:.1%} chance → {result['Survival_Status']}")
    
    print("\n" + "="*50 + "\n")
    
    # Example 3: Batch prediction from CSV
    print("Example 3: Batch Prediction from CSV")
    print("-" * 40)
    
    # Create a sample CSV file
    sample_data = {
        'PassengerId': [2001, 2002, 2003],
        'Pclass': [1, 2, 3],
        'Name': ['Davis, Mr. Robert', 'Miller, Mrs. Jane', 'Taylor, Master. Tom'],
        'Sex': ['male', 'female', 'male'],
        'Age': [45, 35, 5],
        'SibSp': [1, 0, 3],
        'Parch': [2, 0, 1],
        'Ticket': ['33333', '44444', '55555'],
        'Fare': [75.0, 30.0, 15.0],
        'Cabin': ['D1', 'E2', ''],
        'Embarked': ['S', 'C', 'Q']
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv('batch_example.csv', index=False)
    print("Created batch_example.csv with 3 passengers")
    
    # Load and predict
    try:
        model = joblib.load("models/model_titanic.pkl")
        df_feat = engineer_features(df)
        X = select_model_features(df_feat)
        
        survival_probs = model.predict_proba(X)[:, 1]
        survival_preds = (survival_probs >= 0.5).astype(int)
        
        print("\nBatch Prediction Results:")
        for i, (name, prob, pred) in enumerate(zip(df['Name'], survival_probs, survival_preds)):
            status = "SURVIVED" if pred == 1 else "DIED"
            print(f"{name}: {prob:.1%} chance → {status}")
            
    except FileNotFoundError:
        print("Model not found. Please train first: python main.py train")
    
    print("\n" + "="*50 + "\n")
    
    # Example 4: Feature importance (if using Random Forest)
    print("Example 4: Feature Importance Analysis")
    print("-" * 40)
    
    try:
        model = joblib.load("models/model_titanic.pkl")
        
        # Check if it's a Random Forest model
        if hasattr(model, 'named_steps') and hasattr(model.named_steps['model'], 'feature_importances_'):
            # Get feature names from the preprocessor
            preprocessor = model.named_steps['preprocess']
            
            # Get feature names after one-hot encoding
            feature_names = []
            for name, trans, cols in preprocessor.transformers_:
                if name == 'cat':
                    # Get feature names from one-hot encoder
                    cat_features = trans.named_steps['onehot'].get_feature_names_out(cols)
                    feature_names.extend(cat_features)
                else:
                    feature_names.extend(cols)
            
            # Get feature importances
            importances = model.named_steps['model'].feature_importances_
            
            # Create feature importance DataFrame
            feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            print("Top 10 Most Important Features:")
            for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
                print(f"{i+1:2d}. {row['Feature']:<20} {row['Importance']:.3f}")
        else:
            print("Feature importance not available for this model type.")
            
    except FileNotFoundError:
        print("Model not found. Please train first: python main.py train")
    except Exception as e:
        print(f"Error analyzing feature importance: {e}")


if __name__ == "__main__":
    main()
