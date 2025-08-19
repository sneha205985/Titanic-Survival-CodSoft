# Titanic Survival Prediction Model

A machine learning project that predicts whether a passenger on the Titanic survived or not based on various features like age, gender, ticket class, fare, cabin, and family information.

## Project Overview

This project implements a complete machine learning pipeline for the classic Titanic survival prediction problem. It includes:

- **Feature Engineering**: Creating meaningful features from raw passenger data
- **Model Training**: Training multiple models (Logistic Regression and Random Forest)
- **Model Evaluation**: Cross-validation and performance metrics
- **Prediction Pipeline**: Making predictions on new data

## Features Used

The model uses the following features:
- **Basic Features**: Passenger class, sex, age, number of siblings/spouses, number of parents/children, fare, port of embarkation
- **Engineered Features**: 
  - Family size (siblings + parents + 1)
  - Is alone (boolean)
  - Title (extracted from name)
  - Deck (extracted from cabin)
  - Ticket prefix (extracted from ticket number)

## Project Structure

```
titanic-survival/
├── data/
│   └── Titanic.csv          # Training dataset
├── models/                  # Trained models directory
├── src/
│   ├── features.py         # Feature engineering functions
│   ├── train.py           # Model training script
│   └── predict.py         # Prediction script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd titanic-survival
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Train the model using the default Titanic dataset:

```bash
python src/train.py
```

Or specify custom parameters:

```bash
python src/train.py --input_csv data/Titanic.csv --output_model models/my_model.pkl --test_size 0.25
```

### Making Predictions

Make predictions on new data:

```bash
python src/predict.py --input_csv new_passengers.csv --output_csv predictions.csv
```

Or use default model:

```bash
python src/predict.py --input_csv test_data.csv
```

## Model Performance

The project trains two models:
1. **Logistic Regression**: Fast and interpretable
2. **Random Forest**: More complex but often better performance

The best performing model is automatically selected based on cross-validation accuracy and saved.

Typical performance metrics:
- **Accuracy**: ~80-85%
- **ROC AUC**: ~0.85-0.90

## Data Format

### Input CSV Format
Your input CSV should contain these columns:
- `PassengerId`: Unique passenger identifier
- `Pclass`: Passenger class (1, 2, or 3)
- `Name`: Full name
- `Sex`: Gender (male/female)
- `Age`: Age in years
- `SibSp`: Number of siblings/spouses aboard
- `Parch`: Number of parents/children aboard
- `Ticket`: Ticket number
- `Fare`: Passenger fare
- `Cabin`: Cabin number
- `Embarked`: Port of embarkation (C, Q, S)
- `Survived`: Target variable (0 = died, 1 = survived) - only needed for training

### Output Format
The prediction script outputs:
- All original columns
- `Survival_Prob`: Probability of survival (0-1)
- `Survival_Pred`: Binary prediction (0 or 1)

## Example

```python
# Example passenger data
passenger_data = {
    'PassengerId': [1001],
    'Pclass': [1],
    'Name': ['Smith, Mr. John'],
    'Sex': ['male'],
    'Age': [30],
    'SibSp': [0],
    'Parch': [0],
    'Ticket': ['12345'],
    'Fare': [50.0],
    'Cabin': ['A1'],
    'Embarked': ['S']
}

# Save to CSV and predict
import pandas as pd
df = pd.DataFrame(passenger_data)
df.to_csv('example_passenger.csv', index=False)

# Run prediction
# python src/predict.py --input_csv example_passenger.csv
```

## Dependencies

- numpy
- pandas
- scikit-learn
- joblib
- python-dotenv

## Contributing

Feel free to contribute by:
- Adding new features
- Improving model performance
- Enhancing documentation
- Adding tests

## License

This project is open source and available under the MIT License.
