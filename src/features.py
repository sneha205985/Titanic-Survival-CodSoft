# src/features.py
import numpy as np
import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create model features (family features, title, deck, ticket prefix) and
    do light normalization/sanitization that is safe for the sklearn pipeline.
    """
    df = df.copy()

    # ---- Basic hygiene (keep raw columns intact) ----
    # Normalize Embarked (few blanks in many Titanic CSVs)
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna('S').astype(str).str.upper().str.strip()
    # Normalize Sex
    if 'Sex' in df.columns:
        df['Sex'] = df['Sex'].astype(str).str.lower().str.strip()

    # ---- Family features ----
    # Assumes standard Titanic columns exist
    for col in ['SibSp', 'Parch', 'Fare', 'Age']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df['FamilySize'] = df.get('SibSp', 0).fillna(0) + df.get('Parch', 0).fillna(0) + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # ---- Title extracted from Name ----
    if 'Name' in df.columns:
        titles = df['Name'].astype(str).str.extract(r',\s*([^\.]+)\.', expand=False)
        df['Title'] = (
            titles.replace({
                'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
                'Lady': 'Noble', 'Countess': 'Noble', 'Sir': 'Noble',
                'Don': 'Noble', 'Dona': 'Noble', 'Jonkheer': 'Noble',
                'Capt': 'Officer', 'Col': 'Officer', 'Major': 'Officer',
                'Dr': 'Officer', 'Rev': 'Officer'
            })
            .fillna('Unknown')
            .astype(str).str.strip()
        )
    else:
        df['Title'] = 'Unknown'

    # ---- Deck from first letter of Cabin (unknown -> 'U') ----
    if 'Cabin' in df.columns:
        deck = df['Cabin'].fillna('U').astype(str).str[0].str.upper()
        deck = deck.mask(deck == 'N', 'U')  # avoid 'n' from 'nan'
        df['Deck'] = deck
    else:
        df['Deck'] = 'U'

    # ---- Ticket prefix: letters before the number; else 'NUM' ----
    if 'Ticket' in df.columns:
        tclean = (
            df['Ticket'].astype(str)
            .str.replace(r'[./]', ' ', regex=True)
            .str.upper().str.strip()
        )
        df['TicketPrefix'] = tclean.str.extract(r'^([A-Z]+)', expand=False).fillna('NUM')
    else:
        df['TicketPrefix'] = 'NUM'

    return df


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select the exact columns that the pipeline expects. This will raise a clear
    error if something essential is missing from the upstream CSV.
    """
    feature_cols = [
        'Pclass',         # int 1/2/3
        'Sex',            # male/female (string)
        'Age',            # float
        'SibSp',          # int
        'Parch',          # int
        'Fare',           # float
        'Embarked',       # C/Q/S (string)
        'FamilySize',     # engineered
        'IsAlone',        # engineered
        'Title',          # engineered
        'Deck',           # engineered
        'TicketPrefix'    # engineered
    ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns after engineering: {missing}")

    return df[feature_cols]