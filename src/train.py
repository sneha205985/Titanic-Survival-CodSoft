import argparse
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.features import engineer_features, select_model_features

def build_preprocessor():
    numeric_features = ['Age','SibSp','Parch','Fare','FamilySize']
    categorical_features = ['Pclass','Sex','Embarked','IsAlone','Title','Deck','TicketPrefix']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    return preprocess

def main(args):
    df = pd.read_csv(args.input_csv)
    y = df['Survived'].astype(int)
    df_feat = engineer_features(df)
    X = select_model_features(df_feat)

    preprocess = build_preprocessor()

    # Models
    lr = LogisticRegression(max_iter=1000)  # increased max_iter for stability
    rf = RandomForestClassifier(n_estimators=300, random_state=42)

    pipe_lr = Pipeline([('preprocess', preprocess), ('model', lr)])
    pipe_rf = Pipeline([('preprocess', preprocess), ('model', rf)])

    # Hold-out split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    # Train and evaluate
    pipe_lr.fit(X_train, y_train)
    ypred_lr = pipe_lr.predict(X_test)
    yproba_lr = pipe_lr.predict_proba(X_test)[:, 1]
    print("\nLogistic Regression")
    print("Accuracy:", round(accuracy_score(y_test, ypred_lr), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, yproba_lr), 4))
    print(classification_report(y_test, ypred_lr))

    pipe_rf.fit(X_train, y_train)
    ypred_rf = pipe_rf.predict(X_test)
    yproba_rf = pipe_rf.predict_proba(X_test)[:, 1]
    print("\nRandom Forest")
    print("Accuracy:", round(accuracy_score(y_test, ypred_rf), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, yproba_rf), 4))
    print(classification_report(y_test, ypred_rf))

    # Cross-validation for model selection
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_lr = cross_val_score(pipe_lr, X, y, cv=cv, scoring='accuracy')
    cv_rf = cross_val_score(pipe_rf, X, y, cv=cv, scoring='accuracy')
    print(f"CV Accuracy LR (mean±std): {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
    print(f"CV Accuracy RF (mean±std): {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")

    best = pipe_lr if cv_lr.mean() >= cv_rf.mean() else pipe_rf
    joblib.dump(best, args.output_model)
    print(f"\nSaved best model to {args.output_model}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, default="data/Titanic.csv")
    parser.add_argument("--output_model", type=str, default="models/model_titanic.pkl")
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(args)
