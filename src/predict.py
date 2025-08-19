import argparse
import joblib
import pandas as pd
from src.features import engineer_features, select_model_features

def main(args):
    model = joblib.load(args.model_path)
    df = pd.read_csv(args.input_csv)

    # If Survived column exists, drop it for inference
    if 'Survived' in df.columns:
        df = df.drop(columns=['Survived'])

    df_feat = engineer_features(df)
    X = select_model_features(df_feat)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= args.threshold).astype(int)

    out = df.copy()
    out['Survival_Prob'] = proba
    out['Survival_Pred'] = pred
    out.to_csv(args.output_csv, index=False)
    print(f"Predictions written to {args.output_csv}")
    print(out[['Survival_Prob','Survival_Pred']].head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/model_titanic.pkl")
    parser.add_argument("--input_csv", type=str, required=True, help="CSV with same raw columns as training (minus Survived for inference)")
    parser.add_argument("--output_csv", type=str, default="predictions.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args)
