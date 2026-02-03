import joblib
import pandas as pd

model = joblib.load("career_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("career_label_encoder.pkl")
feature_names = joblib.load("biology_feature_names.pkl")

def predict_biology_career(input_df: pd.DataFrame):

    input_df = pd.get_dummies(input_df)

    # Align EXACTLY to training features
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    X_scaled = scaler.transform(input_df)

    pred = model.predict(X_scaled)

    return label_encoder.inverse_transform(pred)[0]
