import joblib
import pandas as pd

model = joblib.load("commerce_career_model.pkl")
scaler = joblib.load("commerce_scaler.pkl")
label_encoder = joblib.load("commerce_label_encoder.pkl")
FEATURE_COLUMNS = joblib.load("feature_com_names.pkl")

def predict_commerce_career(input_df: pd.DataFrame):

    input_df = pd.get_dummies(input_df)

    # EXACT alignment
    input_df = input_df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    input_scaled = scaler.transform(input_df)

    pred = model.predict(input_scaled)

    return label_encoder.inverse_transform(pred)[0]
