import joblib
import pandas as pd

# Load saved objects
model = joblib.load("ssc_stream_model.pkl")
scaler = joblib.load("ssc_scaler.pkl")
label_encoder = joblib.load("stream_label_encoder.pkl")

# IMPORTANT: columns used during training
TRAIN_COLUMNS = scaler.feature_names_in_

def predict_stream(input_df: pd.DataFrame):
    """
    input_df: pandas DataFrame with raw user input
    """

    # 1️⃣ One-hot encode categorical columns
    input_df = pd.get_dummies(input_df)

    # 2️⃣ Add missing columns (if any)
    for col in TRAIN_COLUMNS:
        if col not in input_df.columns:
            input_df[col] = 0

    # 3️⃣ Reorder columns to match training
    input_df = input_df[TRAIN_COLUMNS]

    # 4️⃣ Scale
    input_scaled = scaler.transform(input_df)

    # 5️⃣ Predict
    prediction = model.predict(input_scaled)

    # 6️⃣ Decode label
    stream = label_encoder.inverse_transform(prediction)

    return stream[0]
