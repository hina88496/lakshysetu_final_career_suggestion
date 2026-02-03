import numpy as np
import pandas as pd
import joblib

# Load trained objects
model = joblib.load("career_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("career_label_encoder.pkl")
feature_names = joblib.load("feature_arts_names.pkl")  # Optional
TRAIN_COLUMNS = scaler.feature_names_in_

def predict_arts_career(input_df: pd.DataFrame):
    # 1️⃣ One-hot encode categorical columns
    input_df = pd.get_dummies(input_df)

    # 2️⃣ Add missing columns that were in training but not in user input
    for col in TRAIN_COLUMNS:
        if col not in input_df.columns:
            input_df[col] = 0

    # 3️⃣ Reorder columns to match training data
    input_df = input_df[TRAIN_COLUMNS]

    # 4️⃣ Scale numeric features
    input_scaled = scaler.transform(input_df)

    # 5️⃣ Predict using the model
    prediction = model.predict(input_scaled)

    # 6️⃣ Decode numeric label back to career name safely
    career_name = None
    if prediction[0] in label_encoder.classes_:
        career_name = label_encoder.inverse_transform(prediction)[0]
    else:
        # fallback for unseen prediction
        career_name = "Other Arts Career"

    return career_name
