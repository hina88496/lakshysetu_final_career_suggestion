import joblib
import pandas as pd

# =====================
# LOAD MATHS TRAINED OBJECTS
# =====================
model = joblib.load("maths_career_model.pkl")
scaler = joblib.load("math_scaler.pkl")
label_encoder = joblib.load("math_career_label_encoder.pkl")
FEATURE_COLUMNS = joblib.load("math_feature_names.pkl")

def predict_math_career(input_df: pd.DataFrame):
    """
    input_df: raw user input DataFrame
    """

    # 1️⃣ One-hot encode categorical columns
    input_df = pd.get_dummies(input_df)

    # 2️⃣ Align features exactly like training
    input_df = input_df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    # 3️⃣ Scale
    input_scaled = scaler.transform(input_df)

    # 4️⃣ Predict
    pred = model.predict(input_scaled)

    # 5️⃣ Decode output
    career = label_encoder.inverse_transform(pred)

    return career[0]
