import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------- CONFIG ----------
CSV_FILE = "ssc.csv"
TARGET_COLUMN = "Recommended_Stream"
MODEL_NAME = "ssc_stream_model.pkl"
SCALER_NAME = "ssc_scaler.pkl"
ENCODER_NAME = "stream_label_encoder.pkl"
# ----------------------------

df = pd.read_csv(CSV_FILE)

# Encode target
label_encoder = LabelEncoder()
df[TARGET_COLUMN] = label_encoder.fit_transform(df[TARGET_COLUMN])

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

rf = RandomForestClassifier(random_state=42)

params = {
    "n_estimators": [200, 300],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5]
}

grid = GridSearchCV(rf, params, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

joblib.dump(best_model, MODEL_NAME)
joblib.dump(scaler, SCALER_NAME)
joblib.dump(label_encoder, ENCODER_NAME)

print("✅ Model training completed & saved")
