# app.py
from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# --- Files to exist in same folder as app.py ---
REG_MODEL_FILE = "regression_model.pkl"
CLF_MODEL_FILE = "classification_model.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "encoder.pkl"

# The feature names - keep same order as model training
FEATURES = [
    "Crop_Type",
    "Funding_Source",
    "Farming_Method",
    "Water_Use_Index",
    "Sustainability_Score",
    "Subsidy_per_ha",
    "Temperature_C",
    "Soil_pH",
    "Income_Land",
    "Soilhealth_yield"
]

# Load models and preprocessors if available
def safe_load(p):
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None

reg_model = safe_load(REG_MODEL_FILE)
clf_model = safe_load(CLF_MODEL_FILE)
scaler = safe_load(SCALER_FILE)
encoder = safe_load(ENCODER_FILE)

# A simple funding_source mapping fallback (used by many notebooks)
FUNDING_MAP = {"Private": 0, "NGO": 1, "State": 2, "Central": 3, "Government": 2}

def preprocess_input(input_dict):
    """
    input_dict: {feature_name: raw_value}
    Returns: numpy array shaped (1, n_features) ready to pass to models.
    Steps:
     - Convert categorical fields to numeric using encoder if possible
     - Map Funding_Source with FUNDING_MAP
     - Convert numeric fields to float and handle missing
     - Apply scaler if available
    """
    # Build dataframe with one row
    df = pd.DataFrame([input_dict], columns=FEATURES)

    # 1) Funding_Source mapping
    if "Funding_Source" in df.columns:
        val = df.at[0, "Funding_Source"]
        # keep original if already numeric
        if isinstance(val, (int, float)) and not pd.isna(val):
            df.at[0, "Funding_Source"] = val
        else:
            df.at[0, "Funding_Source"] = FUNDING_MAP.get(str(val).strip(), -1)

    # 2) Categorical: Crop_Type, Farming_Method - try using encoder
    for col in ["Crop_Type", "Farming_Method"]:
        if col in df.columns:
            val = df.at[0, col]
            # if encoder exists and appears to be a sklearn LabelEncoder or dict, try to use it
            transformed = None
            if encoder is not None:
                # if encoder is a dict of encoders for columns
                if isinstance(encoder, dict) and col in encoder:
                    le = encoder[col]
                    try:
                        transformed = int(le.transform([val])[0])
                    except Exception:
                        # unseen -> try to map to -1 or add to classes
                        transformed = -1
                else:
                    # encoder might be a LabelEncoder trained on that column
                    try:
                        transformed = int(encoder.transform([val])[0])
                    except Exception:
                        # can't transform with saved encoder
                        transformed = None

            if transformed is None:
                # fallback: simple hashing/factorize to stable int
                transformed = pd.factorize([str(val)])[0][0]

            df.at[0, col] = transformed

    # 3) Numeric columns: coerce to floats
    numeric_cols = ["Water_Use_Index", "Sustainability_Score", "Subsidy_per_ha",
                    "Temperature_C", "Soil_pH", "Income_Land", "Soilhealth_yield", "Funding_Source",
                    "Crop_Type", "Farming_Method"]  # some categorical now numeric
    for c in numeric_cols:
        if c in df.columns:
            try:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            except Exception:
                df[c] = df[c].astype(float)

    # Fill missing numeric with 0 (or you can choose mean/imputer)
    df = df.fillna(0)

    # Apply scaler if loaded
    if scaler is not None:
        try:
            scaled = scaler.transform(df[FEATURES])
            return scaled
        except Exception:
            # if scaler expects subset/other ordering, attempt to scale only numeric columns
            try:
                numeric = df.select_dtypes(include=[np.number]).values
                scaled_numeric = scaler.transform(numeric)
                # combine back into single-row full array: place scaled numeric back accordingly
                # For simplicity, return unscaled full features if scaling fails
                return df[FEATURES].values
            except Exception:
                return df[FEATURES].values
    else:
        return df[FEATURES].values


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # collect inputs
        data = {}
        for f in FEATURES:
            val = request.form.get(f)
            # For checkboxes/radios etc may be None
            data[f] = val

        model_type = request.form.get("model_type", "regression")
        X = preprocess_input(data)

        result = None
        if model_type == "regression":
            if reg_model is None:
                result = {"error": "Regression model file not found on server."}
            else:
                try:
                    pred = reg_model.predict(X)
                    # If the output is array-like
                    result = {"prediction": float(pred[0])}
                except Exception as e:
                    result = {"error": f"Regression prediction error: {str(e)}"}
        else:
            # classification
            if clf_model is None:
                result = {"error": "Classification model file not found on server."}
            else:
                try:
                    pred = clf_model.predict(X)
                    # if classifier was trained on encoded classes, return both label and class index if possible
                    class_idx = int(pred[0])
                    label = class_idx
                    # Try to map back to textual label if encoder saved mapping
                    # Many notebooks used mapping {"Rejected":0,"Pending":1,"Approved":2}
                    reverse_map = {0: "Rejected", 1: "Pending", 2: "Approved"}
                    label = reverse_map.get(class_idx, class_idx)
                    result = {"prediction": class_idx, "label": label}
                except Exception as e:
                    result = {"error": f"Classification prediction error: {str(e)}"}

        # We return result by rendering same template and display
        return render_template("index.html", features=FEATURES, result=result, previous=data, model_type=model_type)

    # GET: show empty form
    return render_template("index.html", features=FEATURES, result=None, previous=None, model_type="regression")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)


