
from flask import Flask, request, jsonify
from flask_cors import CORS

import pandas as pd
import numpy as np
import joblib
import os


app = Flask(__name__)
CORS(app)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

MODEL_PATH = "Best_Tuned_Model.pkl"
ENCODER_PATH = "Performance_LabelEncoder.pkl"


model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)


# --------------------------------------------------
# FEATURES
# --------------------------------------------------

FEATURES = [
    "Attendance",
    "Hours_Studied",
    "Tutoring_Sessions",
    "Previous_Scores",
    "Access_to_Resources",
    "Peer_Influence",
    "Internet_Access",
    "Extracurricular_Activities",
    "Distance_from_Home",
    "Parental_Involvement"
]


# --------------------------------------------------
# HOME API
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "success",
        "message": "Student Performance Prediction API is running",
        "model": "CatBoost Best Tuned Model",
        "endpoint": "/predict"
    })


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy"
    })


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if data is None:

            return jsonify({
                "status": "error",
                "message": "No JSON data received"
            }), 400


        # Check missing features

        missing_features = [
            feature
            for feature in FEATURES
            if feature not in data
        ]


        if missing_features:

            return jsonify({
                "status": "error",
                "message": "Missing required features",
                "missing_features": missing_features
            }), 400


        # Create input dataframe

        input_data = pd.DataFrame(
            [[data[feature] for feature in FEATURES]],
            columns=FEATURES
        )


        # Model prediction

        raw_prediction = model.predict(input_data)


        prediction_class = np.asarray(
            raw_prediction
        ).ravel().astype(int)


        # Decode prediction

        predicted_label = label_encoder.inverse_transform(
            prediction_class
        )[0]


        # Probabilities

        probabilities = model.predict_proba(
            input_data
        )[0]


        # Confidence

        confidence = float(
            probabilities.max()
        ) * 100


        # Probability dictionary

        probability_dict = {}

        for class_name, probability in zip(
            label_encoder.classes_,
            probabilities
        ):

            probability_dict[str(class_name)] = round(
                float(probability) * 100,
                2
            )


        # Final response

        return jsonify({

            "status": "success",

            "prediction": str(
                predicted_label
            ),

            "confidence": round(
                confidence,
                2
            ),

            "model": "CatBoost Best Tuned Model",

            "probabilities": probability_dict

        })


    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    app.run(
        host="0.0.0.0",
        port=port
    )
