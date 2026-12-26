
import os
import json
import joblib
import numpy as np
import tensorflow as tf

from preprocessing import create_feature_dataframe


# Project root directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "ppi_deep_gpu_model.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "artifacts", "scaler.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "artifacts", "feature_columns.json"
)


# Load trained model and preprocessing artifacts
def load_artifacts():

    for path in [MODEL_PATH, SCALER_PATH, FEATURE_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    scaler = joblib.load(SCALER_PATH)

    with open(FEATURE_PATH, "r") as file:
        feature_columns = json.load(file)

    if len(feature_columns) != 56:
        raise ValueError(
            f"Expected 56 features, got {len(feature_columns)}"
        )

    if model.input_shape[-1] != len(feature_columns):
        raise ValueError(
            "Model input shape and feature count do not match."
        )

    if scaler.n_features_in_ != len(feature_columns):
        raise ValueError(
            "Scaler feature count and JSON feature count do not match."
        )

    return model, scaler, feature_columns


# Prediction function
def predict_interaction(sequence1, sequence2):

    model, scaler, feature_columns = load_artifacts()

    # Extract protein features
    features = create_feature_dataframe(
        sequence1,
        sequence2,
        feature_columns
    )

    # Convert DataFrame to NumPy array
    # This avoids the sklearn feature-name warning
    feature_array = features.to_numpy(
        dtype=np.float64
    )

    # Apply previously fitted scaler
    scaled_features = scaler.transform(
        feature_array
    )

    # Run trained model
    prediction_score = model.predict(
        scaled_features,
        verbose=0
    )

    probability = float(prediction_score[0][0])

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Model returned an invalid probability.")

    predicted_class = int(probability >= 0.5)

    return {
        "model_score": round(probability, 6),
        "model_class": predicted_class,
        "threshold": 0.5,
        "label_mapping_verified": False
    }
