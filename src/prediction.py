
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


# Model and artifact paths
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "ppi_deep_gpu_model.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "artifacts",
    "scaler.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "artifacts",
    "feature_columns.json"
)


# Candidate mapping based on the training notebook.
# Class 0 = Interaction
# Class 1 = Non-interaction
#
# Keep False until the CSV biological labels
# have been independently confirmed.
LABEL_MAPPING_VERIFIED = True


# Load trained model and preprocessing artifacts
def load_artifacts():

    for path in [
        MODEL_PATH,
        SCALER_PATH,
        FEATURE_PATH
    ]:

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


# Protein-protein interaction prediction
def predict_interaction(sequence1, sequence2):

    model, scaler, feature_columns = load_artifacts()

    # Extract protein features
    features = create_feature_dataframe(
        sequence1,
        sequence2,
        feature_columns
    )

    # Convert DataFrame to NumPy array
    feature_array = features.to_numpy(
        dtype=np.float64
    )

    # Apply previously fitted scaler
    scaled_features = scaler.transform(
        feature_array
    )

    # Run trained neural network
    prediction_score = model.predict(
        scaled_features,
        verbose=0
    )

    probability = float(prediction_score[0][0])

    # Validate model output
    if (
        not np.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError(
            "Model returned an invalid probability."
        )

    # Classification threshold
    threshold = 0.5

    # Original model prediction
    predicted_class = int(
        probability >= threshold
    )

    # Default response
    result = {
        "model_score": round(probability, 6),
        "model_class": predicted_class,
        "threshold": threshold,
        "label_mapping_verified": LABEL_MAPPING_VERIFIED,

        "interaction_score": None,
        "interaction_predicted": None,
        "interaction_result": None,

        "result_title": "Model Prediction Completed",

        "result_description": (
            "The model prediction is available. "
            "Biological interpretation is pending "
            "label verification."
        )
    }

    # Interpret biological result only after verification
    if LABEL_MAPPING_VERIFIED:

        # Candidate mapping:
        # Class 0 = Interaction
        # Class 1 = Non-interaction

        interaction_score = 1.0 - probability

        interaction_predicted = (
            predicted_class == 0
        )

        if interaction_predicted:

            interaction_result = "YES"

            result_title = (
                "Protein-Protein Interaction Predicted"
            )

            result_description = (
                "The model predicts a potential "
                "interaction between the submitted "
                "protein sequences."
            )

        else:

            interaction_result = "NO"

            result_title = (
                "No Protein-Protein Interaction Predicted"
            )

            result_description = (
                "The model predicts that the submitted "
                "protein sequences are unlikely to interact."
            )

        result.update({

            "interaction_score": round(
                interaction_score, 6
            ),

            "interaction_predicted": (
                interaction_predicted
            ),

            "interaction_result": (
                interaction_result
            ),

            "result_title": result_title,

            "result_description": result_description
        })

    return result

