from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from preprocessing import preprocess_appointments


REQUIRED_ARTIFACT_KEYS = {
    "model",
    "features",
    "categorical_columns",
    "threshold",
}


def load_model_artifact(
    model_path: Path,
) -> dict[str, Any]:
    """Load and validate the saved LightGBM artifact."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    if not isinstance(artifact, dict):
        raise ValueError(
            "The saved file is not the expected model artifact "
            "dictionary."
        )

    missing_keys = (
        REQUIRED_ARTIFACT_KEYS - set(artifact.keys())
    )

    if missing_keys:
        raise ValueError(
            "The model artifact is missing: "
            + ", ".join(sorted(missing_keys))
        )

    return artifact


def _get_training_category_levels(
    model: Any,
    categorical_columns: list[str],
) -> dict[str, list]:
    """
    Retrieve the category ordering retained by LightGBM when
    the model was trained with pandas category columns.
    """

    booster = getattr(model, "booster_", None)

    if booster is None:
        return {}

    saved_categories = getattr(
        booster,
        "pandas_categorical",
        None,
    )

    if not saved_categories:
        return {}

    if len(saved_categories) != len(categorical_columns):
        return {}

    return {
        column: categories
        for column, categories in zip(
            categorical_columns,
            saved_categories,
        )
    }


def predict_high_risk_patients(
    appointments: list[dict[str, str]],
    artifact: dict[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    """
    Predict no-show probabilities and return only patients
    whose probability meets the saved threshold.
    """

    model = artifact["model"]
    feature_columns = artifact["features"]
    categorical_columns = artifact[
        "categorical_columns"
    ]

    threshold = float(artifact["threshold"])

    category_levels = _get_training_category_levels(
        model,
        categorical_columns,
    )

    model_input = preprocess_appointments(
        records=appointments,
        feature_columns=feature_columns,
        categorical_columns=categorical_columns,
        category_levels=category_levels,
    )

    probabilities = model.predict_proba(
        model_input
    )[:, 1]

    high_risk_patients: list[dict[str, Any]] = []

    for appointment, probability in zip(
        appointments,
        probabilities,
    ):
        probability = float(probability)

        if probability < threshold:
            continue

        result = dict(appointment)
        result["no_show_probability"] = probability
        result["risk_level"] = "High Risk"

        high_risk_patients.append(result)

    # Highest-risk patients first
    high_risk_patients.sort(
        key=lambda patient: patient[
            "no_show_probability"
        ],
        reverse=True,
    )

    return high_risk_patients, threshold