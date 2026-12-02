"""
Run the trained LightGBM model outside Streamlit.

Output:
    data/no_show_risk_results.csv
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import preprocess_appointments


BASE_FOLDER = Path(__file__).parent

DATA_FILE = (
    BASE_FOLDER
    / "data"
    / "upcoming_appointments_200.csv"
)

MODEL_FILE = (
    BASE_FOLDER
    / "ml_models"
    / "no_show_lgbm_artifact.pkl"
)

OUTPUT_FILE = (
    BASE_FOLDER
    / "data"
    / "no_show_risk_results.csv"
)


def load_appointment_records() -> list[dict[str, str]]:
    """Read the 200 appointment records without pandas."""

    with DATA_FILE.open(
        mode="r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        return [
            {
                column: (value or "").strip()
                for column, value in row.items()
            }
            for row in reader
        ]


def get_category_levels(
    model,
    categorical_columns: list[str],
) -> dict[str, list]:
    """Retrieve category ordering stored by LightGBM."""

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


FEATURE_LABELS = {
    "specialty": "Clinical specialty",
    "disability": "Disability status",
    "appointment_shift": "Appointment shift",
    "under_12_years_old": "Patient under 12",
    "over_60_years_old": "Patient over 60",
    "patient_needs_companion": "Companion support needed",
    "average_temp_day": "Average daily temperature",
    "average_rain_day": "Average daily rainfall",
    "max_temp_day": "Maximum daily temperature",
    "max_rain_day": "Maximum daily rainfall",
    "rainy_day_before": "Rain on previous day",
    "storm_day_before": "Storm on previous day",
    "rain_intensity": "Rain conditions",
    "heat_intensity": "Heat conditions",
    "appointment_dayofweek": "Day of the week",
    "appointment_quarter": "Appointment quarter",
    "is_weekend": "Weekend appointment",
    "days_since_entry_service": "Waiting period",
    "appointment_hour": "Appointment time",
    "appointment_minute": "Appointment minute",
    "early_morning_appointment": "Early-morning appointment",
    "late_day_appointment": "Late-day appointment",

    "gender": "Patient gender",
    "age": "Patient age",
}

EXCLUDED_EXPLANATION_FEATURES = {
    "appointment_month_num",
    "appointment_year",
    'appointment_day',
    
}


def friendly_feature_name(feature_name: str) -> str:
    """Convert a model feature name into user-friendly text."""

    return FEATURE_LABELS.get(
        feature_name,
        feature_name.replace("_", " ").title(),
    )


def friendly_feature_value(
    feature_name: str,
    value,
) -> str:
    """Format an individual feature value for display."""

    if pd.isna(value):
        return "Unknown"

    if feature_name in {
        "is_weekend",
        "early_morning_appointment",
        "late_day_appointment",
    }:
        return "Yes" if int(float(value)) == 1 else "No"

    if feature_name == "appointment_dayofweek":
        day_names = {
            0: "Monday",
            1: "Tuesday",
            2: "Wednesday",
            3: "Thursday",
            4: "Friday",
            5: "Saturday",
            6: "Sunday",
        }

        return day_names.get(
            int(float(value)),
            str(value),
        )

    if feature_name == "appointment_hour":
        return f"{int(float(value)):02d}:00"

    if feature_name == "days_since_entry_service":
        return f"{int(float(value))} days"

    return str(value)


def main() -> None:
    print("1. Loading appointment records...", flush=True)

    appointments = load_appointment_records()

    if not appointments:
        raise ValueError("The appointment CSV contains no records.")

    print(
        f"   Loaded {len(appointments)} appointments.",
        flush=True,
    )

    print("2. Loading model artifact...", flush=True)

    artifact = joblib.load(MODEL_FILE)

    model = artifact["model"]
    feature_columns = artifact["features"]
    categorical_columns = artifact["categorical_columns"]
    threshold = float(artifact["threshold"])

    print(
        f"   Model loaded. Threshold: {threshold}",
        flush=True,
    )

    category_levels = get_category_levels(
        model,
        categorical_columns,
    )

    print("3. Preprocessing appointments...", flush=True)

    model_input = preprocess_appointments(
        records=appointments,
        feature_columns=feature_columns,
        categorical_columns=categorical_columns,
        category_levels=category_levels,
    )

    print(
        f"   Model input shape: {model_input.shape}",
        flush=True,
    )

    print("4. Running LightGBM prediction...", flush=True)

    # Use the native Booster directly and force one processing thread.
    booster = getattr(model, "booster_", None)

    if booster is None:
        raise ValueError(
            "The saved model does not contain a LightGBM Booster."
        )

    probabilities = booster.predict(
        model_input,
        num_threads=1,
    )

    # Patient-level SHAP-style contributions.
    # The final column is LightGBM's expected/base value,
    # so it is excluded when selecting the top feature.
    contributions = booster.predict(
        model_input,
        pred_contrib=True,
        num_threads=1,
    )

    expected_columns = len(feature_columns) + 1

    if contributions.shape[1] != expected_columns:
        raise ValueError(
            "Unexpected contribution output shape. "
            f"Expected {expected_columns} columns but received "
            f"{contributions.shape[1]}."
        )

    print("   Prediction completed.", flush=True)

    high_risk_patients = []

    for row_index, (appointment, probability) in enumerate(
        zip(appointments, probabilities)
    ):
        probability = float(probability)

        if probability < threshold:
            continue

        patient_contributions = contributions[
            row_index,
            :-1,
        ]


        positive_feature_indices = [
            feature_index
            for feature_index, contribution in enumerate(
                patient_contributions
            )
            if (
                float(contribution) > 0
                and feature_columns[feature_index]
                not in EXCLUDED_EXPLANATION_FEATURES
            )
        ]

        if positive_feature_indices:
            top_feature_index = max(
                positive_feature_indices,
                key=lambda feature_index: float(
                    patient_contributions[feature_index]
                ),
            )

            top_feature_name = feature_columns[
                top_feature_index
            ]

            top_feature_value = model_input.iloc[
                row_index
            ][top_feature_name]

            top_contribution = float(
                patient_contributions[top_feature_index]
            )

            friendly_name = friendly_feature_name(
                top_feature_name
            )

            friendly_value = friendly_feature_value(
                top_feature_name,
                top_feature_value,
            )

            top_explanation = (
                f"{friendly_name}: {friendly_value}"
            )

        else:
            top_feature_name = ""
            friendly_name = "No single positive factor identified"
            friendly_value = ""
            top_contribution = 0.0
            top_explanation = friendly_name

        result = dict(appointment)

        result["no_show_probability"] = (
            f"{probability:.6f}"
        )

        result["risk_level"] = "High Risk"

        result["top_risk_feature"] = top_feature_name
        result["top_risk_factor"] = friendly_name
        result["top_risk_value"] = friendly_value
        result["top_risk_explanation"] = top_explanation

        # Retaining this for auditing, but not necessarily
        # showing the raw number to clinical staff.
        result["top_risk_contribution"] = (
            f"{top_contribution:.6f}"
        )

        high_risk_patients.append(result)

    high_risk_patients.sort(
        key=lambda patient: float(
            patient["no_show_probability"]
        ),
        reverse=True,
    )

    output_columns = list(appointments[0].keys())

    output_columns.extend(
        [
            "no_show_probability",
            "risk_level",
            "top_risk_feature",
            "top_risk_factor",
            "top_risk_value",
            "top_risk_explanation",
            "top_risk_contribution",
        ]
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        mode="w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=output_columns,
        )

        writer.writeheader()
        writer.writerows(high_risk_patients)

    print(
        f"5. Saved {len(high_risk_patients)} "
        f"high-risk patients to:\n   {OUTPUT_FILE}",
        flush=True,
    )


if __name__ == "__main__":
    main()