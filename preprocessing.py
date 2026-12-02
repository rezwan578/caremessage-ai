from __future__ import annotations

import pandas as pd


DATE_COLUMNS = [
    "appointment_date",
    "date_of_birth",
    "entry_service_date",
]


def _parse_date_column(values: pd.Series) -> pd.Series:
    """
    Parse both the YYYY-MM-DD format used in the web-app CSV
    and the day-first format used in the original dataset.
    """

    parsed = pd.to_datetime(
        values,
        format="%Y-%m-%d",
        errors="coerce",
    )

    still_missing = parsed.isna()

    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(
            values.loc[still_missing],
            errors="coerce",
            dayfirst=True,
        )

    return parsed


def _parse_time_column(values: pd.Series) -> pd.Series:
    """Parse appointment times such as 13:20 or 13:20:00."""

    parsed = pd.to_datetime(
        values,
        format="%H:%M",
        errors="coerce",
    )

    still_missing = parsed.isna()

    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(
            values.loc[still_missing],
            format="%H:%M:%S",
            errors="coerce",
        )

    return parsed


def preprocess_appointments(
    records: list[dict[str, str]],
    feature_columns: list[str],
    categorical_columns: list[str],
    category_levels: dict[str, list] | None = None,
) -> pd.DataFrame:
    """
    Apply the same preprocessing used when training the LightGBM model.

    Parameters
    ----------
    records:
        Raw appointment rows from the CSV.

    feature_columns:
        Exact model feature order saved in the model artifact.

    categorical_columns:
        Categorical columns saved in the model artifact.

    category_levels:
        Categories retained by the trained LightGBM model.
    """

    if not records:
        raise ValueError("No appointment records were provided.")

    df_model = pd.DataFrame(records).copy()

    # Same column-name cleaning used during training
    df_model.columns = (
        df_model.columns
        .str.strip()
        .str.lower()
    )

    # Clean text values
    for column in df_model.columns:
        if (
            pd.api.types.is_object_dtype(df_model[column])
            or pd.api.types.is_string_dtype(df_model[column])
        ):
            df_model[column] = (
                df_model[column]
                .astype("string")
                .str.strip()
                .str.lower()
            )

            df_model[column] = df_model[column].replace(
                {
                    "": pd.NA,
                    "nan": pd.NA,
                    "none": pd.NA,
                }
            )

    required_raw_columns = [
        "appointment_date",
        "date_of_birth",
        "entry_service_date",
        "appointment_time",
    ]

    missing_raw_columns = [
        column
        for column in required_raw_columns
        if column not in df_model.columns
    ]

    if missing_raw_columns:
        raise ValueError(
            "Required source columns are missing: "
            + ", ".join(missing_raw_columns)
        )

    # Convert date columns
    for column in DATE_COLUMNS:
        df_model[column] = _parse_date_column(
            df_model[column]
        )

    # Appointment-date features
    df_model["appointment_dayofweek"] = (
        df_model["appointment_date"].dt.dayofweek
    )

    df_model["appointment_day"] = (
        df_model["appointment_date"].dt.day
    )

    df_model["appointment_month_num"] = (
        df_model["appointment_date"].dt.month
    )

    df_model["appointment_quarter"] = (
        df_model["appointment_date"].dt.quarter
    )

    df_model["is_weekend"] = (
        df_model["appointment_dayofweek"]
        .isin([5, 6])
        .astype(int)
    )

    # Days between service entry and appointment
    df_model["days_since_entry_service"] = (
        df_model["appointment_date"]
        - df_model["entry_service_date"]
    ).dt.days

    df_model["days_since_entry_service"] = (
        df_model["days_since_entry_service"]
        .clip(lower=0)
    )

    # Appointment-time features
    time_parsed = _parse_time_column(
        df_model["appointment_time"]
    )

    df_model["appointment_hour"] = time_parsed.dt.hour
    df_model["appointment_minute"] = time_parsed.dt.minute

    df_model["early_morning_appointment"] = (
        df_model["appointment_hour"]
        .between(6, 9)
        .astype(int)
    )

    df_model["late_day_appointment"] = (
        df_model["appointment_hour"]
        .between(16, 20)
        .astype(int)
    )

    # Same raw columns dropped during model training
    columns_to_drop = [
        "appointment_time",
        "appointment_date",
        "date_of_birth",
        "entry_service_date",
        "appointment_month",

        # Display-only identifiers added to the 200-row sample
        "appointment_id",
        "demo_patient_id",
    ]

    df_model = df_model.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    missing_features = [
        feature
        for feature in feature_columns
        if feature not in df_model.columns
    ]

    if missing_features:
        raise ValueError(
            "The appointment data cannot produce these model "
            "features: "
            + ", ".join(missing_features)
        )

    # Exact feature order used during training
    model_input = df_model[feature_columns].copy()

    category_levels = category_levels or {}

    # Restore categorical columns
    for column in categorical_columns:
        if column not in model_input.columns:
            continue

        saved_levels = category_levels.get(column)

        if saved_levels is not None:
            model_input[column] = pd.Categorical(
                model_input[column],
                categories=saved_levels,
            )
        else:
            model_input[column] = (
                model_input[column]
                .astype("category")
            )

    # CSV.DictReader loads everything as text, so numeric
    # model columns must be converted back to numbers.
    for column in model_input.columns:
        if column not in categorical_columns:
            model_input[column] = pd.to_numeric(
                model_input[column],
                errors="coerce",
            )

    return model_input