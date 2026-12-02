"""Filtering and prioritisation controls for the No-show Risk worklist."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Callable

import streamlit as st


RiskRecord = dict[str, str]
DateParser = Callable[[str], datetime]


def get_probability(record: RiskRecord) -> float:
    """Return a saved no-show probability as a safe float."""

    probability_text = (
        record.get("no_show_probability", "0")
        or "0"
    ).strip()

    try:
        probability = float(probability_text)
    except (TypeError, ValueError):
        return 0.0

    return min(max(probability, 0.0), 1.0)


def _normalise_search_text(value: str) -> str:
    """Normalise free text for case-insensitive matching."""

    return " ".join((value or "").casefold().split())


def filter_and_sort_patients(
    records: list[RiskRecord],
    *,
    search_text: str,
    selected_specialties: list[str],
    minimum_probability: float,
    sort_order: str,
    parse_date: DateParser,
) -> list[RiskRecord]:
    """Filter and sort flagged patients without modifying the source list."""

    search_query = _normalise_search_text(search_text)
    allowed_specialties = set(selected_specialties)

    filtered_records: list[RiskRecord] = []

    for record in records:
        probability = get_probability(record)

        if probability < minimum_probability:
            continue

        specialty = (
            record.get("specialty", "")
            or "Not available"
        ).strip()

        if (
            allowed_specialties
            and specialty not in allowed_specialties
        ):
            continue

        if search_query:
            searchable_values = [
                record.get("appointment_id", ""),
                record.get("demo_patient_id", ""),
                record.get("specialty", ""),
                record.get("top_risk_explanation", ""),
                record.get("top_risk_factor", ""),
            ]

            searchable_text = _normalise_search_text(
                " ".join(
                    value or ""
                    for value in searchable_values
                )
            )

            if search_query not in searchable_text:
                continue

        filtered_records.append(record)

    if sort_order == "Highest predicted risk":
        return sorted(
            filtered_records,
            key=lambda record: (
                -get_probability(record),
                parse_date(record.get("appointment_date", "")),
                record.get("appointment_time", ""),
            ),
        )

    if sort_order == "Lowest predicted risk":
        return sorted(
            filtered_records,
            key=lambda record: (
                get_probability(record),
                parse_date(record.get("appointment_date", "")),
                record.get("appointment_time", ""),
            ),
        )

    return sorted(
        filtered_records,
        key=lambda record: (
            parse_date(record.get("appointment_date", "")),
            record.get("appointment_time", ""),
            -get_probability(record),
        ),
    )


def records_to_csv(records: list[RiskRecord]) -> str:
    """Convert the current filtered worklist to CSV text."""

    if not records:
        return ""

    fieldnames: list[str] = []
    seen_columns: set[str] = set()

    for record in records:
        for column_name in record:
            if column_name not in seen_columns:
                seen_columns.add(column_name)
                fieldnames.append(column_name)

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(records)

    return output.getvalue()


def render_risk_list_controls(
    records: list[RiskRecord],
    *,
    parse_date: DateParser,
) -> list[RiskRecord]:
    """Render staff controls and return the current prioritised worklist."""

    specialties = sorted(
        {
            (record.get("specialty", "") or "Not available").strip()
            for record in records
        },
        key=str.casefold,
    )

    with st.expander(
        "Filter and prioritise the risk worklist",
        expanded=True,
    ):
        search_column, specialty_column = st.columns(
            [1.2, 1],
            gap="large",
        )

        with search_column:
            search_text = st.text_input(
                "Search flagged patients",
                placeholder=(
                    "Appointment ID, patient ID, specialty, or factor"
                ),
                key="risk_worklist_search",
            )

        with specialty_column:
            selected_specialties = st.multiselect(
                "Specialty",
                options=specialties,
                default=[],
                placeholder="All specialties",
                key="risk_worklist_specialties",
            )

        threshold_column, sort_column = st.columns(
            [1, 1],
            gap="large",
        )

        with threshold_column:
            minimum_risk_percent = st.slider(
                "Minimum predicted no-show risk",
                min_value=50,
                max_value=100,
                value=50,
                step=5,
                format="%d%%",
                key="risk_worklist_minimum_risk",
            )

        with sort_column:
            sort_order = st.selectbox(
                "Prioritise by",
                options=[
                    "Earliest appointment",
                    "Highest predicted risk",
                    "Lowest predicted risk",
                ],
                key="risk_worklist_sort_order",
            )

    filtered_records = filter_and_sort_patients(
        records,
        search_text=search_text,
        selected_specialties=selected_specialties,
        minimum_probability=minimum_risk_percent / 100,
        sort_order=sort_order,
        parse_date=parse_date,
    )

    total_column, displayed_column, download_column = st.columns(
        [1, 1, 1.4],
        gap="medium",
    )

    with total_column:
        st.metric(
            "Total flagged",
            len(records),
        )

    with displayed_column:
        st.metric(
            "Currently displayed",
            len(filtered_records),
        )

    with download_column:
        st.download_button(
            "Download filtered worklist",
            data=records_to_csv(filtered_records),
            file_name="filtered_no_show_risk_worklist.csv",
            mime="text/csv",
            disabled=not filtered_records,
            use_container_width=True,
        )

    return filtered_records
