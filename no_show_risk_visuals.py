"""Visual components for the No-show Risk page.

This module contains the summary calculations, Altair charts, and Streamlit
cards used after a no-show risk prediction has been completed. Prediction,
file-loading, sorting, and patient-table logic remain in ``app.py``.
"""

from collections import Counter

import altair as alt
import streamlit as st


PatientRecord = dict[str, str]
CountList = list[tuple[str, int]]


def get_most_common_values(
    records: list[PatientRecord],
    column_name: str,
    limit: int = 8,
    excluded_values: set[str] | None = None,
) -> CountList:
    """Count the most common non-empty values in a result column."""

    excluded_values = excluded_values or set()
    normalised_exclusions = {
        value.casefold()
        for value in excluded_values
    }

    values: list[str] = []

    for record in records:
        value = (record.get(column_name, "") or "").strip()

        if not value:
            continue

        if value.casefold() in normalised_exclusions:
            continue

        values.append(value)

    return Counter(values).most_common(limit)


def get_risk_band_counts(
    records: list[PatientRecord],
) -> CountList:
    """Group flagged patients into predicted no-show probability bands."""

    band_counts = {
        "50–59%": 0,
        "60–69%": 0,
        "70–79%": 0,
        "80%+": 0,
    }

    for record in records:
        probability_text = (
            record.get("no_show_probability", "0") or "0"
        ).strip()

        try:
            probability = float(probability_text)
        except ValueError:
            continue

        if probability < 0.50:
            continue
        if probability < 0.60:
            band_counts["50–59%"] += 1
        elif probability < 0.70:
            band_counts["60–69%"] += 1
        elif probability < 0.80:
            band_counts["70–79%"] += 1
        else:
            band_counts["80%+"] += 1

    return [
        ("50–59%", band_counts["50–59%"]),
        ("60–69%", band_counts["60–69%"]),
        ("70–79%", band_counts["70–79%"]),
        ("80%+", band_counts["80%+"]),
    ]


def create_dashboard_bar_chart(
    counts: CountList,
    accent_colour: str,
):
    """Create a horizontal bar chart for a Streamlit insight card."""

    chart_data = [
        {
            "category": label,
            "patients": count,
        }
        for label, count in counts
    ]

    maximum_count = max(count for _, count in counts)
    chart_height = max(230, len(chart_data) * 42)
    base_chart = alt.Chart(alt.Data(values=chart_data))

    bars = base_chart.mark_bar(
        cornerRadiusEnd=7,
        size=23,
        color=accent_colour,
    ).encode(
        x=alt.X(
            "patients:Q",
            title=None,
            scale=alt.Scale(
                domain=[0, max(1, maximum_count * 1.22)],
            ),
            axis=alt.Axis(
                labels=False,
                ticks=False,
                domain=False,
                grid=True,
                gridColor="#E8EEF5",
                gridOpacity=1,
            ),
        ),
        y=alt.Y(
            "category:N",
            title=None,
            sort=alt.SortField(
                field="patients",
                order="descending",
            ),
            axis=alt.Axis(
                labelFontSize=12,
                labelColor="#334155",
                labelLimit=175,
                labelPadding=10,
                ticks=False,
                domain=False,
            ),
        ),
        tooltip=[
            alt.Tooltip("category:N", title="Category"),
            alt.Tooltip(
                "patients:Q",
                title="Flagged patients",
                format="d",
            ),
        ],
    )

    count_labels = base_chart.mark_text(
        align="left",
        baseline="middle",
        dx=8,
        fontSize=12,
        fontWeight=600,
        color="#334155",
    ).encode(
        x=alt.X("patients:Q"),
        y=alt.Y(
            "category:N",
            sort=alt.SortField(
                field="patients",
                order="descending",
            ),
        ),
        text=alt.Text("patients:Q", format="d"),
    )

    return (
        bars + count_labels
    ).properties(
        height=chart_height,
        padding={
            "top": 8,
            "right": 15,
            "bottom": 5,
            "left": 5,
        },
    ).configure_view(
        strokeWidth=0,
    ).configure_axis(
        titleFontSize=12,
        labelFont="Arial",
        titleFont="Arial",
    )


def render_insight_card(
    title: str,
    description: str,
    icon: str,
    counts: CountList,
    accent_colour: str,
    empty_message: str,
) -> None:
    """Render one dashboard-style insight card."""

    with st.container(border=True):
        icon_column, title_column = st.columns(
            [0.12, 0.88],
            gap="small",
        )

        with icon_column:
            st.markdown(f"## {icon}")

        with title_column:
            st.markdown(f"#### {title}")
            st.caption(description)

        if not counts:
            st.info(empty_message)
            return

        top_category, top_count = counts[0]

        st.markdown("##### Largest group")

        category_column, count_column = st.columns(
            [3, 1],
            gap="small",
        )

        with category_column:
            st.markdown(f"**{top_category}**")

        with count_column:
            st.metric(
                label="Patients",
                value=top_count,
            )

        st.divider()

        chart = create_dashboard_bar_chart(
            counts=counts,
            accent_colour=accent_colour,
        )

        st.altair_chart(
            chart,
            use_container_width=True,
            theme="streamlit",
        )


def create_ordered_dashboard_bar_chart(
    counts: CountList,
    accent_colour: str,
):
    """Create a horizontal bar chart that preserves category order."""

    chart_data = [
        {
            "category": label,
            "patients": count,
            "order": index,
        }
        for index, (label, count) in enumerate(counts)
    ]

    maximum_count = max(
        count for _, count in counts
    ) if counts else 1

    chart_height = max(220, len(chart_data) * 42)
    base_chart = alt.Chart(alt.Data(values=chart_data))

    bars = base_chart.mark_bar(
        cornerRadiusEnd=7,
        size=23,
        color=accent_colour,
    ).encode(
        x=alt.X(
            "patients:Q",
            title=None,
            scale=alt.Scale(
                domain=[0, max(1, maximum_count * 1.22)],
            ),
            axis=alt.Axis(
                labels=False,
                ticks=False,
                domain=False,
                grid=True,
                gridColor="#E8EEF5",
                gridOpacity=1,
            ),
        ),
        y=alt.Y(
            "category:N",
            title=None,
            sort=alt.SortField(
                field="order",
                order="ascending",
            ),
            axis=alt.Axis(
                labelFontSize=12,
                labelColor="#334155",
                labelLimit=175,
                labelPadding=10,
                ticks=False,
                domain=False,
            ),
        ),
        tooltip=[
            alt.Tooltip("category:N", title="Risk band"),
            alt.Tooltip(
                "patients:Q",
                title="Flagged patients",
                format="d",
            ),
        ],
    )

    count_labels = base_chart.mark_text(
        align="left",
        baseline="middle",
        dx=8,
        fontSize=12,
        fontWeight=600,
        color="#334155",
    ).encode(
        x=alt.X("patients:Q"),
        y=alt.Y(
            "category:N",
            sort=alt.SortField(
                field="order",
                order="ascending",
            ),
        ),
        text=alt.Text("patients:Q", format="d"),
    )

    return (
        bars + count_labels
    ).properties(
        height=chart_height,
        padding={
            "top": 8,
            "right": 15,
            "bottom": 5,
            "left": 5,
        },
    ).configure_view(
        strokeWidth=0,
    ).configure_axis(
        titleFontSize=12,
        labelFont="Arial",
        titleFont="Arial",
    )


def render_risk_distribution_card(
    counts: CountList,
) -> None:
    """Render risk-band summary cards and an ordered bar chart."""

    with st.container(border=True):
        title_column, total_column = st.columns(
            [4, 1],
            gap="large",
        )

        with title_column:
            st.markdown(
                "#### Distribution of Predicted No-show Risk"
            )
            st.caption(
                "Number of flagged patients in each predicted "
                "probability range. This distinguishes patients "
                "who are just above the prediction threshold from "
                "those with stronger predicted risk."
            )

        total_flagged = sum(
            patient_count
            for _, patient_count in counts
        )

        with total_column:
            st.metric(
                label="Total flagged",
                value=total_flagged,
            )

        st.divider()

        risk_card_columns = st.columns(
            len(counts),
            gap="medium",
        )

        for card_column, (risk_band, patient_count) in zip(
            risk_card_columns,
            counts,
        ):
            if total_flagged > 0:
                percentage_of_flagged = (
                    patient_count / total_flagged
                ) * 100
            else:
                percentage_of_flagged = 0

            with card_column:
                with st.container(border=True):
                    st.caption("Predicted risk band")
                    st.markdown(f"### {risk_band}")
                    st.metric(
                        label="Patients",
                        value=patient_count,
                    )
                    st.caption(
                        f"{percentage_of_flagged:.1f}% "
                        "of flagged patients"
                    )

        st.markdown("")

        chart = create_ordered_dashboard_bar_chart(
            counts=counts,
            accent_colour="#7C3AED",
        )

        st.altair_chart(
            chart,
            use_container_width=True,
            theme="streamlit",
        )

        st.info(
            "Patients in higher bands may be prioritised "
            "first for reminder or rescheduling support. "
            "The prediction should support staff judgement "
            "and should not be treated as a confirmed outcome."
        )


def render_no_show_risk_visualisations(
    high_risk_patients: list[PatientRecord],
) -> None:
    """Render all insight visualisations for the No-show Risk page."""

    st.divider()
    st.subheader("Risk Insights")
    st.caption(
        "A summary of the patients flagged in the latest "
        "prediction run. These figures show counts among "
        "flagged patients, not overall no-show rates."
    )

    key_indicator_counts = get_most_common_values(
        records=high_risk_patients,
        column_name="top_risk_factor",
        limit=6,
        excluded_values={
            "No single positive factor identified",
            "Not available",
            "Unknown",
        },
    )

    specialty_counts = get_most_common_values(
        records=high_risk_patients,
        column_name="specialty",
        limit=6,
        excluded_values={
            "Not available",
            "Unknown",
        },
    )

    risk_band_counts = get_risk_band_counts(high_risk_patients)

    indicator_column, specialty_column = st.columns(
        2,
        gap="large",
    )

    with indicator_column:
        render_insight_card(
            title="Most Common Key Risk Indicators",
            description=(
                "Features most frequently identified as the "
                "strongest eligible contributor to a patient's "
                "risk prediction."
            ),
            icon="◈",
            counts=key_indicator_counts,
            accent_colour="#2563EB",
            empty_message=(
                "No key risk indicators are available for "
                "the current prediction results."
            ),
        )

    with specialty_column:
        render_insight_card(
            title="High-Risk Patients by Specialty",
            description=(
                "Distribution of currently flagged patients "
                "across the clinical specialties represented "
                "in the appointment list."
            ),
            icon="✚",
            counts=specialty_counts,
            accent_colour="#0F766E",
            empty_message=(
                "No specialty information is available for "
                "the current prediction results."
            ),
        )

    st.markdown("")
    render_risk_distribution_card(risk_band_counts)
