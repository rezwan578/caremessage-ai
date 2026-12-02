"""
CareMessage AI System - main app (skeleton with login).

Run with:
    python -m streamlit run app.py

Login flow:
  - logged out -> only Home is reachable; the button says "Log-in"
  - "Log-in"   -> opens the Login page (its own page, not in the nav)
  - success    -> back to Home, all five pages unlocked, button = "Log-off"
  - "Log-off"  -> back to Home, pages hidden again

Page bodies are still placeholders; real content is filled in later.
"""

import csv
import math
from pathlib import Path

import streamlit as st

import subprocess
import sys

from datetime import datetime, timezone

import plotly.graph_objects as go

from auth import check_credentials
from layout import render_header, LOGIN_PAGE

from explanation_message import (
    GeminiConfigurationError,
    GeminiGenerationError,
    generate_message_draft,
)

from no_show_risk_controls import (
    render_risk_list_controls,
)

try:
    from no_show_risk_visuals import (
        render_no_show_risk_visualisations,
    )
except ModuleNotFoundError as error:
    if error.name != "no_show_risk_visuals":
        raise

    def render_no_show_risk_visualisations(
        high_risk_patients: list[dict[str, str]],
    ) -> None:
        """Keep the page functional until the optional visuals are added."""
        return None



st.set_page_config(page_title="CareMessage AI System", layout="wide")

DATA_FILE = (
    Path(__file__).parent
    / "data"
    / "upcoming_appointments_200.csv"
)

MODEL_FILE = (
    Path(__file__).parent
    / "ml_models"
    / "no_show_lgbm_artifact.pkl"
)

RISK_RESULTS_FILE = (
    Path(__file__).parent
    / "data"
    / "no_show_risk_results.csv"
)

PAST_RECORDS_FILE = (
    Path(__file__).parent
    / "data"
    / "Past_records.csv"
)


@st.cache_data
def load_appointments() -> list[dict[str, str]]:
    """Load appointment records without pandas or PyArrow."""

    with DATA_FILE.open(
        mode="r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        appointments = []

        for row in reader:
            cleaned_row = {
                column: (value or "").strip()
                for column, value in row.items()
            }
            appointments.append(cleaned_row)

    return appointments


@st.cache_data
def load_risk_results() -> list[dict[str, str]]:
    """Load already-generated no-show risk results."""

    if not RISK_RESULTS_FILE.exists():
        return []

    with RISK_RESULTS_FILE.open(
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


page = render_header()


# ------------------------------------------------------------------ login

def page_login() -> None:
    st.header("Log in")
    st.caption(
        "Staff access only. Enter your username and password to reach the "
        "appointment and performance pages."
    )

    # a form so Enter submits, and the app does not rerun on every keystroke
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        if check_credentials(username, password):
            st.session_state.logged_in = True
            st.session_state.username = username.strip()
            st.session_state.page = "Home"   # land back on Home
            st.rerun()
        else:
            # deliberately vague: do not reveal which field was wrong
            st.error("Username or password is incorrect. Please try again.")

    st.caption(
        "Prototype note: accounts are stored in users.csv with hashed "
        "passwords. A production system would use a proper user store."
    )


# ------------------------------------------------------------------ pages

def page_home() -> None:
    st.header("Home")

    # ---- Welcome ----
    st.subheader("Welcome")
    st.write(
        "CareMessage AI is a decision-support tool for clinic staff. "
        "It uses a machine-learning model to identify upcoming appointments "
        "at higher risk of being missed, explains the likely reasons in plain "
        "English, and helps staff send a timely, supportive reminder. "
        "Over time, the system collects follow-up data to measure whether "
        "those interventions are working and whether the model treats all "
        "patient groups fairly."
    )

    if not st.session_state.logged_in:
        st.info("Please log in to access all pages.")

    st.divider()

    # ---- What this system does ----
    st.subheader("What this system does")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            "**Predict & flag**  \n"
            "Identifies upcoming appointments with a higher predicted "
            "probability of no-show, so staff can prioritise who to contact."
        )
        st.markdown(
            "**Explain & message**  \n"
            "Explains, in plain English, why an appointment is flagged and "
            "generates a polite, non-judgemental reminder for the patient."
        )
        st.markdown(
            "**Collect follow-up**  \n"
            "Records whether action was taken and whether the patient "
            "attended, building a dataset for ongoing evaluation."
        )
    with col_b:
        st.markdown(
            "**Analyse performance**  \n"
            "Compares predicted risk against actual outcomes and measures "
            "whether interventions improved attendance."
        )
        st.markdown(
            "**Assess fairness**  \n"
            "Checks whether the model performs consistently across patient "
            "groups (age, disability, socioeconomic status)."
        )

    st.divider()

    # ---- User guide ----
    st.subheader("User guide")

    import pandas as pd
    guide_data = {
        "Page": [
            "Appointments",
            "No-show Risk",
            "Explanation & Message",
            "Past Appointment Follow-up",
            "Performance",
            "Fairness & Disclaimer",
        ],
        "What it does": [
            "View upcoming appointments with predicted risk levels.",
            "Run the prediction model and see high-risk appointments.",
            "Read the AI explanation for a flagged appointment and generate a reminder message.",
            "Record whether action was taken and whether the patient attended.",
            "Analyse the effect of interventions and overall prediction accuracy.",
            "Review model fairness across patient groups and read the system disclaimer.",
        ],
    }
    st.dataframe(
        pd.DataFrame(guide_data),
        hide_index=True,
        use_container_width=True,
    )

    # ---- Flowchart 1: staff workflow ----
    st.write("")
    st.markdown("**How to use this system (staff workflow):**")
    st.markdown(
        """
        <style>
        .flow-wrap {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0;
            margin: 8px auto;
            max-width: 480px;
        }
        .flow-box {
            background: #E8EEF4;
            border: 2px solid #005EB8;
            border-radius: 6px;
            padding: 10px 24px;
            text-align: center;
            color: #003087;
            font-size: 14px;
            font-weight: 600;
            width: 100%;
        }
        .flow-arrow {
            font-size: 22px;
            color: #005EB8;
            line-height: 1.2;
            margin: 0;
        }
        </style>
        <div class="flow-wrap">
            <div class="flow-box">1. Log in</div>
            <div class="flow-arrow">↓</div>
            <div class="flow-box">2. Run No-show Risk prediction</div>
            <div class="flow-arrow">↓</div>
            <div class="flow-box">3. Open Appointments to review flags</div>
            <div class="flow-arrow">↓</div>
            <div class="flow-box">4. Go to Explanation &amp; Message<br>for flagged appointments</div>
            <div class="flow-arrow">↓</div>
            <div class="flow-box">5. After appointments:<br>record results in Past Follow-up</div>
            <div class="flow-arrow">↓</div>
            <div class="flow-box">6. Review Performance &amp; Fairness</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ---- Flowchart 2: system lifecycle ----
    st.markdown("**How the system works end-to-end:**")
    st.markdown(
        """
        <style>
        .life-wrap {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0;
            margin: 8px auto;
            max-width: 560px;
            position: relative;
        }
        .life-box {
            border-radius: 6px;
            padding: 10px 20px;
            text-align: center;
            font-size: 13px;
            font-weight: 600;
            width: 100%;
            box-sizing: border-box;
        }
        .life-box.gray { background:#E8E8E8; border:2px solid #888; color:#333; }
        .life-box.blue { background:#E8EEF4; border:2px solid #005EB8; color:#003087; }
        .life-box.teal { background:#E1F5EE; border:2px solid #0F6E56; color:#085041; }
        .life-box.amber { background:#FAEEDA; border:2px solid #854F0B; color:#633806; }
        .life-arrow { font-size:20px; color:#555; line-height:1.2; margin:0; text-align:center; }
        .life-branch { display:flex; gap:16px; width:100%; }
        .life-col { display:flex; flex-direction:column; align-items:center; flex:1; gap:0; }
        .branch-label { font-size:12px; color:#555; font-weight:500; margin-bottom:4px; }
        .feedback-note { font-size:12px; color:#854F0B; text-align:right; width:100%; margin-top:4px; font-style:italic; }
        </style>
        <div class="life-wrap">
            <div class="life-box gray">Historical appointment data</div>
            <div class="life-arrow">↓</div>
            <div class="life-box blue">No-show risk prediction<br><span style="font-size:11px;font-weight:400">Model scores each appointment</span></div>
            <div class="life-arrow">↓</div>
            <div class="life-box gray" style="font-size:13px">Action taken?</div>
            <div class="life-arrow">↙ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ↘</div>
            <div class="life-branch">
                <div class="life-col">
                    <div class="branch-label">Yes</div>
                    <div class="life-box teal">Reminder sent<br><span style="font-size:11px;font-weight:400">Staff intervenes</span></div>
                    <div class="life-arrow">↓</div>
                    <div class="life-box teal">Collect follow-up data<br><span style="font-size:11px;font-weight:400">Did attendance improve?</span></div>
                    <div class="life-arrow">↓</div>
                    <div class="life-box amber">System performance<br>analysis</div>
                </div>
                <div class="life-col">
                    <div class="branch-label">No</div>
                    <div class="life-box gray">No action taken<br><span style="font-size:11px;font-weight:400">Appointment proceeds</span></div>
                    <div class="life-arrow">↓</div>
                    <div class="life-box gray">Collect outcome data<br><span style="font-size:11px;font-weight:400">Was prediction accurate?</span></div>
                    <div class="life-arrow">↓</div>
                    <div class="life-box amber">Prediction performance<br>analysis</div>
                </div>
            </div>
            <div class="feedback-note">↑ Right branch feeds back into historical appointment data</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



# --------------------------------------------------------------- formating helpers
def normalise_column_name(name: str) -> str:
    """Make column names easier to compare."""
    return (
        name.lower()
        .replace("_", "")
        .replace(" ", "")
        .replace("-", "")
    )


def find_column(
    columns: list[str],
    candidates: list[str],
) -> str | None:
    """Find a CSV column using several possible names."""

    normalised_columns = {
        normalise_column_name(column): column
        for column in columns
    }

    for candidate in candidates:
        normalised_candidate = normalise_column_name(candidate)

        if normalised_candidate in normalised_columns:
            return normalised_columns[normalised_candidate]

    return None


def parse_appointment_date(value: str) -> datetime:
    """Convert common appointment date formats into datetime."""

    value = value.strip()

    if not value:
        return datetime.max

    # Handles values such as 2016-04-29T00:00:00Z
    try:
        parsed_date = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        if parsed_date.tzinfo is not None:
            parsed_date = (
                parsed_date
                .astimezone(timezone.utc)
                .replace(tzinfo=None)
            )

        return parsed_date

    except ValueError:
        pass

    possible_formats = [
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y",
        "%d/%m/%Y %H:%M",
        "%m/%d/%Y",
        "%m/%d/%Y %H:%M",
    ]

    for date_format in possible_formats:
        try:
            return datetime.strptime(value, date_format)
        except ValueError:
            continue

    # Invalid or unknown dates appear at the end
    return datetime.max


def format_appointment_date(value: str) -> str:
    """Format the date neatly for the appointment list."""

    parsed_date = parse_appointment_date(value)

    if parsed_date == datetime.max:
        return value if value else "—"

    if parsed_date.hour == 0 and parsed_date.minute == 0:
        return parsed_date.strftime("%d %b %Y")

    return parsed_date.strftime("%d %b %Y, %H:%M")

#---------------------------------------------------------- 

#Appointments page

def page_appointments() -> None:
    st.header("Appointments")
    st.caption("Upcoming patient appointments, ordered by appointment date.")

    try:
        appointments = load_appointments()

    except FileNotFoundError:
        st.error(
            f"Appointment file was not found:\n\n{DATA_FILE}"
        )
        return

    except Exception as error:
        st.error(f"Could not load appointments: {error}")
        return

    if not appointments:
        st.warning("The appointment file contains no patient records.")
        return

    all_columns = list(appointments[0].keys())

    # Automatically identify the appointment-date column
    date_column = find_column(
        all_columns,
        [
            "AppointmentDay",
            "Appointment Date",
            "AppointmentDate",
            "appointment_date",
            "appointment_day",
            "Date",
        ],
    )

    if date_column is None:
        st.error(
            "The appointment-date column could not be identified. "
            f"Available columns: {', '.join(all_columns)}"
        )
        return

    # Find the patient identifier column, if one exists
    patient_column = find_column(
        all_columns,
        [
            "PatientId",
            "Patient ID",
            "patient_id",
            "Patient Name",
            "PatientName",
            "Name",
        ],
    )

    # Sorting appointments chronologically
    appointments = sorted(
        appointments,
        key=lambda appointment: parse_appointment_date(
            appointment.get(date_column, "")
        ),
    )

    display_columns = []

    if patient_column:
        display_columns.append(patient_column)

    display_columns.append(date_column)

    for column in all_columns:
        if (
            column not in display_columns
            and len(display_columns) < 5
        ):
            display_columns.append(column)

    rows_per_page = 50

    total_patients = len(appointments)
    total_pages = max(
        1,
        math.ceil(total_patients / rows_per_page),
    )

    if "appointments_page_number" not in st.session_state:
        st.session_state.appointments_page_number = 0

    if st.session_state.appointments_page_number >= total_pages:
        st.session_state.appointments_page_number = total_pages - 1

    current_page = st.session_state.appointments_page_number

    start_position = current_page * rows_per_page
    end_position = min(
        start_position + rows_per_page,
        total_patients,
    )

    current_appointments = appointments[
        start_position:end_position
    ]

    st.write(
        f"Showing **{start_position + 1}–{end_position}** "
        f"of **{total_patients} patients**"
    )

    column_widths = [0.45] + [1.5] * len(display_columns)

    # Table heading
    heading_cells = st.columns(
        column_widths,
        gap="small",
    )

    heading_cells[0].markdown("**No.**")

    for cell, column_name in zip(
        heading_cells[1:],
        display_columns,
    ):
        cell.markdown(f"**{column_name}**")

    with st.container(
        height=480,
        border=True,
    ):
        for row_number, appointment in enumerate(
            current_appointments,
            start=start_position + 1,
        ):
            row_cells = st.columns(
                column_widths,
                gap="small",
            )

            row_cells[0].caption(str(row_number))

            for cell, column_name in zip(
                row_cells[1:],
                display_columns,
            ):
                value = appointment.get(column_name, "")

                if column_name == date_column:
                    value = format_appointment_date(value)

                cell.caption(value if value else "—")

    # Pagination
    previous_column, page_column, next_column = st.columns(
        [1, 2, 1]
    )

    with previous_column:
        previous_clicked = st.button(
            "← Previous",
            disabled=current_page == 0,
            key="appointments_previous",
            use_container_width=True,
        )

    with page_column:
        st.markdown(
            f"<p style='text-align:center;'>"
            f"<strong>Page {current_page + 1} "
            f"of {total_pages}</strong>"
            f"</p>",
            unsafe_allow_html=True,
        )

    with next_column:
        next_clicked = st.button(
            "Next →",
            disabled=current_page >= total_pages - 1,
            key="appointments_next",
            use_container_width=True,
        )

    if previous_clicked:
        st.session_state.appointments_page_number -= 1
        st.rerun()

    if next_clicked:
        st.session_state.appointments_page_number += 1
        st.rerun()

#-------------------------------------------------------------- no-show risk

def page_no_show_risk() -> None:
    st.header("No-show Risk")

    st.caption(
        "Patients predicted to be at risk of missing "
        "their appointment."
    )
    if "risk_prediction_completed" not in st.session_state:
        st.session_state.risk_prediction_completed = False

    run_prediction = st.button(
        "Run No-show Risk Prediction",
        type="primary",
        use_container_width=True,
    )

    if run_prediction:
        prediction_script = (
            Path(__file__).parent
            / "generate_risk_results.py"
        )

        # Prevent an old CSV from being mistaken for new results
        if RISK_RESULTS_FILE.exists():
            RISK_RESULTS_FILE.unlink()

        load_risk_results.clear()
        st.session_state.risk_prediction_completed = False

        with st.spinner(
            "Preprocessing appointments, running LightGBM "
            "and calculating patient-level explanations..."
        ):
            completed_process = subprocess.run(
                [
                    sys.executable,
                    str(prediction_script),
                ],
                cwd=Path(__file__).parent,
                capture_output=True,
                text=True,
            )

        if completed_process.returncode != 0:
            st.error("The prediction process failed.")

            if completed_process.stdout:
                st.code(
                    completed_process.stdout,
                    language="text",
                )

            if completed_process.stderr:
                st.code(
                    completed_process.stderr,
                    language="text",
                )

            return

        if not RISK_RESULTS_FILE.exists():
            st.error(
                "The model process finished, but no result "
                "file was created."
            )
            return

        # Confirm the newly created CSV includes explanations
        with RISK_RESULTS_FILE.open(
            mode="r",
            newline="",
            encoding="utf-8-sig",
        ) as result_file:
            result_reader = csv.DictReader(result_file)
            result_columns = result_reader.fieldnames or []

        if "top_risk_explanation" not in result_columns:
            st.error(
                "The new result file does not contain the "
                "'top_risk_explanation' column. Make sure the "
                "updated generate_risk_results.py is saved."
            )
            return

        load_risk_results.clear()
        st.session_state.risk_prediction_completed = True

        st.success(
            "Prediction and patient-level explanation "
            "completed successfully."
        )

    if not st.session_state.risk_prediction_completed:
        st.info(
            "Click **Run No-show Risk Prediction** "
            "to analyse the appointment records."
        )
        return

    if not RISK_RESULTS_FILE.exists():
        st.warning(
            "No prediction results have been generated yet."
        )

        st.code(
            "python generate_risk_results.py",
            language="bash",
        )

        return

    try:
        high_risk_patients = load_risk_results()
        

    except Exception as error:
        st.error(
            f"Could not load prediction results: {error}"
        )
        return
    
    high_risk_patients = sorted(
        high_risk_patients,
        key=lambda patient: (
            parse_appointment_date(
                patient.get("appointment_date", "")
            ),
            patient.get("appointment_time", ""),
        ),
    )

    if not high_risk_patients:
        st.success(
            "No patients met the current no-show-risk "
            "threshold."
        )
        return

    all_high_risk_patients = high_risk_patients

    high_risk_patients = render_risk_list_controls(
        all_high_risk_patients,
        parse_date=parse_appointment_date,
    )

    if not high_risk_patients:
        st.info(
            "No flagged patients match the current worklist filters. "
            "Adjust the search, specialty, or minimum-risk setting."
        )

        render_no_show_risk_visualisations(
            all_high_risk_patients
        )
        return

    st.caption(
        "Use the controls above to prioritise the patients who "
        "need staff review first."
    )

    column_widths = [
        0.40,
        1.05,
        1.05,
        1.05,
        0.70,
        1.10,
        1.80,
        0.80,
    ]

    headings = [
        "No.",
        "Appointment ID",
        "Patient ID",
        "Date",
        "Time",
        "Specialty",
        "Top contributing factor",
        "Risk",
    ]

    header_cells = st.columns(
        column_widths,
        gap="small",
    )

    for cell, heading in zip(
        header_cells,
        headings,
    ):
        cell.markdown(f"**{heading}**")

    with st.container(
        height=500,
        border=True,
    ):
        for number, patient in enumerate(
            high_risk_patients,
            start=1,
        ):
            row_cells = st.columns(
                column_widths,
                gap="small",
            )

            probability_text = patient.get(
                "no_show_probability",
                "0",
            )

            try:
                probability = float(probability_text)
                risk_display = f"{probability:.1%}"
            except ValueError:
                risk_display = probability_text

            row_cells[0].caption(str(number))

            row_cells[1].caption(
                patient.get(
                    "appointment_id",
                    "—",
                )
                or "—"
            )

            row_cells[2].caption(
                patient.get(
                    "demo_patient_id",
                    "—",
                )
                or "—"
            )

            row_cells[3].caption(
                patient.get(
                    "appointment_date",
                    "—",
                )
                or "—"
            )

            row_cells[4].caption(
                patient.get(
                    "appointment_time",
                    "—",
                )
                or "—"
            )

            
            row_cells[5].caption(
                patient.get(
                    "specialty",
                    "—",
                )
                or "—"
            )


            #patient's strongest positive risk factor
            top_factor = (
                patient.get(
                    "top_risk_explanation",
                    "Not available",
                )
                or "Not available"
            )

            row_cells[6].caption(top_factor)


            row_cells[7].markdown(
                f"**{risk_display}**"
            )
    # Optional module: this is a no-op until
    # no_show_risk_visuals.py is added to the project.
    render_no_show_risk_visualisations(
        all_high_risk_patients
    )


#--------------------------------------------------------- explanation & message

def page_explanation() -> None:
    st.header("Explanation & Message")

    st.caption(
        "Review a flagged appointment, inspect the strongest model "
        "contributor, and ask Gemini to draft a supportive reminder."
    )

    # The risk prediction must be run before this page can work.
    if not RISK_RESULTS_FILE.exists():
        st.warning(
            "No risk results are available. Open **No-show Risk** and "
            "run the prediction first."
        )
        return

    try:
        risk_results = load_risk_results()

    except Exception as error:
        st.error(f"Could not load prediction results: {error}")
        return

    if not risk_results:
        st.info(
            "The latest prediction run did not flag any patients at the "
            "current threshold."
        )
        return

    def probability_value(
        patient: dict[str, str],
    ) -> float:
        """Safely convert the saved risk probability to a float."""

        try:
            return float(
                patient.get(
                    "no_show_probability",
                    "0",
                )
                or 0
            )

        except ValueError:
            return 0.0

    # Show the highest-risk patients first.
    risk_results = sorted(
        risk_results,
        key=probability_value,
        reverse=True,
    )

    def patient_label(index: int) -> str:
        """Build the text shown in the patient select box."""

        patient = risk_results[index]

        patient_id = (
            patient.get(
                "demo_patient_id",
                "Unknown patient",
            )
            or "Unknown patient"
        )

        appointment_date = (
            patient.get(
                "appointment_date",
                "Unknown date",
            )
            or "Unknown date"
        )

        probability = probability_value(patient)

        return (
            f"{patient_id} | {appointment_date} | "
            f"predicted risk {probability:.1%}"
        )

    selected_index = st.selectbox(
        "Select a flagged patient",
        options=list(range(len(risk_results))),
        format_func=patient_label,
        key="explanation_patient_index",
    )

    patient = risk_results[selected_index]

    selected_patient_key = (
        patient.get("appointment_id")
        or patient.get("demo_patient_id")
        or str(selected_index)
    )

    # Clear the previous patient's generated message when
    # another patient is selected.
    if (
        st.session_state.get(
            "ai_draft_patient_key"
        )
        != selected_patient_key
    ):
        st.session_state.ai_draft_patient_key = (
            selected_patient_key
        )

        st.session_state.pop(
            "ai_staff_rationale",
            None,
        )

        st.session_state.pop(
            "ai_patient_message",
            None,
        )

        st.session_state.pop(
            "ai_generation_model",
            None,
        )

        st.session_state.pop(
            "ai_message_approved",
            None,
        )

    probability = probability_value(patient)

    risk_level = (
        patient.get(
            "risk_level",
            "High Risk",
        )
        or "High Risk"
    )

    top_explanation = (
        patient.get(
            "top_risk_explanation",
            "Not available",
        )
        or "Not available"
    )

    appointment_date = (
        patient.get(
            "appointment_date",
            "Not available",
        )
        or "Not available"
    )

    appointment_time = (
        patient.get(
            "appointment_time",
            "Not available",
        )
        or "Not available"
    )

    specialty = (
        patient.get(
            "specialty",
            "Not available",
        )
        or "Not available"
    )

    # ----------------------------------------------------------
    # PATIENT RISK SUMMARY
    # ----------------------------------------------------------

    st.subheader("Patient risk summary")

    patient_column, appointment_column, risk_column = (
        st.columns(3)
    )

    with patient_column:
        st.metric(
            "Patient ID",
            patient.get(
                "demo_patient_id",
                "—",
            )
            or "—",
        )

    with appointment_column:
        st.metric(
            "Appointment",
            format_appointment_date(
                appointment_date
            ),
        )

        st.caption(
            f"Time: {appointment_time}"
        )

    with risk_column:
        st.metric(
            "Predicted no-show risk",
            f"{probability:.1%}",
        )

        st.caption(risk_level)

    st.markdown(
        f"**Specialty:** {specialty}"
    )

    st.info(
        "Strongest positive model contributor: "
        f"**{top_explanation}**"
    )

    st.caption(
        "This factor is a model contribution, not a confirmed "
        "reason the patient will miss the appointment and not "
        "proof of causation."
    )

    with st.expander(
        "Information shared with Gemini"
    ):
        st.write(
            "The generator receives the risk category, top model "
            "contributor, appointment date, appointment time, and "
            "specialty. It does not receive the patient ID, date "
            "of birth, or the full appointment record."
        )

    # ----------------------------------------------------------
    # GENERATE THE MESSAGE
    # ----------------------------------------------------------

    generate_clicked = st.button(
        "Generate staff rationale and patient message",
        type="primary",
        use_container_width=True,
    )

    if generate_clicked:
        st.session_state.pop(
            "ai_message_approved",
            None,
        )

        with st.spinner(
            "Generating a draft for staff review..."
        ):
            try:
                draft = generate_message_draft(
                    risk_level=risk_level,
                    top_explanation=top_explanation,
                    top_feature=patient.get(
                        "top_risk_feature",
                        "",
                    ),
                    appointment_date=appointment_date,
                    appointment_time=appointment_time,
                    specialty=specialty,
                )

            except GeminiConfigurationError as error:
                st.error(str(error))

                st.code(
                    'GEMINI_API_KEY = "your-api-key"\n'
                    'GEMINI_MODEL = "gemini-3.6-flash"',
                    language="toml",
                )

            except GeminiGenerationError as error:
                st.error(
                    "Gemini could not generate the draft: "
                    f"{error}"
                )

            except Exception as error:
                st.error(
                    "Unexpected message-generation error: "
                    f"{error}"
                )

            else:
                st.session_state.ai_staff_rationale = (
                    draft.staff_rationale
                )

                st.session_state.ai_patient_message = (
                    draft.patient_message
                )

                st.session_state.ai_generation_model = (
                    draft.model_name
                )

    staff_rationale = st.session_state.get(
        "ai_staff_rationale"
    )

    patient_message = st.session_state.get(
        "ai_patient_message"
    )

    if (
        not staff_rationale
        or patient_message is None
    ):
        st.info(
            "Select a patient and generate a draft. The result "
            "will remain editable until another patient is selected."
        )
        return

    # ----------------------------------------------------------
    # DISPLAY AND EDIT THE GENERATED CONTENT
    # ----------------------------------------------------------

    st.divider()

    st.subheader(
        "AI-generated staff rationale"
    )

    st.write(staff_rationale)

    generation_model = st.session_state.get(
        "ai_generation_model"
    )

    if generation_model:
        st.caption(
            f"Generated with {generation_model}."
        )

    st.subheader(
        "Suggested patient message"
    )

    st.caption(
        "Review and edit this draft before using it. The message "
        "should not mention the risk score or the model's "
        "contributing factor."
    )

    edited_message = st.text_area(
        "Editable message",
        key="ai_patient_message",
        height=170,
    )

    character_count = len(
        edited_message
    )

    st.caption(
        f"{character_count} characters"
    )

    approve_clicked = st.button(
        "Approve message",
        disabled=not edited_message.strip(),
        use_container_width=True,
    )

    if approve_clicked:
        st.session_state.ai_message_approved = True

        st.success(
            "Message approved in this prototype. No SMS service "
            "is connected, so no message has actually been sent."
        )

    if st.session_state.get(
        "ai_message_approved"
    ):
        patient_id = (
            patient.get(
                "demo_patient_id",
                "the selected patient",
            )
            or "the selected patient"
        )

        st.caption(
            f"Approved draft for {patient_id}."
        )




#--------------------------------------------------------- performance



@st.cache_data
def load_past_records() -> list[dict[str, str]]:
    """Load past appointment records with follow-up outcomes."""

    if not PAST_RECORDS_FILE.exists():
        return []

    with PAST_RECORDS_FILE.open(
        mode="r", newline="", encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)
        return [
            {col: (val or "").strip() for col, val in row.items()}
            for row in reader
        ]


def _make_ring_chart(
    show_count: int,
    noshow_count: int,
    title: str,
    highlight_show: bool = True,
) -> go.Figure:
    """Create a donut (ring) chart for show vs no-show."""

    total = show_count + noshow_count
    if total == 0:
        show_pct = 0
        noshow_pct = 0
    else:
        show_pct = show_count / total * 100
        noshow_pct = noshow_count / total * 100

    # NHS blue for the highlighted slice, muted gray for the other
    if highlight_show:
        colors = ["#005EB8", "#D4D4D4"]
        pull = [0.05, 0]
    else:
        colors = ["#D4D4D4", "#005EB8"]
        pull = [0, 0.05]

    fig = go.Figure(data=[go.Pie(
        labels=["Show", "No-show"],
        values=[show_count, noshow_count],
        hole=0.5,
        marker=dict(colors=colors),
        pull=pull,
        textinfo="percent",
        text=[
            f"{v/total*100:.0f}%" if total > 0 and v > 0 else ""
            for v in [show_count, noshow_count]
        ],
        textfont=dict(size=13),
        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
    )])

    fig.update_layout(
        title=dict(text=title, font=dict(size=15), x=0.5, xanchor="center"),
        showlegend=True,
        margin=dict(t=50, b=20, l=20, r=20),
        height=280,
    )

    return fig





def page_performance() -> None:
    st.header("Performance")

    # Load data
    past_records = load_past_records()

    if not past_records:
        st.warning("No past appointment records found.")
        return

    # --- Time range toggle ---
    if "perf_range" not in st.session_state:
        st.session_state.perf_range = "year"

    st.write("")
    range_left, range_right, range_spacer = st.columns([1, 1, 4])

    with range_left:
        if st.button(
            "Last quarter",
            type="primary" if st.session_state.perf_range == "quarter" else "secondary",
            use_container_width=True,
        ):
            st.session_state.perf_range = "quarter"
            st.rerun()

    with range_right:
        if st.button(
            "Last 12 months",
            type="primary" if st.session_state.perf_range == "year" else "secondary",
            use_container_width=True,
        ):
            st.session_state.perf_range = "year"
            st.rerun()

    # Filter by selected range
    q2_months = {"apr", "may", "jun"}

    if st.session_state.perf_range == "quarter":
        filtered = [
            r for r in past_records
            if r.get("appointment_month", "").lower() in q2_months
            and r.get("appointment_year", "").strip() == "2026"
        ]
        range_label = "Q2 2026"
    else:
        filtered = [
            r for r in past_records
            if (r.get("appointment_year", "").strip() == "2026")
            or (r.get("appointment_year", "").strip() == "2025"
                and r.get("appointment_month", "").lower() in {"jul", "july", "aug", "august", "sept", "september", "oct", "october", "nov", "november", "dec", "december"})
        ]
        range_label = "2025 Q3 – 2026 Q2"

    if not filtered:
        st.warning(f"No records found for {range_label}.")
        return

    st.caption(f"Showing data for **{range_label}** · {len(filtered)} appointments")

    # Split by action
    action_group = [r for r in filtered if r.get("action") == "Action"]
    no_action_group = [r for r in filtered if r.get("action") == "No action"]

    # ---- Section 1: Action taken ----
    st.divider()
    st.subheader("Appointments where action was taken")
    st.caption("Did the intervention improve attendance?")

    if action_group:
        st.write(f"**{len(action_group)}** appointments")

        pred_show = sum(1 for r in action_group if r["pred_show"] == "Show")
        pred_noshow = sum(1 for r in action_group if r["pred_show"] == "No_show")
        act_show = sum(1 for r in action_group if r["act_show"] == "Show")
        act_noshow = sum(1 for r in action_group if r["act_show"] == "No_show")

        col_pred, col_actual = st.columns(2)

        with col_pred:
            fig = _make_ring_chart(
                pred_show, pred_noshow,
                "Predicted",
                highlight_show=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_actual:
            fig = _make_ring_chart(
                act_show, act_noshow,
                "Actual",
                highlight_show=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Highlight the improvement
        if pred_noshow > 0 and act_show > 0:
            pred_noshow_pct = pred_noshow / len(action_group) * 100
            actual_show_pct = act_show / len(action_group) * 100
            st.success(
                f"Of {pred_noshow} appointments predicted to no-show, "
                f"**{act_show} ({actual_show_pct:.0f}%)** actually attended "
                f"after intervention."
            )
    else:
        st.info("No appointments with action taken in this period.")

    # ---- Section 2: No action taken ----
    st.divider()
    st.subheader("Appointments where no action was taken")
    st.caption("How accurate was the prediction?")

    if no_action_group:
        st.write(f"**{len(no_action_group)}** appointments")

        pred_show = sum(1 for r in no_action_group if r["pred_show"] == "Show")
        pred_noshow = sum(1 for r in no_action_group if r["pred_show"] == "No_show")
        act_show = sum(1 for r in no_action_group if r["act_show"] == "Show")
        act_noshow = sum(1 for r in no_action_group if r["act_show"] == "No_show")

        col_pred, col_actual = st.columns(2)

        with col_pred:
            fig = _make_ring_chart(
                pred_show, pred_noshow,
                "Predicted",
                highlight_show=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_actual:
            fig = _make_ring_chart(
                act_show, act_noshow,
                "Actual",
                highlight_show=True,
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No appointments without action in this period.")

    # ---- Section 3: Confusion matrix ----
   


def page_fairness() -> None:
    st.header("Fairness & Disclaimer")

    # ---- load data ----
    past_records = load_past_records()

    # ---- helpers ----
    def age_band(age_str: str) -> str:
        try:
            a = int(age_str)
        except (ValueError, TypeError):
            return "Unknown"
        if a < 12:   return "Under 12"
        elif a <= 20: return "12–20"
        elif a <= 30: return "21–30"
        elif a <= 40: return "31–40"
        elif a <= 50: return "41–50"
        elif a <= 60: return "51–60"
        else:         return "Over 60"

    AGE_ORDER = ["Under 12", "12–20", "21–30", "31–40", "41–50", "51–60", "Over 60"]

    def fairness_stats(
        records: list[dict[str, str]],
        group_key: str,
        group_order: list[str] | None = None,
    ) -> dict:
        """
        For each group value, compute:
          - pred_noshow_pct  : % predicted No_show
          - act_noshow_pct   : % actual No_show
          - improvement_pp   : actual show rate minus predicted show rate (action group only)
          - n                : total count
        """
        from collections import defaultdict
        buckets: dict[str, list] = defaultdict(list)
        for r in records:
            key = r.get(group_key, "Unknown") or "Unknown"
            buckets[key].append(r)

        result = {}
        order = group_order if group_order else sorted(buckets.keys())
        for grp in order:
            rows = buckets.get(grp, [])
            n = len(rows)
            if n == 0:
                result[grp] = dict(
                    pred_noshow_pct=0, act_noshow_pct=0,
                    improvement_pp=None, n=0,
                )
                continue
            pred_noshow = sum(1 for r in rows if r.get("pred_show") == "No_show")
            act_noshow  = sum(1 for r in rows if r.get("act_show")  == "No_show")
            # improvement: among action-taken rows only
            action_rows = [r for r in rows if r.get("action") == "Action"]
            if action_rows:
                pred_ns_action = sum(1 for r in action_rows if r.get("pred_show") == "No_show")
                act_show_action = sum(1 for r in action_rows if r.get("act_show") == "Show")
                # improvement = (actual show among predicted no-show) / (predicted no-show)
                imp = (act_show_action / pred_ns_action * 100) if pred_ns_action else None
            else:
                imp = None
            result[grp] = dict(
                pred_noshow_pct = pred_noshow / n * 100,
                act_noshow_pct  = act_noshow  / n * 100,
                improvement_pp  = imp,
                n               = n,
            )
        return result

    def make_fairness_chart(
        stats: dict,
        title: str,
        order: list[str],
    ) -> go.Figure:
        groups      = [g for g in order if stats.get(g, {}).get("n", 0) > 0]
        pred_vals   = [stats[g]["pred_noshow_pct"]  for g in groups]
        act_vals    = [stats[g]["act_noshow_pct"]   for g in groups]
        ns          = [stats[g]["n"]                for g in groups]
        imps        = [stats[g]["improvement_pp"]   for g in groups]

        fig = go.Figure()

        # Predicted no-show — lighter blue
        fig.add_trace(go.Bar(
            name="Predicted no-show %",
            x=groups,
            y=pred_vals,
            marker_color="#85B7EB",
            text=[f"{v:.0f}%" for v in pred_vals],
            textposition="outside",
            width=0.35,
            offset=-0.2,
        ))

        # Actual no-show — NHS blue
        fig.add_trace(go.Bar(
            name="Actual no-show %",
            x=groups,
            y=act_vals,
            marker_color="#005EB8",
            text=[f"{v:.0f}%" for v in act_vals],
            textposition="outside",
            width=0.35,
            offset=0.05,
        ))


        # n labels below x axis
        fig.update_layout(
            title=dict(text=title, font=dict(size=15), x=0.5, xanchor="center"),
            yaxis=dict(
                title="No-show rate (%)",
                range=[0, 100],
                ticksuffix="%",
            ),
            xaxis=dict(title=""),
            barmode="overlay",
            legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"),
            margin=dict(t=60, b=80, l=50, r=20),
            height=380,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.update_xaxes(
            ticktext=[f"{g}<br><span style='font-size:10px'>n={stats[g]['n']}</span>"
                      for g in groups],
            tickvals=groups,
        )
        return fig

    # ---- Fairness section ----
    st.subheader("Fairness")
    st.write(
        "The charts below compare the model's predicted no-show rate "
        "against the actual no-show rate for each patient group. "
        "A large gap between the two bars suggests the model may be "
        "over- or under-estimating risk for that group."
    )

    if not past_records:
        st.warning("No follow-up records found.")
    else:
        # Age band chart
        age_stats = fairness_stats(past_records, "age",
                                   group_order=None)
        # rebuild with age_band mapping
        from collections import defaultdict
        age_buckets: dict[str, list] = defaultdict(list)
        for r in past_records:
            age_buckets[age_band(r.get("age", ""))].append(r)

        age_stats_banded: dict = {}
        for grp in AGE_ORDER:
            rows = age_buckets.get(grp, [])
            n = len(rows)
            if n == 0:
                age_stats_banded[grp] = dict(
                    pred_noshow_pct=0, act_noshow_pct=0,
                    improvement_pp=None, n=0)
                continue
            pred_ns = sum(1 for r in rows if r.get("pred_show") == "No_show")
            act_ns  = sum(1 for r in rows if r.get("act_show")  == "No_show")
            action_rows = [r for r in rows if r.get("action") == "Action"]
            if action_rows:
                pred_ns_a = sum(1 for r in action_rows if r.get("pred_show") == "No_show")
                act_sh_a  = sum(1 for r in action_rows if r.get("act_show")  == "Show")
                imp = (act_sh_a / pred_ns_a * 100) if pred_ns_a else None
            else:
                imp = None
            age_stats_banded[grp] = dict(
                pred_noshow_pct=pred_ns / n * 100,
                act_noshow_pct =act_ns  / n * 100,
                improvement_pp =imp,
                n=n,
            )

        fig_age = make_fairness_chart(
            age_stats_banded,
            "No-show rate by age group",
            AGE_ORDER,
        )
        st.plotly_chart(fig_age, use_container_width=True)

        # Disability chart
        dis_stats = {}
        dis_order = ["intellectual", "motor"]
        from collections import defaultdict as _dd
        dis_buckets: dict[str, list] = _dd(list)
        for r in past_records:
            dis_buckets[(r.get("disability") or "Unknown").lower()].append(r)

        for grp in dis_order:
            rows = dis_buckets.get(grp, [])
            n = len(rows)
            if n == 0:
                dis_stats[grp] = dict(
                    pred_noshow_pct=0, act_noshow_pct=0,
                    improvement_pp=None, n=0)
                continue
            pred_ns = sum(1 for r in rows if r.get("pred_show") == "No_show")
            act_ns  = sum(1 for r in rows if r.get("act_show")  == "No_show")
            action_rows = [r for r in rows if r.get("action") == "Action"]
            if action_rows:
                pred_ns_a = sum(1 for r in action_rows if r.get("pred_show") == "No_show")
                act_sh_a  = sum(1 for r in action_rows if r.get("act_show")  == "Show")
                imp = (act_sh_a / pred_ns_a * 100) if pred_ns_a else None
            else:
                imp = None
            dis_stats[grp] = dict(
                pred_noshow_pct=pred_ns / n * 100,
                act_noshow_pct =act_ns  / n * 100,
                improvement_pp =imp,
                n=n,
            )

        dis_labels = {"intellectual": "Intellectual disability",
                      "motor": "Motor disability"}
        dis_stats_labelled = {dis_labels[k]: v for k, v in dis_stats.items()}

        fig_dis = make_fairness_chart(
            dis_stats_labelled,
            "No-show rate by disability type",
            [dis_labels[k] for k in dis_order],
        )
        st.plotly_chart(fig_dis, use_container_width=True)

        st.caption(
            "Charts include all follow-up records regardless of whether "
            "action was taken."
        )

        st.caption(
            "Note: this dataset primarily serves children and adolescents "
            "(Under 12 n=96, 12–20 n=66). Age bands with fewer than 10 "
            "records should be interpreted with caution."
        )

    st.divider()

    # ---- Disclaimer ----
    st.subheader("Disclaimer")

    st.markdown(
        "**This system is a decision-support tool only.**\n\n"
        "CareMessage AI estimates the likelihood that a patient may miss "
        "an appointment. Its outputs — risk scores, explanations, and "
        "suggested messages — are intended to assist staff in prioritising "
        "their workload. They do not constitute clinical advice and must "
        "not be used as the sole basis for any decision affecting patient care."
    )

    st.markdown(
        "**Predictions may be wrong.** The model cannot account for "
        "individual circumstances not captured in the data, and its "
        "performance will vary across patient groups (see Fairness section "
        "above). No patient should be treated differently on the basis of "
        "a risk score alone."
    )

    st.markdown(
        "**Data scope.** This prototype uses two datasets: the original "
        "[Medical Appointments No-Show dataset (Salazar, 2023, Mendeley Data)]"
        "(https://data.mendeley.com/datasets/wm6w2fvkfj/1) for model "
        "training, and a dummy follow-up dataset derived from it for "
        "demonstration purposes. A production deployment would require "
        "data governance approval, a DPIA under UK GDPR, and information "
        "governance sign-off before any real patient data could be used."
    )

    st.markdown(
        "**Limitations.** This is a prototype. A production system would "
        "require connection to a live clinical database, model retraining "
        "on local data, integration with organisational authentication, "
        "and clinical safety assessment under DCB0129/DCB0160."
    )

    st.markdown(
        "**Human oversight is mandatory.** All decisions remain the "
        "responsibility of clinical and administrative staff. The system "
        "provides a recommendation; accountability lies with the person "
        "acting on it."
    )


# --------------------------------------------------------- follow-up

FOLLOWUP_FILE = (
    Path(__file__).parent / "data" / "Follow_up_page_records.csv"
)


@st.cache_data
def load_followup_records() -> list[dict[str, str]]:
    """Load past appointment records for follow-up tracking."""

    if not FOLLOWUP_FILE.exists():
        return []

    with FOLLOWUP_FILE.open(
        mode="r", newline="", encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)
        return [
            {col: (val or "").strip() for col, val in row.items()}
            for row in reader
        ]


def _init_followup_state() -> None:
    """Set up session state for follow-up selections."""
    if "followup_actions" not in st.session_state:
        st.session_state.followup_actions = {}
    if "followup_outcomes" not in st.session_state:
        st.session_state.followup_outcomes = {}
    if "followup_submitted" not in st.session_state:
        st.session_state.followup_submitted = set()


def page_followup() -> None:
    st.header("Past Appointment Follow-up")
    st.caption(
        "Review past appointments and record whether action was taken "
        "and whether the patient attended."
    )

    _init_followup_state()

    try:
        all_records = load_followup_records()
    except Exception as error:
        st.error(f"Could not load follow-up records: {error}")
        return

    if not all_records:
        st.warning("No follow-up records found.")
        return

    # Use the row's position in the file as a stable unique id, so that
    # duplicate or blank appointment_id values can't collide.
    indexed_records = list(enumerate(all_records))

    # Keep only rows that haven't been submitted yet
    records = [
        (idx, rec) for idx, rec in indexed_records
        if idx not in st.session_state.followup_submitted
    ]

    if not records:
        st.success(
            "All past appointments have been reviewed. "
            "Nothing left to follow up."
        )
        return

    # Submit button at the top
    if st.button(
        "Submit completed reviews",
        type="primary",
        use_container_width=True,
    ):
        newly_submitted = [
            idx for idx, _ in records
            if idx in st.session_state.followup_actions
            and idx in st.session_state.followup_outcomes
        ]

        if newly_submitted:
            st.session_state.followup_submitted.update(newly_submitted)
            for idx in newly_submitted:
                st.session_state.followup_actions.pop(idx, None)
                st.session_state.followup_outcomes.pop(idx, None)
            st.rerun()
        else:
            st.warning(
                "No rows are ready to submit. Each row needs both "
                "an action choice and an outcome choice."
            )

    st.write(f"**{len(records)}** appointments awaiting review")
    st.write("")

    # Column header row
    col_widths = [0.4, 1.0, 1.0, 1.0, 0.7, 1.0, 1.6, 1.6]
    headers = [
        "No.", "Appointment ID", "Patient ID", "Date",
        "Time", "Specialty", "Action", "Outcome",
    ]
    header_cells = st.columns(col_widths, gap="small")
    for cell, heading in zip(header_cells, headers):
        cell.markdown(f"**{heading}**")

    # Scrollable container for the rows
    with st.container(height=500, border=True):
        for display_number, (idx, record) in enumerate(records, start=1):
            row_cells = st.columns(col_widths, gap="small")

            row_cells[0].caption(str(display_number))
            row_cells[1].caption(record.get("appointment_id", "—") or "—")
            row_cells[2].caption(record.get("demo_patient_id", "—") or "—")
            row_cells[3].caption(record.get("appointment_date", "—") or "—")
            row_cells[4].caption(record.get("appointment_time", "—") or "—")
            row_cells[5].caption(record.get("specialty", "—") or "—")

            # --- Action toggle: Taken / Not taken ---
            current_action = st.session_state.followup_actions.get(idx)
            with row_cells[6]:
                a_left, a_right = st.columns(2, gap="small")
                with a_left:
                    if st.button(
                        "Taken",
                        key=f"act_taken_{idx}",
                        type="primary" if current_action == "taken" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.followup_actions[idx] = "taken"
                        st.rerun()
                with a_right:
                    if st.button(
                        "Not taken",
                        key=f"act_not_{idx}",
                        type="primary" if current_action == "not_taken" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.followup_actions[idx] = "not_taken"
                        st.rerun()

            # --- Outcome toggle: Show / No-show ---
            current_outcome = st.session_state.followup_outcomes.get(idx)
            with row_cells[7]:
                o_left, o_right = st.columns(2, gap="small")
                with o_left:
                    if st.button(
                        "Show",
                        key=f"out_show_{idx}",
                        type="primary" if current_outcome == "show" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.followup_outcomes[idx] = "show"
                        st.rerun()
                with o_right:
                    if st.button(
                        "No-show",
                        key=f"out_noshow_{idx}",
                        type="primary" if current_outcome == "no_show" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.followup_outcomes[idx] = "no_show"
                        st.rerun()

    # Summary of what will be submitted
    ready_count = sum(
        1 for idx, _ in records
        if idx in st.session_state.followup_actions
        and idx in st.session_state.followup_outcomes
    )
    st.caption(
        f"{ready_count} of {len(records)} rows have both action and "
        f"outcome selected — these will be removed on submit."
    )


# ------------------------------------------------------------------ router
PAGE_BODIES = {
    "Home": page_home,
    "Appointments": page_appointments,
    "No-show Risk": page_no_show_risk,
    "Explanation & Message": page_explanation,
    "Past Appointment Follow-up": page_followup,
    "Performance": page_performance,
    "Fairness & Disclaimer": page_fairness,
    LOGIN_PAGE: page_login,
}

# Detect when the user enters a different page
previous_page = st.session_state.get("_previous_page")

if page != previous_page:
    # Each time the user enters No-show Risk,
    # require a fresh button click.
    if page == "No-show Risk":
        st.session_state.risk_prediction_completed = False
        load_risk_results.clear()

    st.session_state._previous_page = page


PAGE_BODIES[page]()
