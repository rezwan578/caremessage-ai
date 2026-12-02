"""Gemini-backed explanation and reminder generation for CareMessage AI.

Only the minimum context needed for drafting is sent to Gemini. The patient
identifier and full appointment record are intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any



import streamlit as st

try:
    from google import genai
    from google.genai import types
except ImportError as import_error:  # Keeps the rest of the app usable.
    genai = None
    types = None
    _GENAI_IMPORT_ERROR: Exception | None = import_error
else:
    _GENAI_IMPORT_ERROR = None


DEFAULT_MODEL = "gemini-3.6-flash"


class GeminiConfigurationError(RuntimeError):
    """Raised when the Gemini package or API key is unavailable."""


class GeminiGenerationError(RuntimeError):
    """Raised when Gemini returns an unusable response."""


@dataclass(frozen=True)
class MessageDraft:
    """Structured output returned to the Streamlit page."""

    staff_rationale: str
    patient_message: str
    model_name: str




def _read_streamlit_secret(name: str) -> str:
    """Read a Streamlit secret without failing when no secrets file exists."""

    try:
        value: Any = st.secrets.get(name, "")
    except (FileNotFoundError, RuntimeError):
        return ""

    return str(value).strip() if value is not None else ""


def _get_api_key() -> str:
    """Resolve the API key from Streamlit secrets or environment variables."""

    return (
        _read_streamlit_secret("GEMINI_API_KEY")
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


def _get_model_name() -> str:
    """Allow the model to be changed without editing application code."""

    return (
        _read_streamlit_secret("GEMINI_MODEL")
        or os.getenv("GEMINI_MODEL", "").strip()
        or DEFAULT_MODEL
    )


def _normalise_context(value: str, fallback: str = "Not available") -> str:
    value = (value or "").strip()
    return value if value else fallback


def _get_supportive_focus(
    top_feature: str,
) -> str:
    """
    Convert the patient's top model feature into a safe,
    actionable communication focus.

    The raw predictor is not shown to the patient.
    """

    feature = (
        top_feature
        or ""
    ).strip().lower()

    timing_features = {
        "appointment_shift",
        "appointment_hour",
        "appointment_minute",
        "early_morning_appointment",
        "late_day_appointment",
        "appointment_dayofweek",
        "is_weekend",
    }

    weather_features = {
        "average_temp_day",
        "average_rain_day",
        "max_temp_day",
        "max_rain_day",
        "rainy_day_before",
        "storm_day_before",
        "rain_intensity",
        "heat_intensity",
    }

    sensitive_features = {
        "gender",
        "age",
        "under_12_years_old",
        "over_60_years_old",
    }

    if feature in timing_features:
        return (
            "Make it especially easy for the patient to confirm "
            "whether the appointment time still works. Clearly "
            "offer the option to contact the clinic and rearrange."
        )

    if feature == "days_since_entry_service":
        return (
            "Ask the patient to confirm that the appointment still "
            "suits them, because it may have been arranged some time "
            "ago. Make rearranging straightforward."
        )

    if feature == "patient_needs_companion":
        return (
            "Include a gentle invitation to contact the clinic if "
            "the patient needs help or support to attend."
        )

    if feature == "disability":
        return (
            "Include a general invitation to contact the clinic about "
            "accessibility or attendance support. Do not mention "
            "disability or assume what support is needed."
        )

    if feature in weather_features:
        return (
            "Include a gentle invitation to contact the clinic if "
            "travel or getting to the appointment may be difficult. "
            "Do not mention weather or claim that travel is a problem."
        )

    if feature == "specialty":
        return (
            "Clearly identify the clinical specialty and make it easy "
            "for the patient to confirm or rearrange the appointment."
        )

    if feature in sensitive_features:
        return (
            "Use a neutral standard reminder. Do not personalise the "
            "message using the model predictor."
        )

    return (
        "Use a supportive reminder that makes confirmation and "
        "rearrangement easy."
    )



def generate_message_draft(
    *,
    risk_level: str,
    top_explanation: str,
    top_feature: str = "",
    appointment_date: str = "",
    appointment_time: str = "",
    specialty: str = "",
) -> MessageDraft:
    """Generate a staff rationale and editable patient reminder.

    The prompt deliberately prevents the patient-facing message from exposing
    the risk score, model terminology, or the contributing feature.
    """

    if _GENAI_IMPORT_ERROR is not None or genai is None or types is None:
        raise GeminiConfigurationError(
            "The 'google-genai' package is not installed. Activate the "
            "project environment and run: python -m pip install -r "
            "requirements.txt"
        ) from _GENAI_IMPORT_ERROR

    api_key = _get_api_key()

    if not api_key:
        raise GeminiConfigurationError(
            "Gemini is not configured. Create .streamlit/secrets.toml and "
            "add GEMINI_API_KEY, or set the GEMINI_API_KEY environment "
            "variable. Never commit the real key to GitLab."
        )

    model_name = _get_model_name()

    risk_level = _normalise_context(risk_level, "Flagged risk")
    top_explanation = _normalise_context(
        top_explanation,
        "No single positive factor identified",
    )
    appointment_date = _normalise_context(appointment_date)
    appointment_time = _normalise_context(appointment_time)
    specialty = _normalise_context(specialty)

    top_feature = (
        top_feature
        or ""
    ).strip()

    supportive_focus = _get_supportive_focus(
        top_feature
    )

    # Build the staff-facing explanation locally.
    # This avoids relying on Gemini to return two perfectly
    # formatted sections.
    staff_rationale = (
        f"This appointment was flagged as {risk_level.lower()} "
        "by the prediction model. "
        f"The strongest positive model contribution was "
        f"{top_explanation}. "
        "This is an association rather than a confirmed cause, "
        "so staff should use professional judgement and consider "
        "supportive contact."
    )

    prompt = f"""
You are a top-tier patient care coordinator, renowned for your ability to make patients feel genuinely cared for through SMS communication.

Appointment: {specialty} on {appointment_date} at {appointment_time}.

Communication focus to integrate:
{supportive_focus}

Write a concise, warm, and highly professional SMS reminder.

Style Guidelines:
1. Empathy First: The tone must be gentle and inviting. Use language that feels human, not robotic.
2. Structure: 
   - Opening: Start with a warm greeting or expression of care.
   - Core: State the appointment details clearly but conversationally.
   - Closing: Provide a stress-free path to action. Use: "Please call [Contact number] if you need to adjust your plans—we're here to help."
3. Strict Rules:
   - Max 400 characters.
   - Use [Clinic name] and [Contact number].
   - FORBIDDEN: Do not mention risk scores, prediction models, AI, contributing factors, or any diagnostic reasoning. 
   - NO meta-text: Do not include headings, introductions, "Here is the message:", or quotation marks. Return ONLY the message body.

Example for inspiration:
"Hello! We’re looking forward to your {specialty} appointment on {appointment_date} at {appointment_time}. We know life gets busy, so if you need to reschedule or have any questions at all, please call [Contact number]. We're here to support you! - [Clinic name]"
""".strip()

    client = genai.Client(
        api_key=api_key
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1000,
                thinking_config=types.ThinkingConfig(
                    thinking_level="minimal",
                ),
            ),
        )

    except Exception as error:
        raise GeminiGenerationError(
            str(error)
        ) from error

    finally:
        close_method = getattr(
            client,
            "close",
            None,
        )

        if callable(close_method):
            close_method()

    patient_message = (
        getattr(response, "text", "")
        or ""
    ).strip()

    finish_reason = ""

    if getattr(response, "candidates", None):
        finish_reason = str(
            response.candidates[0].finish_reason
            or ""
        )

    if "MAX_TOKENS" in finish_reason.upper():
        raise GeminiGenerationError(
            "Gemini reached its output-token limit before "
            "finishing the patient message."
        )

    if not patient_message:
        raise GeminiGenerationError(
            "Gemini returned an empty patient message."
        )

    # Remove formatting that Gemini may add despite the prompt.
    patient_message = patient_message.strip("`").strip()

    possible_prefixes = [
        "PATIENT_MESSAGE:",
        "Patient message:",
        "Suggested patient message:",
        "Suggested message:",
        "Message:",
    ]

    for prefix in possible_prefixes:
        if patient_message.lower().startswith(
            prefix.lower()
        ):
            patient_message = patient_message[
                len(prefix):
            ].strip()
            break

    # Remove surrounding quotation marks when present.
    if (
        len(patient_message) >= 2
        and patient_message[0] == patient_message[-1]
        and patient_message[0] in {'"', "'"}
    ):
        patient_message = patient_message[1:-1].strip()


    incomplete_endings = (
        " on",
        " at",
        " the",
        " a",
        " an",
        " to",
        " and",
        " or",
        " with",
    )

    if patient_message.lower().endswith(
        incomplete_endings
    ):
        raise GeminiGenerationError(
            "Gemini returned an incomplete patient message. "
            "Please generate it again."
        )

    if not patient_message:
        raise GeminiGenerationError(
            "Gemini returned an unusable patient message."
        )

    return MessageDraft(
        staff_rationale=staff_rationale,
        patient_message=patient_message,
        model_name=model_name,
    )

def generate_explanation(risk_level: str, explanation: str) -> str:
    """Backward-compatible wrapper for the teammate's original function."""

    draft = generate_message_draft(
        risk_level=risk_level,
        top_explanation=explanation,
    )

    return (
        "### Staff Rationale\n"
        f"{draft.staff_rationale}\n\n"
        "### Suggested Patient Message\n"
        f"{draft.patient_message}"
    )
