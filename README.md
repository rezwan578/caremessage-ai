# CareMessage AI

**Explainable machine learning and LLM-assisted healthcare decision support**

CareMessage AI is a Streamlit prototype developed as a team project for CMT501 at Cardiff University. It combines a trained LightGBM model, appointment-risk prioritisation, patient-level model explanations and Gemini-assisted reminder drafting into a staff-facing workflow for managing potential appointment non-attendance.

The emphasis is on integrating predictive and generative AI into a usable decision-support system, not on claiming a novel model architecture or demonstrated clinical effectiveness.

## Motivation: missed appointments in UK healthcare

Missed appointments (often recorded as *Did Not Attend*, or DNA) are a persistent operational challenge for UK healthcare services. They can delay care, leave clinical capacity unused and make it harder to accommodate patients on waiting lists.

- **England — primary care:** NHS England reported [16 million missed GP appointments in 2025 (4.3% of appointments)](https://www.england.nhs.uk/2026/03/nhs-urges-tap-the-app-as-1-in-4-miss-appointments/) in March 2026.
- **England — outpatient care:** [Hospital Outpatient Activity 2024–25](https://digital.nhs.uk/data-and-information/publications/statistical/hospital-outpatient-activity/2024-25/summary-reports) recorded a DNA rate of 5.6% across 146.1 million outpatient appointments.
- **Wales — outpatient care:** the [Welsh Government's planned care statistics for 2024–25](https://www.gov.wales/trends-nhs-planned-care-activity-march-2025-html) reported approximately 288,000 missed outpatient appointments.

[NHS England's guidance on reducing DNAs](https://www.england.nhs.uk/long-read/reducing-did-not-attends-dnas-in-outpatient-services/) emphasises access, health inequalities and releasing capacity for patients awaiting care. Its [2024 announcement on AI-assisted appointment management](https://www.england.nhs.uk/2024/03/nhs-ai-expansion-to-help-tackle-missed-appointments-and-improve-waiting-times/) also demonstrates the practical relevance of predictive approaches.

CareMessage AI explores how a staff-facing tool could help prioritise limited outreach capacity, explain model-derived risk signals and draft respectful reminders that make confirmation or rescheduling easier. Missed appointments can reflect barriers outside a patient's control; the intended response is supportive communication, not penalisation or denial of care.

The UK healthcare problem motivates the design; the underlying training data originate in Brazil. The prototype has not been validated on NHS data, deployed in the NHS or evaluated for its effect on attendance.

## What the system does

- **Predict:** Run the original trained LightGBM model on upcoming appointments, using the saved feature schema, categorical alignment and decision threshold.
- **Prioritise:** Rank flagged appointments by estimated no-show probability and explore risk distributions using interactive controls and visualisations.
- **Explain:** Extract the strongest positive patient-level feature contribution from LightGBM. Contributions are associations with model output, not causal explanations.
- **Generate:** Construct a staff-facing rationale locally and use the Gemini API to draft a supportive appointment reminder. Prompt instructions discourage disclosure of risk scores and contributing features in patient-facing text.
- **Review:** Allow staff to review and edit drafts. The prototype does not send SMS messages.
- **Illustrate monitoring:** Demonstrate follow-up, performance and subgroup-monitoring interfaces with simulated records.

## Application demonstration

The following screenshots show the original application running locally. Appointment and patient identifiers and selected appointment details have been obscured in the individual-record views for portfolio presentation. The inference records are demonstration inputs, while the follow-up and subgroup-monitoring records are simulated.

### 1. Risk prediction and prioritisation

![Risk worklist with filters, model scores and contributing factors](assets/risk_dashboard.png)

Staff can run the trained model, search and filter flagged appointments by specialty or predicted risk, sort the worklist and export the selected records. In this demonstration, 15 of 200 input appointments were flagged; the additional 75% display filter leaves two visible records. These are inference outputs, not accuracy or validation results.

### 2. Patient-level model explanation

![Patient risk summary and strongest positive model contribution](assets/risk_explanation.png)

The explanation screen presents the model score and the strongest positive feature contribution. A contribution is not evidence of why a patient will miss an appointment.

### 3. LLM-assisted communication and human review

![Staff rationale and editable Gemini reminder draft](assets/ai_message_generation.png)

The workflow separates the staff-facing rationale from the patient-facing reminder. Staff can review, edit and approve the draft; approval does not transmit an SMS. The external Gemini API receives limited appointment context, not a full patient record. This is a demonstration, not a guarantee of privacy compliance.

<details>
<summary>Additional interface screenshots — home, follow-up and subgroup monitoring</summary>

### Home

![CareMessage AI home and navigation](assets/home.png)

Overview of the prototype and its planned workflow.

### Follow-up workflow (mock records)

![Mock staff follow-up worklist](assets/follow_up.png)

Demonstrates how staff might record actions and attendance outcomes. Persistent storage is not implemented in the original prototype.

### Subgroup monitoring (simulated records)

![Illustrative predicted and observed no-show rates by age group](assets/fairness_dashboard.png)

Illustrates a proposed monitoring interface, not an empirical fairness assessment. Small subgroup sizes and simulated outcomes preclude valid conclusions about model equity.

</details>

## Architecture

```mermaid
flowchart TD
    A[Upcoming appointment records] --> B[Preprocessing and feature alignment]
    M[Original trained LightGBM artifact] --> C[Model inference]
    B --> C
    C --> D[Risk threshold and feature contributions]
    D --> E[Ranked worklist and risk dashboard]
    E --> F[Local staff explanation and Gemini reminder draft]
    F --> G[Staff review and editing]
    G -. Planned workflow .-> H[Follow-up and monitoring demos]
    I[Mock historical and follow-up records] --> H
```

## Technology stack

| Area | Tools |
| --- | --- |
| Predictive modelling | LightGBM, scikit-learn, NumPy |
| Data preprocessing | Python, pandas |
| Explainability | LightGBM feature contributions (`pred_contrib=True`) |
| Generative AI | Google Gemini API, Google Gen AI SDK |
| User interface | Streamlit, Plotly, Altair |
| Model persistence | joblib |

## Data and model provenance

The original model and inference pipeline use data derived from Salazar (2023), *Medical Appointments No-Show*, Mendeley Data, V1. The source contains 49,593 appointment records collected at a rehabilitation centre in southern Brazil between 2016 and 2022. The coursework README states that dates and identifiers were modified for demonstration purposes.

**Source:** https://doi.org/10.17632/wm6w2fvkfj.1  
**Source data licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This licence covers the source dataset, not automatically the team's software or model.

| File | Purpose |
| --- | --- |
| `data/upcoming_appointments_200.csv` | 200 dataset-derived inference inputs; no attendance target is included. Held-out test-set membership has not been verified. Kept local by default pending privacy review. |
| `data/no_show_risk_results.csv` | Generated on demand; contains threshold-filtered predictions and feature-level explanations. Not committed. |
| `data/Past_records.csv` | Simulated historical outcomes for the performance and subgroup-monitoring interfaces. |
| `data/Follow_up_page_records.csv` | Mock records for demonstrating the proposed follow-up workflow. |
| `ml_models/no_show_lgbm_artifact.pkl` | Original saved model, feature schema, categorical columns and decision threshold. |

The original training notebook and held-out evaluation data are not included in this repository. The inference pipeline can run using the original artifact, but model training and independent evaluation cannot be reproduced from this repository alone. The simulated monitoring pages are not evidence of real-world model fairness, accuracy or intervention effectiveness.

## Run locally

Python 3.12 is recommended, as in the original coursework documentation. Clone or extract the repository and open its root directory. The original dependency pins are retained; the packaged application has been run successfully by the project owner on macOS. A fresh dependency installation has not been independently verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python make_users.py
python -m streamlit run app.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead.

Open http://localhost:8501. For a local demo, sign in using `nurse1` / `carepass1`. These are intentionally public demonstration credentials, not production authentication.

The inference input `data/upcoming_appointments_200.csv` must be available locally to run predictions. The original project owner has this file in the local release bundle; it is excluded from Git by default until its privacy and redistribution status is reviewed. A public clone without this input will not support the full workflow. Use only authorised, schema-compatible inputs and trusted model artifacts; joblib/pickle deserialisation is unsafe for untrusted files.

### Optional Gemini configuration

Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and supply your own API key and a Gemini model supported by your account and the original SDK configuration. Do not commit the real secrets file. Alternatively set `GEMINI_API_KEY` and `GEMINI_MODEL` as environment variables.

The external API receives appointment specialty, date, time and a derived communication focus. The system is **not** a private/local LLM deployment and should not be used with identifiable or unauthorised patient information. Use fictional or appropriately de-identified records for live API demonstrations.

## Repository structure

```text
caremessage-ai/
├── app.py                       # Main Streamlit application
├── layout.py                    # Navigation and shared interface
├── auth.py                      # Local demo authentication
├── make_users.py                # Generate demo credentials locally
├── preprocessing.py             # Feature preparation
├── prediction_service.py        # Model inference service
├── generate_risk_results.py     # Batch prediction and feature contributions
├── no_show_risk_controls.py     # Filtering and prioritisation controls
├── no_show_risk_visuals.py      # Interactive risk analytics
├── explanation_message.py       # Staff rationale and Gemini integration
├── data/                        # Local inference and mock records
├── ml_models/                   # Original model artifact
├── assets/                      # Screenshots of the running application
├── wireframes/                  # Original team design wireframes
├── .streamlit/                  # Example API configuration only
├── requirements.txt
└── README.md
```

## Interface and project status

The original team wireframes are retained in `wireframes/`. They represent the design stage; `assets/` contains screenshots from the running application.

This is an educational prototype. In the original implementation, follow-up submissions are tracked in session state rather than a persistent operational database; the performance page's confusion matrix is unfinished and its attendance-improvement summary is not a valid paired outcome or causal estimate. Subgroup dashboards use simulated records. The local login uses unsalted SHA-256 and known demo passwords. No production security, clinical safety, privacy compliance or clinical effectiveness is claimed.

## My contribution and team attribution

Developed collaboratively for Cardiff University’s CMT501 Team Project. My primary contributions were the machine learning pipeline, appointment data preparation, no-show risk workflow and integration of Gemini-assisted reminder drafting, together with navigation and project documentation contributions. The broader interface, authentication and monitoring workflow reflect collaborative team development.

This portfolio release preserves the team's original application code. Public redistribution of the code, model and design assets is subject to team and university permissions. No open-source software licence is asserted here.

## Disclaimer

Not intended for clinical use or autonomous patient decisions. Real-world deployment would require appropriate data governance, privacy and security review, independent local model validation, clinical safety assessment and a reliable human oversight process.
