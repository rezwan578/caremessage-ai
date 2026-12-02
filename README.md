# CareMessage AI

**Explainable machine learning and feature-guided generative AI for healthcare decision support**

CareMessage AI is an AI-enabled decision-support prototype designed to address appointment non-attendance and healthcare capacity challenges. It integrates LightGBM-based risk prediction, patient-level feature explainability and context-aware LLM-generated reminders within a human-in-the-loop workflow.

Rather than generating generic appointment reminders, the system translates the strongest eligible model-derived risk contributor into a supportive communication strategy through conditional prompt engineering. This connects predictive analytics with personalised patient outreach while retaining staff oversight and review.

Developed collaboratively as part of the MSc Data Science and Analytics programme at Cardiff University (CMT501 Team Project), the project was motivated by the persistent challenge of missed appointments across UK healthcare services.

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
- **Explain:** Extract the strongest eligible positive patient-level feature contribution from LightGBM, excluding selected calendar features. Contributions describe model behaviour, not causal explanations of non-attendance.
- **Generate:** Map the selected model contributor to a supportive communication strategy, combine it with appointment context and use Gemini to draft a personalised reminder. The staff-facing rationale is constructed locally; patient-facing prompt instructions discourage disclosure of risk scores and contributing features.
- **Review:** Allow staff to review and edit drafts. The prototype does not send SMS messages.
- **Illustrate monitoring:** Demonstrate follow-up, performance and subgroup-monitoring interfaces with simulated records.

## Application demonstration

The following screenshots show the original application running locally. Appointment and patient identifiers and selected appointment details have been obscured in individual-record views to minimise unnecessary disclosure in the portfolio. The inference records are dataset-derived demonstration inputs, while follow-up and subgroup-monitoring records are simulated. Screenshot masking is a presentation precaution, not a claim of dataset anonymisation.

### 1. Risk prediction and prioritisation

![Risk worklist with filters, model scores and contributing factors](assets/risk_dashboard.png)

Staff can run the trained model, search and filter flagged appointments by specialty or predicted risk, sort the worklist and export the selected records. In this demonstration, 15 of 200 input appointments were flagged; the additional 75% display filter leaves two visible records. These are inference outputs, not accuracy or validation results.

### 2. Patient-level model explanation

![Patient risk summary and strongest positive model contribution](assets/risk_explanation.png)

The explanation screen presents the model score and the strongest positive feature contribution. A contribution is not evidence of why a patient will miss an appointment.

### 3. Feature-guided personalised communication and human review

![Staff rationale and editable Gemini reminder draft](assets/ai_message_generation.png)

The reminder-generation pipeline connects explainable machine learning to generative AI through a deterministic **feature-to-prompt mapping layer**. For each flagged appointment, LightGBM's `pred_contrib=True` output is used to select the strongest positive contribution among eligible features (excluding the base value and selected calendar features). The selected feature is passed to `explanation_message.py`, where a rule-based function translates it into an appropriate communication focus.

| Model-derived contributor | Communication strategy |
| --- | --- |
| Waiting period | Ask whether an appointment booked some time ago still suits the patient and offer rescheduling. |
| Appointment timing | Make confirmation and rearrangement straightforward. |
| Weather-related factors | Offer general travel or attendance support without mentioning the weather or assuming difficulties. |
| Companion requirement | Invite the patient to contact the clinic if assistance is needed. |
| Disability | Offer general accessibility or attendance support without disclosing disability. |
| Clinical specialty | Clearly identify the specialty and facilitate confirmation or rescheduling. |
| Age or gender | Use a neutral reminder rather than personalising based on demographic predictors. |
| Other or no eligible positive contributor | Default to a supportive reminder that makes confirmation and rearrangement easy. |

The communication focus is combined with the appointment specialty, date and time to construct the Gemini prompt. Patient identifiers, dates of birth, numerical risk scores, feature contribution magnitudes and full appointment records are not transmitted to the external API. Model-derived risk contributors are translated into supportive communication instructions rather than directly included as predictive explanations. Personalisation is therefore guided by appointment context and model-derived insights rather than patient identity.

For example, a long waiting period leads to a reminder asking whether the appointment still suits the patient because it was booked some time ago. It does not need to reveal the estimated no-show probability or the numerical waiting-period value.

The staff-facing rationale is generated locally from the risk category and feature explanation, independently of the LLM. Although the original UI labels this as AI-generated, the Gemini API generates only the patient-facing reminder. Prompt instructions request a concise (maximum 400 characters), empathetic and non-judgemental message without mentioning model predictions or contributing factors. These are prompt-level safeguards, not guarantees; the character limit and semantic safety of the output are not independently enforced.

Staff can review, edit and approve the generated draft. Approval does not transmit an SMS. This feature demonstrates how predictive model explanations can inform tailored communication without treating model associations as confirmed causes of patient behaviour.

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
    E --> F[Selected appointment and top eligible feature]
    F --> J[Local staff rationale]
    F --> K[Rule-based feature-to-prompt mapping]
    K --> L[Appointment context and communication focus]
    L --> N[Gemini reminder generation]
    J --> G[Staff review and editing]
    N --> G
    G -. Planned workflow .-> H[Follow-up and monitoring demos]
    I[Mock historical and follow-up records] --> H
```

## Technology stack

| Area | Tools |
| --- | --- |
| Predictive modelling | LightGBM, scikit-learn, NumPy |
| Data preprocessing | Python, pandas |
| Explainability | LightGBM feature contributions (`pred_contrib=True`) |
| Generative AI | Google Gemini API, Google Gen AI SDK, rule-based feature-guided prompt engineering |
| User interface | Streamlit, Plotly, Altair |
| Model persistence | joblib |

## Data and model provenance

The original model and inference pipeline use data derived from Salazar (2023), *Medical Appointments No-Show*, Mendeley Data, V1. The source contains 49,593 appointment records collected at a rehabilitation centre in southern Brazil between 2016 and 2022. The coursework README states that dates and identifiers were modified for demonstration purposes.

**Source:** https://doi.org/10.17632/wm6w2fvkfj.1  
**Source data licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This licence covers the source dataset, not automatically the team's software or model.

| File | Purpose |
| --- | --- |
| `data/upcoming_appointments_200.csv` | Contains 200 appointment records sampled from the held-out test set of the publicly available Medical Appointments No-Show dataset. |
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

The repository includes `data/upcoming_appointments_200.csv`, containing 200 dataset-derived appointment records for demonstrating the original model’s inference pipeline. Open the No-show Risk page and run predictions to generate risk scores and patient-level feature contributions. Use only authorised, appropriately de-identified, schema-compatible data and trusted model artifacts; joblib/pickle deserialisation is unsafe for untrusted files. Public availability and the source licence do not by themselves establish that derived health records are anonymous.

### Optional Gemini configuration

Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and supply your own API key and a Gemini model supported by your account and the original SDK configuration. Do not commit the real secrets file. Alternatively set `GEMINI_API_KEY` and `GEMINI_MODEL` as environment variables.

The external API receives appointment specialty, date, time and a derived communication focus. The original interface’s information-sharing text describes inputs to the local generator; the actual API prompt is narrower, as described above. The system is **not** a private/local LLM deployment and should not be used with identifiable or unauthorised patient information. Use fictional or appropriately de-identified records for live API demonstrations.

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
├── data/                        # Inference inputs and mock records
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

Developed collaboratively for Cardiff University’s CMT501 Team Project. My primary contributions were the machine learning pipeline, appointment data preparation, no-show risk workflow and integration of feature-guided Gemini reminder drafting, together with navigation and project documentation contributions. The broader interface, authentication and monitoring workflow reflect collaborative team development.

This portfolio release preserves the team's original application code. Public redistribution of the code, model and design assets is subject to team and university permissions. No open-source software licence is asserted here.

## Disclaimer

Not intended for clinical use or autonomous patient decisions. Real-world deployment would require appropriate data governance, privacy and security review, independent local model validation, clinical safety assessment and a reliable human oversight process.
