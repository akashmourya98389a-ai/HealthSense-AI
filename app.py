"""
HealthSense AI — Multi-disease risk prediction platform.

Streamlit entry point. Automatically discovers trained models produced by
src/train.py (one per CSV in data/), renders a plain-English Patient
Screening form, and lets a doctor review the resulting AI prediction and
extend it into a Doctor Report. Disease prediction (Logistic Regression,
SVM, Random Forest, XGBoost) remains the core feature throughout — Doctor
Mode only reviews and annotates AI predictions, it never becomes a
hospital ERP (no pharmacy, billing, ambulance or ward management).
"""

import os
import re
import time

import pandas as pd
import streamlit as st

from src.config import DATA_DIR, MODEL_DIR, get_clinical_plan, get_diagnostic_tests, pretty
from src.history import (
    load_doctor_reports, load_patient_reports, save_doctor_report,
    save_patient_report,
)
from src.pdf_report import (
    generate_doctor_report_pdf, generate_patient_report_pdf, get_recommendations,
)
from src.predict import list_diseases, load_meta, load_model, predict
from src.train import train_all
from src.ui import (
    app_header, disease_distribution_chart, glass_end, glass_start,
    history_trend_chart, inject_theme, metric_card, model_comparison_chart,
    render_patient_form, risk_gauge,
)

st.set_page_config(
    page_title="HealthSense AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

# Use a consistent Times New Roman typography across the Streamlit interface.
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"], .stMarkdown, .stMarkdown p,
    .stMarkdown li, .stCaption, label, input, textarea,
    button, h1, h2, h3, h4, h5, h6 {
        font-family: "Times New Roman", Times, serif !important;
    }
    /* Do not override Streamlit's icon fonts; doing so prints icon names as text. */
    [data-testid="stExpander"] summary {
        display: flex !important;
        align-items: center !important;
        gap: 0.6rem !important;
        min-height: 3rem;
        line-height: 1.4 !important;
        white-space: normal !important;
        color: #E6ECF5 !important;
        font-family: "Times New Roman", Times, serif !important;
    }
    [data-testid="stExpander"] summary p {
        margin: 0 !important;
        line-height: 1.4 !important;
    }
    [data-testid="stExpander"] details {
        border-radius: 14px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px;
        border-color: rgba(127,177,255,0.24);
        background: rgba(255,255,255,0.025);
    }
    .stButton button {
        min-height: 2.8rem;
        font-weight: 700 !important;
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# AUTO-SYNC: detect new/removed CSVs and (re)train affected models once per
# session. train_all() itself skips datasets that haven't changed and
# removes models for datasets that were deleted from data/, so this stays
# fast even with several diseases registered.
# ----------------------------------------------------------------------------

def _data_fingerprint() -> tuple:
    if not os.path.isdir(DATA_DIR):
        return ()
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    return tuple((f, os.path.getmtime(os.path.join(DATA_DIR, f))) for f in files)


fingerprint = _data_fingerprint()
if st.session_state.get("_data_fingerprint") != fingerprint:
    with st.spinner("Syncing datasets and models..."):
        sync_summary = train_all()
    st.session_state["_data_fingerprint"] = fingerprint
    st.session_state["_last_sync_summary"] = sync_summary
    load_meta.clear()
    load_model.clear()


# ----------------------------------------------------------------------------
# CACHED DATA HELPERS
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def count_datasets() -> int:
    if not os.path.isdir(DATA_DIR):
        return 0
    return len([f for f in os.listdir(DATA_DIR) if f.endswith(".csv")])


def get_diseases() -> list:
    return list_diseases()


RISK_BADGE_CLASS = {"High": "risk-high", "Moderate": "risk-moderate", "Low": "risk-low"}


# ----------------------------------------------------------------------------
# NAVIGATION CALLBACKS
# ----------------------------------------------------------------------------

def _navigate_to_screening(disease_name: str) -> None:
    """Set navigation before Streamlit recreates the radio widget."""
    st.session_state["screening_disease_choice"] = disease_name
    st.session_state["symptom_assessment_disease"] = pretty(disease_name)
    st.session_state["main_navigation"] = "🙂  Patient Screening"


def _navigate_to_patient() -> None:
    """Navigate from Home using a callback before the radio widget is recreated."""
    st.session_state["main_navigation"] = "🙂  Patient Screening"


# ----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.2rem;">'
        '<span style="font-size:1.8rem;">🩺</span>'
        '<span style="font-size:1.35rem;font-weight:800;color:#F4F8FF;">HealthSense AI</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption("AI-powered multi-disease risk screening")
    st.write("")

    page = st.radio(
        "Navigate",
        ["🏠  Home", "📊  Dashboard", "🙂  Patient Screening", "🧑‍⚕️  Doctor Review",
         "📁  Reports", "⚙️  Model Manager"],
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.write("")
    st.markdown("---")
    diseases = get_diseases()
    st.caption(f"**{len(diseases)}** trained model(s) available")
    for d in diseases:
        st.markdown(f"&nbsp;&nbsp;🔹 {pretty(d)}")


# ----------------------------------------------------------------------------
# HOME — public-facing introduction, disease education and screening entry.
# ----------------------------------------------------------------------------

if page.startswith("🏠"):
    app_header("Welcome to HealthSense AI", "Understand health risks. Explore symptoms. Take an informed next step.")

    st.markdown(
        """
        <div style="padding:2rem;border-radius:18px;background:linear-gradient(120deg,#10243d,#174b68);color:white;">
          <div style="font-size:0.85rem;letter-spacing:2px;text-transform:uppercase;color:#9dd8ef;">AI-powered health awareness</div>
          <h1 style="color:white;margin:.4rem 0;">Your health, better understood.</h1>
          <p style="font-size:1.05rem;max-width:780px;color:#e4f2fb;">
            Choose a health condition, answer simple symptom questions, and review an educational symptom-match summary.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Medical disclaimer: HealthSense AI is an educational risk-screening prototype, not a medical "
        "device or diagnostic service. Symptoms and model results cannot confirm or rule out a disease. "
        "Always consult a qualified healthcare professional."
    )

    home_info = {
        "diabetes": {
            "summary": "A condition in which blood glucose remains higher than the healthy range.",
            "symptoms": ["Increased thirst", "Frequent urination", "Unusual tiredness", "Blurred vision", "Unexplained weight change"],
            "reduce": ["Choose balanced meals with vegetables and high-fibre foods.", "Aim for regular physical activity suited to your ability.", "Maintain a healthy weight and avoid tobacco.", "Follow recommended blood-glucose checks, especially if you have risk factors."],
            "urgent": "Seek urgent care for vomiting, severe dehydration, confusion, or difficulty staying awake."
        },
        "heart_disease": {
            "summary": "A group of conditions affecting the heart and blood vessels.",
            "symptoms": ["Chest pressure or discomfort", "Shortness of breath", "Unusual fatigue", "Dizziness", "Discomfort in the arm, back, neck, or jaw"],
            "reduce": ["Avoid tobacco and second-hand smoke.", "Keep blood pressure and cholesterol checked.", "Choose heart-healthy foods and limit excess salt.", "Build regular activity gradually and follow medical advice."],
            "urgent": "New or severe chest pain, breathing difficulty, fainting, or stroke-like symptoms require emergency medical help."
        },
        "kidney_disease": {
            "summary": "A condition in which the kidneys become less able to filter waste and excess fluid.",
            "symptoms": ["Swelling in feet or around the eyes", "Changes in urination", "Foamy or bloody urine", "Persistent tiredness", "Poor appetite or nausea"],
            "reduce": ["Manage blood pressure and diabetes with clinical support.", "Avoid frequent or unnecessary painkiller use unless advised by a clinician.", "Stay physically active and avoid tobacco.", "Ask a clinician whether kidney-function and urine tests are appropriate."],
            "urgent": "Very little urine, severe swelling, breathlessness, or confusion needs prompt medical assessment."
        },
        "breast_cancer": {
            "summary": "A disease in which cells in breast tissue grow abnormally. Many breast changes are not cancer, but new changes should be assessed.",
            "symptoms": ["A new breast or underarm lump", "Change in breast size or shape", "Skin dimpling or redness", "Nipple discharge or inversion", "Persistent focal breast discomfort"],
            "reduce": ["Limit alcohol or avoid it.", "Stay physically active and maintain a healthy weight.", "Discuss personal and family history with a healthcare professional.", "Follow age- and risk-appropriate screening advice."],
            "urgent": "Arrange prompt clinical assessment for a new lump, bloody nipple discharge, or persistent skin or nipple changes."
        },
    }

    diseases = get_diseases()
    st.subheader("Start with a health condition")
    st.write("Choose a condition to explore common symptoms and complete a simple symptom-matching checklist.")
    if diseases:
        st.caption("Available screening areas: " + " · ".join(pretty(d) for d in diseases))
        st.button(
            "Start symptom assessment",
            use_container_width=True,
            key="home_start_assessment",
            on_click=_navigate_to_patient,
        )
    else:
        st.info("No trained disease datasets are currently available.")
    st.divider()
    st.subheader("Explore supported health conditions")
    st.caption("These cards are generated from the trained models available in your project's models folder.")
    if not diseases:
        st.info("No trained disease models are available yet. Add a supported CSV dataset and train it in Model Manager.")
    else:
        for start in range(0, len(diseases), 2):
            cols = st.columns(2)
            for offset, disease_name in enumerate(diseases[start:start + 2]):
                info = home_info.get(disease_name.lower(), {
                    "summary": "This condition is represented by a dataset in the current project. The dataset name alone does not provide a complete clinical symptom guide.",
                    "symptoms": ["Symptoms vary by person and condition. Please review concerns with a qualified clinician."],
                    "reduce": ["Follow evidence-based advice from your healthcare professional.", "Maintain routine preventive care and healthy daily habits."],
                    "urgent": "Seek urgent care for severe, sudden, or rapidly worsening symptoms."
                })
                with cols[offset]:
                    with st.container(border=True):
                        st.subheader(pretty(disease_name))
                        st.write(info["summary"])
                        with st.expander("Common symptoms and warning signs"):
                            for item in info["symptoms"]:
                                st.markdown(f"- {item}")
                        with st.expander("Healthy habits and risk reduction"):
                            for item in info["reduce"]:
                                st.markdown(f"- {item}")
                        st.caption(f"⚠️ {info['urgent']}")
                        st.button(
                            f"Start {pretty(disease_name)} screening",
                            key=f"home_screen_{disease_name}",
                            use_container_width=True,
                            on_click=_navigate_to_screening,
                            args=(disease_name,),
                        )

    st.caption("If someone has severe chest pain, severe breathing difficulty, fainting, sudden weakness, or another life-threatening symptom, contact local emergency services immediately.")


# ----------------------------------------------------------------------------
# DASHBOARD
# ----------------------------------------------------------------------------

elif page.startswith("📊"):
    app_header("Dashboard", "Overview of your AI disease-prediction system")

    patient_df = load_patient_reports()
    doctor_df = load_doctor_reports()
    diseases = get_diseases()

    c1, c2, c3, c4 = st.columns(4)
    metric_card("Datasets Loaded", count_datasets(), c1)
    metric_card("Diseases Supported", len(diseases), c2)
    metric_card("Patient Screenings", len(patient_df), c3)
    metric_card("Doctor Reviews Completed", len(doctor_df), c4)

    st.write("")
    left, right = st.columns([1.3, 1])

    with left:
        glass_start()
        st.markdown('<div class="section-title">📈 Risk Prediction Trend</div>', unsafe_allow_html=True)
        if patient_df.empty:
            st.info("No patient screenings yet. Run one from Patient Screening to see trends here.")
        else:
            st.plotly_chart(history_trend_chart(patient_df), use_container_width=True)
        glass_end()

    with right:
        glass_start()
        st.markdown('<div class="section-title">🥧 Screenings by Disease</div>', unsafe_allow_html=True)
        if patient_df.empty:
            st.info("No screening history available yet.")
        else:
            st.plotly_chart(disease_distribution_chart(patient_df), use_container_width=True)
        glass_end()

    st.write("")
    glass_start()
    st.markdown('<div class="section-title">🧠 Model Performance by Disease</div>', unsafe_allow_html=True)
    if not diseases:
        st.warning("No trained models found. Go to **Model Manager** to train models from your CSV files.")
    else:
        cols = st.columns(min(3, len(diseases)))
        for i, disease in enumerate(diseases):
            meta = load_meta(disease)
            with cols[i % len(cols)]:
                st.markdown(f"**{pretty(disease)}**")
                st.caption(f"Best model: {meta['best_model']}  ·  {meta['n_samples']} samples")
                st.plotly_chart(model_comparison_chart(meta["all_results"]), use_container_width=True)
    glass_end()

    if not patient_df.empty:
        st.write("")
        glass_start()
        pending = int((patient_df["status"] == "Pending Doctor Review").sum())
        st.markdown('<div class="section-title">🩺 Doctor Review Queue</div>', unsafe_allow_html=True)
        if pending:
            st.info(f"**{pending}** patient report(s) are waiting for doctor review. Head to **Doctor Review**.")
        else:
            st.success("All patient reports have been reviewed by a doctor.")
        glass_end()


# ----------------------------------------------------------------------------
# PATIENT SCREENING — the only way a patient interacts with the model.
# Asks 7-10 plain-English questions, never shows raw dataset columns/ML
# features, and produces a Patient Report.
# ----------------------------------------------------------------------------

elif page.startswith("🙂"):
    app_header("Symptom Assessment", "Choose a condition, answer symptom questions, and review your positive and negative matches.")

    diseases = get_diseases()
    disease_labels = {pretty(d): d for d in diseases}
    if not diseases:
        st.warning("No supported disease models are available yet.")
    else:
        selected_label = st.selectbox(
            "1. Which disease would you like to know about?",
            list(disease_labels.keys()),
            key="symptom_assessment_disease",
        )
        disease = disease_labels[selected_label]

        symptom_guides = {
            "diabetes": ["Unusual thirst?", "Frequent urination, including at night?", "Unusual tiredness or low energy?", "Blurred or fluctuating vision?", "Unexplained weight loss?", "Feeling unusually hungry?", "Slow-healing cuts or wounds?", "Repeated skin, gum, or urinary infections?", "Tingling, burning, or numbness in hands or feet?", "Dry or itchy skin?", "Episodes of dizziness or weakness?", "Previously high blood glucose or HbA1c?", "Close family member with diabetes?", "Previously diagnosed with high blood pressure?", "History of diabetes during pregnancy, if applicable?", "Have symptoms been persistent or getting worse?"],
            "heart_disease": ["Chest pressure, tightness, heaviness, or pain?", "Shortness of breath during normal activity?", "Shortness of breath when lying flat or waking at night breathless?", "Unusual tiredness during everyday activities?", "Dizziness, near-fainting, or fainting?", "Discomfort spreading to arm, back, neck, jaw, or upper stomach?", "Racing, pounding, or irregular heartbeat?", "Swelling in ankles, feet, or legs?", "Cold sweats, nausea, or breathlessness with chest discomfort?", "Previously diagnosed high blood pressure?", "Previously diagnosed high cholesterol?", "Current or past tobacco use?", "Diagnosed diabetes?", "Close family member with early heart disease?", "Pain or breathlessness with exertion that improves with rest?", "Are symptoms new, severe, or getting worse?"],
            "kidney_disease": ["Swelling in feet, ankles, hands, or around the eyes?", "Persistent change in urination frequency?", "Unusually foamy urine that happens repeatedly?", "Blood in urine or unusually dark urine?", "Persistent tiredness or reduced energy?", "Poor appetite, nausea, or vomiting?", "Persistent itching or unusually dry skin?", "Muscle cramps, especially in the legs?", "Shortness of breath or difficulty lying flat?", "Difficulty concentrating or sleeping?", "Previously diagnosed high blood pressure?", "Diabetes?", "Previously abnormal kidney blood or urine tests?", "Repeated urinary tract or kidney infections?", "Regular use of anti-inflammatory pain medicines?", "Close family member with kidney disease?"],
            "breast_cancer": ["New lump or thickening in breast or underarm?", "Change in breast size, shape, or contour?", "Dimpling, puckering, redness, or scaling of breast skin?", "Nipple turning inward or changing appearance recently?", "New nipple discharge without squeezing?", "Persistent pain in one specific breast area?", "Swelling in part of a breast or underarm?", "Breast skin thickening or orange-peel texture?", "Persistent rash, crusting, or scaling around nipple?", "A new breast change that does not go away?", "Close relative with breast or ovarian cancer?", "Known inherited risk such as BRCA1 or BRCA2 in family?", "Previous breast biopsy with an abnormal result?", "Previous breast cancer or certain chest radiation treatment?", "Currently pregnant, breastfeeding, or recently postpartum?", "Is the breast or nipple change new, persistent, or worsening?"],
        }
        questions = symptom_guides.get(disease.lower(), [
            "Have you noticed a new or unusual symptom related to this condition?",
            "Has this symptom happened more than once?",
            "Has this symptom continued for several days?",
        ])

        st.write("")
        st.markdown("### 2. Answer these symptom questions")
        st.caption("Answer based on your experience. Each condition has 16 questions. No technical dataset features need to be selected.")
        answers = {}
        for i, question in enumerate(questions, start=1):
            with st.container(border=True):
                st.markdown(f"**{i}. {question}**")
                st.caption("Consider when it began, how often it occurs, how long it lasts, how severe it feels, and whether it is changing.")
                answers[question] = st.radio(
                    "Your answer",
                    ["Not answered", "Yes", "No"],
                    horizontal=True,
                    index=0,
                    key=f"symptom_answer_{disease}_{i}",
                    label_visibility="collapsed",
                )

        patient_name = st.text_input("Name (optional)", key=f"symptom_patient_name_{disease}")
        all_answered = all(value != "Not answered" for value in answers.values())
        if st.button("Calculate symptom matches", type="primary", use_container_width=True, disabled=not all_answered):
            positive = [q for q, answer in answers.items() if answer == "Yes"]
            negative = [q for q, answer in answers.items() if answer == "No"]
            total = len(answers)
            match_percent = (len(positive) / total * 100) if total else 0.0
            if match_percent >= 60:
                level = "High"
            elif match_percent >= 30:
                level = "Moderate"
            else:
                level = "Low"
            st.session_state["symptom_assessment_result"] = {
                "disease": disease,
                "patient_name": patient_name,
                "answers": answers,
                "positive": positive,
                "negative": negative,
                "match_percent": match_percent,
                "level": level,
            }

        result = st.session_state.get("symptom_assessment_result")
        if result and result.get("disease") == disease:
            st.divider()
            st.markdown("### 3. Your symptom-match summary")
            st.warning(
                "This is a simple symptom-match count, NOT an AI diagnosis or a medical probability. "
                "Symptoms can have many causes. A No answer does not rule out a disease."
            )
            metric_cols = st.columns(3)
            metric_cols[0].metric("Positive matches", f"{len(result['positive'])} / {len(questions)}")
            metric_cols[1].metric("Negative matches", f"{len(result['negative'])} / {len(questions)}")
            metric_cols[2].metric("Symptom match", f"{result['match_percent']:.0f}%")
            st.progress(result["match_percent"] / 100)

            positive_col, negative_col = st.columns(2)
            with positive_col:
                st.markdown("#### <span style='color:#ff8585'>Positive matches — Yes</span>", unsafe_allow_html=True)
                if result["positive"]:
                    for item in result["positive"]:
                        with st.expander(f"Yes — {item}"):
                            st.write("**Meaning:** You reported experiencing this symptom or risk factor. It may be relevant, but it can also have other causes.")
                            st.write("**Details to record:** When it began, how often it occurs, how long it lasts, how severe it feels, and whether activity, meals, rest, or other factors affect it.")
                            st.write("**Next step:** A Yes answer is not a diagnosis. Discuss symptoms that are new, persistent, or worsening with a qualified healthcare professional.")
                else:
                    st.success("No positive symptom matches were selected.")
            with negative_col:
                st.markdown("#### <span style='color:#75d99a'>Negative matches — No</span>", unsafe_allow_html=True)
                if result["negative"]:
                    for item in result["negative"]:
                        with st.expander(f"No — {item}"):
                            st.write("**Meaning:** You did not report this symptom or risk factor in this checklist.")
                            st.write("**Important:** A No answer does not rule out the selected condition. Some conditions may have few or no noticeable symptoms.")
                            st.write("**Next step:** Follow a clinician's advice about preventive screening based on your age and personal history.")
                else:
                    st.info("No negative symptom matches were selected.")

            st.info(
                f"Checklist result: **{result['level']} symptom-match level**. "
                "This level only describes how many listed symptoms were selected as Yes; "
                "it does not estimate the chance of having the disease."
            )
            if result["positive"]:
                st.markdown("**Suggested next step:** Discuss persistent, worsening, or concerning symptoms with a qualified healthcare professional.")
            else:
                st.markdown("**Suggested next step:** Continue routine preventive care. Seek medical advice if you remain concerned or develop new symptoms.")

            if st.button("Clear answers and start again", key="clear_symptom_assessment"):
                st.session_state.pop("symptom_assessment_result", None)
                for i in range(1, len(questions) + 1):
                    st.session_state.pop(f"symptom_answer_{disease}_{i}", None)
                st.rerun()

        st.caption("Emergency warning: severe chest pain, severe breathing difficulty, fainting, sudden weakness, or another life-threatening symptom needs emergency medical attention.")

# ----------------------------------------------------------------------------
# DOCTOR REVIEW — opens a patient's report, reviews the AI prediction,
# suggests diagnostic tests (demo), records observations (demo), and
# produces a Doctor Report that extends the AI prediction. It never
# collects raw ML features directly and never becomes a hospital ERP.
# ----------------------------------------------------------------------------

elif page.startswith("🧑‍⚕️"):
    app_header("Doctor Review", "Open a patient's AI report, review it, and finalize your assessment")

    patient_df = load_patient_reports()
    if patient_df.empty:
        st.info("No patient reports yet. Ask the patient to complete a screening under **Patient Screening**.")
    else:
        show_all = st.checkbox("Show already-reviewed reports too", value=False)
        visible_df = patient_df if show_all else patient_df[patient_df["status"] == "Pending Doctor Review"]

        if visible_df.empty:
            st.success("No pending reports right now — all patient reports have been reviewed.")
        else:
            def _label(row_id):
                row = visible_df[visible_df["patient_report_id"] == row_id].iloc[0]
                return (f"{row['patient_name']} — {pretty(row['disease'])} — "
                        f"{row['risk_level']} Risk — {row['status']}")

            selected_id = st.selectbox(
                "Select a patient report to open",
                visible_df["patient_report_id"].tolist(),
                format_func=_label,
            )
            report = patient_df[patient_df["patient_report_id"] == selected_id].iloc[0].to_dict()
            disease = report["disease"]

            glass_start()
            st.markdown(f'<div class="section-title">🧾 Patient Report — {report["patient_name"]}</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("AI Risk Prediction", f"{report['risk_percent']}%")
            c2.metric("Risk Level", report["risk_level"])
            c3.metric("Confidence", f"{report['confidence_percent']}%")
            c4.metric("Model Used", report["model_used"])
            st.caption(
                f"Disease: **{pretty(disease)}**  ·  Recommended Specialist: **{report['recommended_specialist']}**  ·  "
                f"Appointment Suggestion: {report['appointment_suggestion']}"
            )
            st.caption("The doctor view loads the pending AI screening automatically so the review can start immediately.")
            symptom_cols = [c for c in report if str(c).startswith("symptom_") and pd.notna(report[c])]
            if symptom_cols:
                with st.expander("View patient-reported symptoms & details"):
                    for c in symptom_cols:
                        st.markdown(f"- **{c[len('symptom_'):]}:** {report[c]}")
            glass_end()

            st.write("")
            glass_start()
            st.markdown('<div class="section-title">🧪 Diagnostic Tests (Demo)</div>', unsafe_allow_html=True)
            suggested = get_diagnostic_tests(disease)
            tests_ordered = st.multiselect(
                "Tests to order for this patient", options=suggested, default=suggested,
                key=f"tests_{selected_id}",
            )
            test_observations = st.text_area(
                "Record test observations (demo)",
                placeholder="e.g. ECG shows normal sinus rhythm; lipid profile mildly elevated...",
                key=f"obs_{selected_id}",
            )
            glass_end()

            st.write("")
            glass_start()
            st.markdown('<div class="section-title">📝 Doctor Report</div>', unsafe_allow_html=True)
            clinical_plan = get_clinical_plan(disease, report["risk_level"], report["confidence_percent"])
            final_diagnosis = st.text_area(
                "Final Diagnosis",
                value=clinical_plan["probable_diagnosis"],
                placeholder=f"e.g. Confirmed {pretty(disease)} risk / Ruled out / Needs further testing...",
                key=f"diag_{selected_id}",
            )
            demo_prescription = st.text_area(
                "Demo Prescription (placeholder only — not a real prescription)",
                value=clinical_plan["demo_prescription"],
                placeholder="e.g. Medication name, dosage, frequency — to be completed by the reviewing physician",
                key=f"presc_{selected_id}",
            )
            default_lifestyle = "\n".join(f"- {r}" for r in clinical_plan["lifestyle_advice"])
            lifestyle_advice = st.text_area(
                "Lifestyle Advice", value=default_lifestyle, key=f"life_{selected_id}",
            )
            follow_up_date = st.date_input("Follow-up Date", key=f"fu_{selected_id}")
            doctor_notes = st.text_area(
                "Doctor Notes",
                value=(
                    f"Suggested priority: {clinical_plan['urgency']}\n"
                    f"Emergency priority: {clinical_plan['emergency_priority']}\n"
                    f"Admission recommendation: {clinical_plan['admission_recommendation']}"
                ),
                placeholder="Any additional notes for the patient record...",
                key=f"notes_{selected_id}",
            )

            submit = st.button("✅  Generate Doctor Report", use_container_width=False)
            glass_end()

            if submit:
                review = {
                    "tests_ordered": tests_ordered,
                    "test_observations": test_observations,
                    "final_diagnosis": final_diagnosis,
                    "demo_prescription": demo_prescription,
                    "lifestyle_advice": lifestyle_advice,
                    "follow_up_date": str(follow_up_date),
                    "doctor_notes": doctor_notes,
                }
                doctor_report = save_doctor_report(report, review)
                st.success(f"Doctor Report **{doctor_report['doctor_report_id']}** saved and linked to this patient report.")
                pdf_bytes = generate_doctor_report_pdf(report, doctor_report)
                st.download_button(
                    "📄  Download Doctor Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"doctor_report_{doctor_report['doctor_report_id']}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )


# ----------------------------------------------------------------------------
# REPORTS — Patient Reports and Doctor Reports, stored and shown separately.
# ----------------------------------------------------------------------------

elif page.startswith("📁"):
    app_header("Reports", "Patient Reports and Doctor Reports are stored separately")

    tab1, tab2 = st.tabs(["🙂 Patient Reports", "🧑‍⚕️ Doctor Reports"])

    with tab1:
        patient_df = load_patient_reports()
        if patient_df.empty:
            st.info("No patient reports recorded yet.")
        else:
            diseases_opt = ["All"] + sorted(patient_df["disease"].unique().tolist())
            col_a, col_b = st.columns([1, 3])
            with col_a:
                filter_disease = st.selectbox(
                    "Filter by disease", diseases_opt,
                    format_func=lambda d: pretty(d) if d != "All" else d, key="pf_disease",
                )
            filtered = patient_df if filter_disease == "All" else patient_df[patient_df["disease"] == filter_disease]

            c1, c2, c3 = st.columns(3)
            metric_card("Total Reports", len(filtered), c1)
            metric_card("Avg Risk %", f"{filtered['risk_percent'].mean():.1f}%" if len(filtered) else "—", c2)
            metric_card("Pending Review", int((filtered["status"] == "Pending Doctor Review").sum()), c3)

            st.write("")
            glass_start()
            st.markdown('<div class="section-title">📋 Patient Report Records</div>', unsafe_allow_html=True)
            display_cols = ["patient_report_id", "timestamp", "disease", "patient_name",
                             "risk_percent", "confidence_percent", "risk_level",
                             "recommended_specialist", "status"]
            st.dataframe(
                filtered[display_cols].assign(disease=lambda d: d["disease"].map(pretty)),
                use_container_width=True, hide_index=True,
            )
            glass_end()

    with tab2:
        doctor_df = load_doctor_reports()
        if doctor_df.empty:
            st.info("No doctor reports recorded yet. Complete a review under Doctor Review.")
        else:
            diseases_opt = ["All"] + sorted(doctor_df["disease"].unique().tolist())
            col_a, col_b = st.columns([1, 3])
            with col_a:
                filter_disease = st.selectbox(
                    "Filter by disease", diseases_opt,
                    format_func=lambda d: pretty(d) if d != "All" else d, key="df_disease",
                )
            filtered = doctor_df if filter_disease == "All" else doctor_df[doctor_df["disease"] == filter_disease]

            glass_start()
            st.markdown('<div class="section-title">📋 Doctor Report Records</div>', unsafe_allow_html=True)
            display_cols = ["doctor_report_id", "patient_report_id", "timestamp", "disease",
                             "patient_name", "ai_risk_percent", "ai_risk_level", "final_diagnosis",
                             "follow_up_date"]
            st.dataframe(
                filtered[display_cols].assign(disease=lambda d: d["disease"].map(pretty)),
                use_container_width=True, hide_index=True,
            )
            glass_end()


# ----------------------------------------------------------------------------
# MODEL MANAGER
# ----------------------------------------------------------------------------

elif page.startswith("⚙️"):
    app_header("Model Manager", "Datasets are auto-detected, trained and kept in sync")

    trained = get_diseases()

    glass_start()
    st.markdown('<div class="section-title">🔄 Auto-Sync Status</div>', unsafe_allow_html=True)
    st.caption(
        "Every CSV placed in data/ is automatically preprocessed, compared across "
        "Logistic Regression, SVM, Random Forest and XGBoost, and the best model is saved. "
        "Removing a CSV automatically removes its model — nothing untrained or stale "
        "is ever shown in the app."
    )
    last_summary = st.session_state.get("_last_sync_summary", [])
    newly_trained = [r for r in last_summary if not r.get("skipped") and "error" not in r]
    if newly_trained:
        for r in newly_trained:
            st.markdown(
                f"✅ **{pretty(r['disease'])}** trained → best model: **{r['best_model']}** "
                f"(ROC-AUC: {r['metrics']['roc_auc']:.3f})"
            )
    else:
        st.info("All models are already up to date with their source datasets.")

    if st.button("🔁  Force Retrain All Models", use_container_width=False):
        progress = st.progress(0.0, text="Starting training...")

        def _cb(i, total, name):
            progress.progress(i / total, text=f"Training model {i}/{total}: {pretty(name)}")

        with st.spinner("Training in progress..."):
            summary = train_all(progress_callback=_cb, force=True)
        progress.progress(1.0, text="Training complete!")

        st.session_state["_last_sync_summary"] = summary
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    glass_end()

    if trained:
        st.write("")
        glass_start()
        st.markdown('<div class="section-title">📊 Trained Model Details</div>', unsafe_allow_html=True)
        for disease in trained:
            meta = load_meta(disease)
            with st.expander(f"{pretty(disease)} — {meta['best_model']}"):
                cols = st.columns(4)
                cols[0].metric("Accuracy", f"{meta['metrics']['accuracy']*100:.1f}%")
                cols[1].metric("ROC-AUC", f"{meta['metrics']['roc_auc']:.3f}")
                cols[2].metric("F1 Score", f"{meta['metrics']['f1_score']:.3f}")
                cols[3].metric("Samples", meta["n_samples"])
                st.caption(f"Trained at {meta['trained_at']} · {meta['training_seconds']}s")
                st.plotly_chart(model_comparison_chart(meta["all_results"]), use_container_width=True)
        glass_end()
