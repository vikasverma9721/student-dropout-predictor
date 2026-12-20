from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Model"
MODEL_PATH = MODEL_DIR / "dropout_model.ubj"
FEATURES_PATH = MODEL_DIR / "dropout_features.joblib"

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #13224a 0%, #070d1e 55%, #050914 100%);
            color: #f8fafc;
            font-size: 16px;
        }
        .block-container {
            max-width: 1080px;
            padding-top: 3.8rem;
            padding-bottom: 3rem;
        }
        h1 {
            font-size: 2.2rem !important;
            font-weight: 700 !important;
            color: #ffffff !important;
            margin-top: 0.25rem !important;
        }
        h2, h3, .stSubheader {
            color: #e2e8f0 !important;
        }
        label, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p,
        .stRadio label span, .stSelectbox label, .stNumberInput label {
            color: #e2e8f0 !important;
            font-size: 0.96rem !important;
            font-weight: 500 !important;
        }
        .stButton > button {
            background: #121b33 !important;
            color: #f8fafc !important;
            border: 1px solid rgba(148, 163, 184, 0.35) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1rem !important;
        }
        .stButton > button:hover {
            border-color: #38bdf8 !important;
            color: #38bdf8 !important;
        }
        .badge {
            display: inline-block;
            font-size: 13px;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 5px 14px;
            border-radius: 999px;
            margin-top: 10px;
            margin-bottom: 10px;
        }
        .inline-format {
            background: rgba(18, 27, 51, 0.95);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 12px;
            padding: 10px 14px 4px 14px;
            margin: 6px 0 12px 0;
        }
        .inline-format > div {
            margin-bottom: 0 !important;
        }
        .warn-box {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 14px;
            color: #fde68a;
            font-size: 0.95rem;
        }
        .outcome-box {
            background: #121b33;
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .outcome-label {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
        }
        .outcome-title {
            font-size: 32px;
            font-weight: 700;
            margin-top: 4px;
        }
        .prob-card {
            background: #121b33;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: rgba(148, 163, 184, 0.18);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 8px;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Default column order if metadata does not include one.
EXPECTED_COLS = [
    "Tuition fees up to date",
    "Scholarship holder",
    "Debtor",
    "Admission grade",
    "Previous qualification (grade)",
    "Age at enrollment",
    "Daytime/evening attendance",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
]
DEFAULT_CLASSES = ["Dropout", "Enrolled", "Graduate"]

# Safe fallback value for the feature kept hidden from the UI.
HIDDEN_DEFAULTS = {
    "Scholarship holder": 0.0,
}

# Input limits and step sizes for each score format.
SCORE_META = {
    "prev": {
        "Percentage": {"range": "0–100", "max": 100.0, "step": 0.1},
        "SGPA": {"range": "0–10", "max": 10.0, "step": 0.01},
    },
    "sem": {
        "SGPA": {"range": "0–10", "max": 10.0, "step": 0.01},
        "Percentage": {"range": "0–100", "max": 100.0, "step": 0.1},
    },
}


def bar_html(label: str, pct: float, color: str) -> str:
    safe_pct = max(0.0, min(100.0, float(pct)))
    return f"""
    <div class="prob-card">
        <div style="display:flex;justify-content:space-between;font-size:14px;color:#f1f5f9;">
            <span>{label}</span>
            <strong>{safe_pct:.1f}%</strong>
        </div>
        <div class="prob-track">
            <div class="prob-fill" style="width:{safe_pct:.1f}%;background:{color};"></div>
        </div>
    </div>
    """


def collect_input_warnings(
    tuition: int,
    debtor: int,
    age: int,
    admission_pct: float,
    enrolled: int,
    evaluations: int,
    approved: int,
    sem_score: float,
) -> list[str]:
    warnings = []
    if evaluations == 0 and approved > 0:
        warnings.append("Passed subjects are entered with zero 1st-semester exams.")
    if evaluations == 0 and sem_score > 0:
        warnings.append("A 1st-semester score is entered with zero exams.")
    if tuition == 1 and debtor == 1:
        warnings.append("Tuition fees are marked up to date while debtor status is also Yes.")
    if age < 17 or age > 45:
        warnings.append("Enrollment age is outside the typical student range (17–45).")
    if admission_pct < 35:
        warnings.append("Admission score is very low and may fall outside common training cases.")
    return warnings


@st.cache_resource
def load_assets():
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    meta = joblib.load(FEATURES_PATH)
    if isinstance(meta, dict):
        cols = meta.get("features") or meta.get("feature_names") or booster.feature_names or EXPECTED_COLS
        classes = meta.get("class_names") or meta.get("classes") or DEFAULT_CLASSES
    else:
        cols = list(meta) if meta is not None else (booster.feature_names or EXPECTED_COLS)
        classes = DEFAULT_CLASSES

    return booster, [str(c) for c in cols], [str(c) for c in classes]


booster, feature_cols, class_names = load_assets()

DEFAULTS = {
    "tuition": 1,
    "debtor": 0,
    "age": 19,
    "attendance": 1,
    "admission_pct": 67.0,
    "prev_scale": "Percentage",
    "prev_score": 78.0,
    "enrolled": 6,
    "evaluations": 6,
    "approved": 5,
    "sem_scale": "SGPA",
    "sem_score": 7.2,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v
if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None
if "result_signature" not in st.session_state:
    st.session_state["result_signature"] = None


def clear_result():
    st.session_state["prediction_result"] = None
    st.session_state["result_signature"] = None


def on_prev_scale_change():
    scale = st.session_state["prev_scale"]
    val = float(st.session_state.get("prev_score", 0.0))
    if scale == "SGPA":
        st.session_state["prev_score"] = round(min(10.0, max(0.0, val / 10.0 if val > 10.0 else val)), 2)
    else:
        st.session_state["prev_score"] = round(min(100.0, max(0.0, val * 10.0 if 0.0 < val <= 10.0 else val)), 1)
    clear_result()


def on_sem_scale_change():
    scale = st.session_state["sem_scale"]
    val = float(st.session_state.get("sem_score", 0.0))
    if scale == "SGPA":
        st.session_state["sem_score"] = round(min(10.0, max(0.0, val / 10.0 if val > 10.0 else val)), 2)
    else:
        st.session_state["sem_score"] = round(min(100.0, max(0.0, val * 10.0 if 0.0 < val <= 10.0 else val)), 1)
    clear_result()


def fill_safe():
    st.session_state.update({
        "tuition": 1, "debtor": 0, "age": 19, "attendance": 1,
        "admission_pct": 67.0, "prev_scale": "Percentage", "prev_score": 78.0,
        "enrolled": 6, "evaluations": 6, "approved": 6,
        "sem_scale": "SGPA", "sem_score": 7.2,
    })
    clear_result()


def fill_risk():
    st.session_state.update({
        "tuition": 0, "debtor": 1, "age": 30, "attendance": 0,
        "admission_pct": 55.0, "prev_scale": "Percentage", "prev_score": 55.0,
        "enrolled": 6, "evaluations": 3, "approved": 0,
        "sem_scale": "SGPA", "sem_score": 0.0,
    })
    clear_result()


def reset_form():
    st.session_state.update(DEFAULTS)
    clear_result()


st.markdown('<span class="badge">Academic Risk Intelligence</span>', unsafe_allow_html=True)
st.title("Student Dropout Prediction")
st.caption("Enter student details and first-semester records to predict the outcome.")

b1, b2, b3, _ = st.columns([1.2, 1.2, 1, 2])
with b1:
    st.button("Fill Sample Student", on_click=fill_safe, use_container_width=True)
with b2:
    st.button("Fill At-Risk Sample", on_click=fill_risk, use_container_width=True)
with b3:
    st.button("Clear Form", on_click=reset_form, use_container_width=True)

st.subheader("Student Profile & 1st Sem Records")
c1, c2 = st.columns(2)

with c1:
    tuition = st.selectbox(
        "Tuition Fees Paid On Time",
        [1, 0],
        format_func=lambda x: "Yes (Up to date)" if x == 1 else "No (Pending)",
        key="tuition",
    )
    debtor = st.selectbox(
        "Fee Debtor Status",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        key="debtor",
    )
    age = st.number_input("Age at Enrollment", min_value=15, max_value=80, step=1, key="age")

    st.markdown('<div class="inline-format">', unsafe_allow_html=True)
    prev_scale = st.radio(
        "Previous Qualification Format",
        ["Percentage", "SGPA"],
        horizontal=True,
        key="prev_scale",
        on_change=on_prev_scale_change,
    )
    pm = SCORE_META["prev"][prev_scale]
    st.markdown("</div>", unsafe_allow_html=True)

    prev_score = st.number_input(
        f"Previous Qualification Score ({pm['range']})",
        min_value=0.0,
        max_value=pm["max"],
        step=pm["step"],
        key="prev_score",
    )
    admission_pct = st.number_input(
        "Admission Score (0–100)",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        key="admission_pct",
    )

with c2:
    attendance = st.selectbox(
        "Class Attendance Mode",
        [1, 0],
        format_func=lambda x: "Daytime" if x == 1 else "Evening",
        key="attendance",
    )
    enrolled = st.number_input("1st Sem Subjects Enrolled", min_value=0, max_value=30, step=1, key="enrolled")
    approved = st.number_input("1st Sem Subjects Passed", min_value=0, max_value=30, step=1, key="approved")

    st.markdown('<div class="inline-format">', unsafe_allow_html=True)
    sem_scale = st.radio(
        "1st Sem Score Format",
        ["SGPA", "Percentage"],
        horizontal=True,
        key="sem_scale",
        on_change=on_sem_scale_change,
    )
    sm = SCORE_META["sem"][sem_scale]
    st.markdown("</div>", unsafe_allow_html=True)

    sem_score = st.number_input(
        f"1st Sem Score ({sm['range']})",
        min_value=0.0,
        max_value=sm["max"],
        step=sm["step"],
        key="sem_score",
    )
    evaluations = st.number_input("1st Sem Exams", min_value=0, max_value=45, step=1, key="evaluations")

submitted = st.button("Predict Outcome", type="primary")

current_signature = (
    int(tuition),
    int(debtor),
    int(age),
    int(attendance),
    round(float(admission_pct), 4),
    prev_scale,
    round(float(prev_score), 4),
    int(enrolled),
    int(evaluations),
    int(approved),
    sem_scale,
    round(float(sem_score), 4),
)

if submitted:
    prev_limit = pm["max"]
    sem_limit = sm["max"]

    if int(approved) > int(enrolled):
        clear_result()
        st.error("1st Sem Subjects Passed cannot be greater than 1st Sem Subjects Enrolled.")
        st.stop()
    if not (0.0 <= float(prev_score) <= prev_limit):
        clear_result()
        st.error(f"Previous qualification score must be between 0 and {prev_limit} for {prev_scale}.")
        st.stop()
    if not (0.0 <= float(sem_score) <= sem_limit):
        clear_result()
        st.error(f"1st semester score must be between 0 and {sem_limit} for {sem_scale}.")
        st.stop()

    warnings = collect_input_warnings(
        tuition=int(tuition),
        debtor=int(debtor),
        age=int(age),
        admission_pct=float(admission_pct),
        enrolled=int(enrolled),
        evaluations=int(evaluations),
        approved=int(approved),
        sem_score=float(sem_score),
    )

    payload = {
        "Tuition fees up to date": float(tuition),
        "Scholarship holder": HIDDEN_DEFAULTS["Scholarship holder"],
        "Debtor": float(debtor),
        "Admission grade": round(float(admission_pct) * 2.0, 2),
        "Previous qualification (grade)": round(
            float(prev_score) * (2.0 if prev_scale == "Percentage" else 20.0), 2
        ),
        "Age at enrollment": float(age),
        "Daytime/evening attendance": float(attendance),
        "Curricular units 1st sem (enrolled)": float(enrolled),
        "Curricular units 1st sem (evaluations)": float(evaluations),
        "Curricular units 1st sem (approved)": float(approved),
        "Curricular units 1st sem (grade)": round(
            float(sem_score) * (2.0 if sem_scale == "SGPA" else 0.2), 2
        ),
    }

    row = {col: payload.get(col.lstrip("#"), 0.0) for col in feature_cols}
    df = pd.DataFrame([row], columns=feature_cols).astype(np.float32)
    dmat = xgb.DMatrix(df, feature_names=feature_cols)
    raw_pred = booster.predict(dmat)[0]

    probs = np.asarray(raw_pred, dtype=float)
    if probs.ndim == 0:
        probs = np.array([1.0 - float(probs), float(probs)], dtype=float)

    n = min(len(class_names), len(probs))
    probs = probs[:n]
    best_idx = int(np.argmax(probs))
    pred_label = str(class_names[best_idx])

    st.session_state["prediction_result"] = {
        "label": pred_label,
        "probs": [float(x) for x in probs],
        "classes": class_names[:n],
        "warnings": warnings,
    }
    st.session_state["result_signature"] = current_signature

result = st.session_state.get("prediction_result")
if result is not None and st.session_state.get("result_signature") != current_signature:
    clear_result()
    result = None

if result is not None:
    pred_label = result["label"]
    probs = result["probs"]
    classes = result["classes"]
    warnings = result.get("warnings", [])
    n = len(classes)

    color_map = {"dropout": "#ef4444", "enrolled": "#f59e0b", "graduate": "#22c55e"}
    outcome_color = color_map.get(pred_label.lower(), "#38bdf8")

    st.subheader("Prediction Summary")

    if warnings:
        items_html = "".join(f"<li>{w}</li>" for w in warnings)
        st.markdown(
            f"""
            <div class="warn-box">
                <strong>Input Check Alerts (Model may be unreliable):</strong>
                <ul style="margin:6px 0 0 18px;">{items_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="outcome-box">
            <div class="outcome-label">Predicted Final Outcome</div>
            <div class="outcome-title" style="color:{outcome_color};">{pred_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_cols = st.columns(n)
    for i in range(n):
        c_name = classes[i]
        prob = probs[i]
        c_color = color_map.get(c_name.lower(), "#38bdf8")
        with p_cols[i]:
            st.markdown(bar_html(c_name, prob * 100, c_color), unsafe_allow_html=True)

st.caption("Early risk insight based on 1st-sem and fee records.")