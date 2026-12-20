"""Workforce Outlook Classifier — Streamlit interface.

Loads the single exported pipeline from the notebook and nothing else, so the app
cannot drift from the analysis: same encoders, same scaler, same class order.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "workforce_outlook_model.joblib"
REPO_URL = "https://github.com/omarwalied177/workforce-outlook-classification"

INK = "#0f172a"
MUTED = "#64748b"
LINE = "#e4e7ec"
ACCENT = "#1d4ed8"
CLASS_COLORS = {
    "At Risk / Declining": "#b42318",
    "Transforming": "#b54708",
    "Stable": "#1d4ed8",
    "High Demand": "#067647",
}
CLASS_BLURB = {
    "High Demand": "Strong growth by 2030, many openings, low exposure to automation.",
    "Transforming": "The role survives, but its daily tasks change substantially as AI is adopted.",
    "Stable": "Steady, moderate demand with limited change expected.",
    "At Risk / Declining": "High exposure to automation and shrinking employment by 2030.",
}
ORDER = ["At Risk / Declining", "Transforming", "Stable", "High Demand"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
.stApp { background: #f7f8fa; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1120px; }

h1, h2, h3, h4 { color: #0f172a; letter-spacing: -0.02em; }
h1 { font-size: 2.05rem !important; font-weight: 700 !important; margin-bottom: 0.15rem !important; }
p, label, .stMarkdown { color: #334155; }

.hero-sub { color: #64748b; font-size: 0.98rem; line-height: 1.55; margin: 0.1rem 0 1.1rem 0; max-width: 760px; }

.chip-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 1.6rem 0; }
.chip { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 10px;
        padding: 10px 14px; min-width: 118px; }
.chip .k { display: block; font-size: 0.70rem; letter-spacing: 0.06em; text-transform: uppercase;
           color: #64748b; font-weight: 600; }
.chip .v { display: block; font-size: 1.18rem; font-weight: 650; color: #0f172a; margin-top: 2px; }

div[data-testid="stForm"] { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px;
                            padding: 1.15rem 1.25rem 1.35rem 1.25rem; }
div[data-testid="stForm"] label { font-size: 0.82rem; font-weight: 500; color: #475569; }
.grp { font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #64748b;
       font-weight: 700; margin: 0.1rem 0 0.55rem 0; }

.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    width: 100%; background: #1d4ed8; color: #ffffff; border: none; border-radius: 10px;
    padding: 0.62rem 1rem; font-weight: 600; font-size: 0.95rem; letter-spacing: 0.01em;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: #1e40af; color: #ffffff;
}
.stButton > button p, div[data-testid="stFormSubmitButton"] > button p,
.stButton > button span, div[data-testid="stFormSubmitButton"] > button span {
    color: #ffffff !important; font-weight: 600;
}

.result { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px;
          padding: 1.1rem 1.25rem; }
.result .eyebrow { font-size: 0.70rem; letter-spacing: 0.08em; text-transform: uppercase;
                   color: #64748b; font-weight: 700; }
.result .verdict { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; margin: 0.15rem 0 0.2rem 0; }
.result .blurb { color: #475569; font-size: 0.92rem; }
.pill { display: inline-block; margin-top: 0.7rem; padding: 4px 10px; border-radius: 999px;
        font-size: 0.76rem; font-weight: 600; }

.bars { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 1rem 1.25rem 1.15rem; }
.bar-row { display: grid; grid-template-columns: 168px 1fr 54px; align-items: center;
           gap: 12px; margin: 7px 0; }
.bar-label { font-size: 0.83rem; color: #334155; }
.bar-track { background: #f1f3f6; border-radius: 6px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 6px; }
.bar-value { font-size: 0.82rem; color: #475569; text-align: right; font-variant-numeric: tabular-nums; }

.sec { font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #64748b;
       font-weight: 700; margin: 1.7rem 0 0.6rem 0; }
.foot { margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid #e4e7ec;
        color: #64748b; font-size: 0.80rem; }
.foot a { color: #1d4ed8; text-decoration: none; }
div[data-testid="stExpander"] { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 12px; }
</style>
"""


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)


def engineer(row: dict, ordinal_categories: dict) -> pd.DataFrame:
    """Recreate the four engineered features exactly as the notebook defines them."""
    df = pd.DataFrame([row])
    df["seniority_index"] = (
        df["required_education"].map({k: i for i, k in enumerate(ordinal_categories["required_education"])})
        + df["experience_level"].map({k: i for i, k in enumerate(ordinal_categories["experience_level"])})
    )
    df["salary_log"] = np.log1p(df["median_salary_usd"])
    df["is_remote"] = (df["remote_work_ratio"] >= 0.5).astype(int)
    df["fully_remote"] = (df["remote_work_ratio"] >= 1.0).astype(int)
    return df


def bars(rows, unit=""):
    """Render a list of (label, value 0-1, colour, display text) as a bar block."""
    out = ['<div class="bars">']
    for label, value, colour, text in rows:
        width = max(0.0, min(1.0, float(value))) * 100
        out.append(
            f'<div class="bar-row"><div class="bar-label">{label}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;background:{colour}"></div></div>'
            f'<div class="bar-value">{text}{unit}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


artifact = load_artifact(str(MODEL_PATH))
pipeline = artifact["pipeline"]
ordinal_categories = artifact["ordinal_categories"]
metrics = artifact["test_metrics"]
importances = artifact["permutation_importance"]

st.set_page_config(page_title="Workforce Outlook Classifier", page_icon="📊", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("# Workforce Outlook Classifier")
st.markdown(
    '<div class="hero-sub">Give it a job profile and it predicts the 2030 employment outlook across four classes. '
    "Trained on 16,000 simulated job records; the two columns that generate the label (automation risk and projected "
    "growth) are excluded, along with every column derived from them.</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="chip-row">
      <div class="chip"><span class="k">Model</span><span class="v" style="font-size:0.95rem">{artifact['model_name']}</span></div>
      <div class="chip"><span class="k">Accuracy</span><span class="v">{metrics['accuracy']:.1%}</span></div>
      <div class="chip"><span class="k">Macro F1</span><span class="v">{metrics['macro_f1']:.1%}</span></div>
      <div class="chip"><span class="k">MCC</span><span class="v">{metrics['mcc']:.3f}</span></div>
      <div class="chip"><span class="k">Stable recall</span><span class="v">{metrics['stable_recall']:.1%}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

job_titles = [
    "Data Entry & Administrative Clerk", "Telemarketer & Outbound Sales",
    "Bookkeeping & Payroll Clerk", "Customer Support Representative",
    "Manual QA Software Tester", "Junior Copywriter & Content Writer",
    "Paralegal & Legal Assistant", "Graphic Designer",
    "Supply Chain Logistics Coordinator", "Digital Marketing Strategist",
    "Financial Quantitative Analyst", "Software Developer (Full Stack)",
    "Data Scientist", "Product Manager (AI)", "Cybersecurity Analyst",
    "Robotics & Automation Engineer", "Cloud Solutions Architect",
    "Renewable Energy Technician", "AI & Machine Learning Engineer",
    "Nurse Practitioner",
]
industries = ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing", "Media", "Energy", "Legal"]
countries = ["United States", "United Kingdom", "Germany", "Canada", "Australia", "Singapore", "Remote (Global)"]
sizes = ["Startup (1-50)", "Mid-Market (51-500)", "Enterprise (500+)"]
employment = ["Full-time", "Contractor", "Hybrid/Flexible"]
education = ["High School", "Associate", "Bachelor's", "Master's"]
experience = ["Entry", "Mid", "Senior", "Executive"]
adoption = ["Moderate", "High", "Transformative"]

with st.form("job_profile"):
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="grp">The role</div>', unsafe_allow_html=True)
        job_title = st.selectbox("Job title", job_titles, index=12)
        industry = st.selectbox("Industry", industries, index=0)
        country = st.selectbox("Labour market", countries, index=0)
        company_size = st.selectbox("Company size", sizes, index=2)
        employment_type = st.selectbox("Employment type", employment, index=0)
        ai_adoption = st.selectbox("AI adoption in the sector", adoption, index=1)

    with right:
        st.markdown('<div class="grp">Requirements and pay</div>', unsafe_allow_html=True)
        edu = st.selectbox("Required education", education, index=2)
        exp = st.selectbox("Experience level", experience, index=1)
        salary = st.slider("Median salary (USD per year)", 20_000, 380_000, 110_000, step=5_000)
        remote = st.select_slider(
            "Remote work share", options=[0.0, 0.5, 1.0], value=0.5,
            format_func=lambda v: {0.0: "On-site", 0.5: "Hybrid", 1.0: "Fully remote"}[v],
        )
        transferability = st.slider("Skill transferability (0-1)", 0.10, 0.98, 0.70, step=0.01)
        repetitive = st.slider("Routine / repetitive task share (0-1)", 0.05, 0.99, 0.45, step=0.01)

    submitted = st.form_submit_button("Predict outlook", width="stretch")

if submitted:
    row = {
        "job_title": job_title,
        "industry": industry,
        "country": country,
        "company_size": company_size,
        "employment_type": employment_type,
        "required_education": edu,
        "experience_level": exp,
        "ai_adoption_level": ai_adoption,
        "median_salary_usd": float(salary),
        "remote_work_ratio": float(remote),
        "skill_transferability": float(transferability),
        "repetitive_task_score": float(repetitive),
    }
    frame = engineer(row, ordinal_categories)[artifact["features"]]
    proba = pipeline.predict_proba(frame)[0]
    classes = list(pipeline.classes_)
    best = classes[int(np.argmax(proba))]
    confidence = float(np.max(proba))
    colour = CLASS_COLORS[best]

    if confidence >= 0.75:
        pill_bg, pill_fg, pill_text = "#ecfdf3", "#067647", "high confidence"
    elif confidence >= 0.55:
        pill_bg, pill_fg, pill_text = "#fffaeb", "#b54708", "moderate confidence"
    else:
        pill_bg, pill_fg, pill_text = "#fef3f2", "#b42318", "low confidence — this profile sits between classes"

    st.markdown('<div class="sec">Prediction</div>', unsafe_allow_html=True)
    res_left, res_right = st.columns([1.15, 1], gap="large")
    with res_left:
        st.markdown(
            f"""
            <div class="result" style="border-left:5px solid {colour}">
              <div class="eyebrow">Expected outlook by 2030</div>
              <div class="verdict" style="color:{colour}">{best}</div>
              <div class="blurb">{CLASS_BLURB[best]}</div>
              <span class="pill" style="background:{pill_bg};color:{pill_fg}">
                {confidence:.1%} · {pill_text}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with res_right:
        st.markdown('<div class="grp">Probability by class</div>', unsafe_allow_html=True)
        prob_map = dict(zip(classes, proba))
        st.markdown(
            bars([(c, prob_map[c], CLASS_COLORS[c], f"{prob_map[c]:.1%}") for c in ORDER]),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec">What the model leans on overall</div>', unsafe_allow_html=True)
    imp = pd.Series(importances).sort_values(ascending=False).head(6)
    top = float(imp.iloc[0]) if len(imp) else 1.0
    st.markdown(
        bars([(k.replace("_", " "), v / top if top else 0, "#334155", f"{v:.3f}") for k, v in imp.items()]),
        unsafe_allow_html=True,
    )
    st.caption(
        "Permutation importance on held-out rows: how much macro F1 drops when the column is shuffled. "
        "A property of the trained model, not of this one prediction."
    )

with st.expander("What this model does not do"):
    st.write(
        "- It does not use `automation_risk_pct` or `projected_growth_2030`. The dataset generates "
        "`future_outlook` from those two columns, so a model that sees them scores about 100% without "
        "learning anything. The columns derived from them are excluded for the same reason."
    )
    st.write(
        "- It does not predict individual careers. The records are simulated job postings, and the output is "
        "the outlook attached to a profile like this one, not advice for a person."
    )
    st.write(
        "- It is not calibrated at the extremes. Read the probability as a ranking signal, and treat anything "
        "under about 60% as 'this profile sits between two classes'."
    )

st.markdown(
    f'<div class="foot">Course project: Workforce Outlook Classification · '
    f'<a href="{REPO_URL}" target="_blank">notebook, leakage audit and the twelve-model comparison</a></div>',
    unsafe_allow_html=True,
)
