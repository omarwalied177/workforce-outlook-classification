"""Workforce Outlook Classifier — Streamlit interface.

Loads the single exported pipeline from the notebook and nothing else, so the
app cannot drift from the analysis: same encoders, same scaler, same class order.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "workforce_outlook_model.joblib"

CLASS_COLORS = {
    "At Risk / Declining": "#c0392b",
    "Transforming": "#e67e22",
    "Stable": "#2980b9",
    "High Demand": "#27ae60",
}
CLASS_BLURB = {
    "High Demand": "Strong growth by 2030, many openings, low exposure to automation.",
    "Transforming": "The role survives, but its daily tasks change substantially as AI is adopted.",
    "Stable": "Steady, moderate demand with limited change expected.",
    "At Risk / Declining": "High exposure to automation and shrinking employment by 2030.",
}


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


artifact = load_artifact(str(MODEL_PATH))
pipeline = artifact["pipeline"]
ordinal_categories = artifact["ordinal_categories"]
metrics = artifact["test_metrics"]
importances = artifact["permutation_importance"]

st.set_page_config(page_title="Workforce Outlook Classifier", page_icon="📊", layout="wide")

st.title("Workforce Outlook Classifier")
st.caption(
    "Predicts the 2030 employment outlook of a job from its profile. "
    f"Model in use: **{artifact['model_name']}** — "
    f"{metrics['accuracy']:.1%} accuracy and {metrics['macro_f1']:.1%} macro F1 on the 4,000 held-out jobs."
)

with st.sidebar:
    st.subheader("How to use it")
    st.write(
        "Set the job profile on the right and press **Predict outlook**. "
        "The bars show the model's probability for each of the four classes; "
        "the confidence line is only meaningful up to the calibration shown below."
    )
    st.subheader("Model card")
    st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Macro F1", f"{metrics['macro_f1']:.1%}")
    st.metric("MCC", f"{metrics['mcc']:.3f}")
    st.metric("Stable recall", f"{metrics['stable_recall']:.1%}")
    st.caption(
        "Trained on 16,000 simulated job records. The two columns that generate the label "
        "(automation risk and projected growth) are excluded, as are the columns derived from them."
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
    left, right = st.columns(2)

    with left:
        st.markdown("**The role**")
        job_title = st.selectbox("Job title", job_titles, index=12)
        industry = st.selectbox("Industry", industries, index=0)
        country = st.selectbox("Labour market", countries, index=0)
        company_size = st.selectbox("Company size", sizes, index=2)
        employment_type = st.selectbox("Employment type", employment, index=0)
        ai_adoption = st.selectbox("AI adoption in the sector", adoption, index=1)

    with right:
        st.markdown("**The requirements and the pay**")
        edu = st.selectbox("Required education", education, index=2)
        exp = st.selectbox("Experience level", experience, index=1)
        salary = st.slider("Median salary (USD per year)", 20_000, 380_000, 110_000, step=5_000)
        remote = st.select_slider(
            "Remote work share", options=[0.0, 0.5, 1.0], value=0.5,
            format_func=lambda v: {0.0: "On-site", 0.5: "Hybrid", 1.0: "Fully remote"}[v],
        )
        transferability = st.slider("Skill transferability (0-1)", 0.10, 0.98, 0.70, step=0.01)
        repetitive = st.slider("Routine / repetitive task share (0-1)", 0.05, 0.99, 0.45, step=0.01)

    submitted = st.form_submit_button("Predict outlook", type="primary", width="stretch")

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

    st.markdown("---")
    top_left, top_right = st.columns([2, 1])
    with top_left:
        st.markdown(
            f"<div style='padding:14px 18px;border-left:6px solid {CLASS_COLORS[best]};"
            f"background:#f7f7f9;border-radius:6px'>"
            f"<div style='font-size:13px;color:#666'>Predicted outlook for 2030</div>"
            f"<div style='font-size:26px;font-weight:700'>{best}</div>"
            f"<div style='font-size:14px;color:#444'>{CLASS_BLURB[best]}</div>"
            f"<div style='font-size:13px;color:#666;margin-top:6px'>model confidence {confidence:.1%}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with top_right:
        if confidence < 0.55:
            st.warning("Low confidence: this profile sits between classes.")
        elif confidence < 0.75:
            st.info("Moderate confidence.")
        else:
            st.success("High confidence.")

    st.markdown("#### Probability across the four classes")
    prob_df = pd.DataFrame({"class": classes, "probability": proba}).set_index("class").loc[
        ["At Risk / Declining", "Transforming", "Stable", "High Demand"]
    ]
    st.bar_chart(prob_df, horizontal=True, color="#2980b9", height=220)
    st.dataframe(
        prob_df.assign(probability=lambda d: d.probability.map("{:.1%}".format)).T,
        width="stretch",
    )

    st.markdown("#### What the model leans on overall")
    imp = pd.Series(importances).sort_values(ascending=False).head(8)
    st.bar_chart(imp, horizontal=True, color="#e67e22", height=260)
    st.caption(
        "Permutation importance on held-out rows: how much macro F1 drops when the column is shuffled. "
        "This is a property of the trained model, not of this one prediction."
    )

with st.expander("What this model does not do"):
    st.write(
        "- It does not use `automation_risk_pct` or `projected_growth_2030`. The dataset generates "
        "`future_outlook` from those two columns, so a model that sees them scores about 100% without "
        "learning anything. The columns derived from them are excluded for the same reason."
    )
    st.write(
        "- It does not predict individual careers. The records are simulated job postings, and the "
        "output is the outlook attached to a profile like this one, not advice for a person."
    )
    st.write(
        "- It is not calibrated at the extremes. Read the probability as a ranking signal, and treat "
        "anything under about 60% as 'this profile sits between two classes'."
    )

st.markdown("---")
st.caption(
    "Course project: Workforce Outlook Classification. "
    "Full analysis, leakage audit and the twelve-model comparison are in the notebook in this repository."
)
