"""Workforce Outlook Classifier — Streamlit interface.

Loads the single exported pipeline from the notebook and nothing else, so the app
cannot drift from the analysis: same encoders, same scaler, same class order.

Both entry points — the single profile form and the batch CSV upload — call the
same `engineer_frame()` and the same pipeline, so a row typed into the form and
the same row inside a CSV get the same answer.
"""

import difflib
import io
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
# The artifact stores the class name; the report writes it with spaces.
MODEL_LABELS = {
    "HistGradientBoosting": "Hist Gradient Boosting",
    "GradientBoost": "Gradient Boosting",
    "RandomForest": "Random Forest",
}

RAW_COLUMNS = [
    "job_title", "industry", "country", "company_size", "employment_type",
    "required_education", "experience_level", "ai_adoption_level",
    "median_salary_usd", "remote_work_ratio", "skill_transferability", "repetitive_task_score",
]
NUMERIC_COLUMNS = ["median_salary_usd", "remote_work_ratio", "skill_transferability", "repetitive_task_score"]
NUMERIC_BOUNDS = {
    "median_salary_usd": (1.0, 1_000_000.0, "a positive salary in USD"),
    "remote_work_ratio": (0.0, 1.0, "a share between 0 and 1"),
    "skill_transferability": (0.0, 1.0, "a score between 0 and 1"),
    "repetitive_task_score": (0.0, 1.0, "a score between 0 and 1"),
}
MAX_BATCH_ROWS = 5000
MAX_TABLE_ROWS = 50
# Ranges the training data actually covers (min and max of each numeric column).
SWEEP_RANGE = {
    "median_salary_usd": (20676.0, 378845.0),
    "remote_work_ratio": (0.0, 1.0),
    "skill_transferability": (0.10, 0.98),
    "repetitive_task_score": (0.05, 0.99),
}
FIELD_LABELS = {
    "job_title": "job title",
    "industry": "industry",
    "country": "labour market",
    "company_size": "company size",
    "employment_type": "employment type",
    "required_education": "required education",
    "experience_level": "experience level",
    "ai_adoption_level": "AI adoption in the sector",
    "median_salary_usd": "median salary",
    "remote_work_ratio": "remote work share",
    "skill_transferability": "skill transferability",
    "repetitive_task_score": "routine task share",
}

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

.stButton > button, div[data-testid="stFormSubmitButton"] > button,
.stDownloadButton > button {
    width: 100%; background: #1d4ed8; color: #ffffff; border: none; border-radius: 10px;
    padding: 0.62rem 1rem; font-weight: 600; font-size: 0.95rem; letter-spacing: 0.01em;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover,
.stDownloadButton > button:hover {
    background: #1e40af; color: #ffffff;
}
.stButton > button p, div[data-testid="stFormSubmitButton"] > button p,
.stButton > button span, div[data-testid="stFormSubmitButton"] > button span,
.stDownloadButton > button p, .stDownloadButton > button span {
    color: #ffffff !important; font-weight: 600;
}

/* tabs, styled to the same palette instead of the default underline chrome */
[role="tablist"] { gap: 24px; border-bottom: 1px solid #e4e7ec; margin-bottom: 1.3rem; }
[data-testid="stTab"] { padding: 8px 0 10px 0; }
[data-testid="stTab"] p { font-size: 0.74rem !important; letter-spacing: 0.08em;
    text-transform: uppercase; font-weight: 700; color: #64748b; }
[data-testid="stTab"][aria-selected="true"] p { color: #1d4ed8; }
[data-testid="stTab"] .react-aria-SelectionIndicator { background: #1d4ed8 !important; height: 2px; }

/* file uploader, kept in the same card language */
[data-testid="stFileUploaderDropzone"] { background: #ffffff; border: 1px dashed #cbd5e1;
    border-radius: 12px; padding: 0.9rem 1.1rem; }
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #64748b; font-size: 0.80rem; }
[data-testid="stFileUploaderDropzone"] button { background: #ffffff; border: 1px solid #e4e7ec;
    border-radius: 8px; }
[data-testid="stFileUploaderDropzone"] button p { color: #1d4ed8 !important; font-weight: 600; }
[data-testid="stFileUploaderDropzone"] button span[data-testid="stIconMaterial"] { color: #1d4ed8; }
[data-testid="stFileUploaderFile"] { color: #334155; font-size: 0.85rem; }
[data-testid="stFileUploaderFile"] span { color: #334155; }

.result { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px;
          padding: 1.1rem 1.25rem; }
.result .eyebrow { font-size: 0.70rem; letter-spacing: 0.08em; text-transform: uppercase;
                   color: #64748b; font-weight: 700; }
.result .verdict { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; margin: 0.15rem 0 0.2rem 0; }
.result .blurb { color: #475569; font-size: 0.92rem; }
.pill { display: inline-block; margin-top: 0.7rem; padding: 4px 10px; border-radius: 999px;
        font-size: 0.76rem; font-weight: 600; }

.bars { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 1rem 1.25rem 1.15rem; }
.bar-row { display: grid; grid-template-columns: 168px 1fr 84px; align-items: center;
           gap: 12px; margin: 7px 0; }
.bar-label { font-size: 0.83rem; color: #334155; }
.bar-track { background: #f1f3f6; border-radius: 6px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 6px; }
.bar-value { font-size: 0.82rem; color: #475569; text-align: right; font-variant-numeric: tabular-nums; }

.sec { font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: #64748b;
       font-weight: 700; margin: 1.7rem 0 0.6rem 0; }
.note { color: #64748b; font-size: 0.82rem; line-height: 1.5; margin: 0.4rem 0 0 0; }
.warn { background: #fffaeb; border: 1px solid #f3d9a4; border-radius: 12px; padding: 0.85rem 1rem;
        color: #7a4a08; font-size: 0.86rem; line-height: 1.5; }
.bad { background: #fef3f2; border: 1px solid #f4c9c4; border-radius: 12px; padding: 0.85rem 1rem;
       color: #912018; font-size: 0.86rem; line-height: 1.5; }

.tbl { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e4e7ec;
       border-radius: 12px; overflow: hidden; font-size: 0.85rem; }
.tbl th { text-align: left; font-size: 0.68rem; letter-spacing: 0.06em; text-transform: uppercase;
          color: #64748b; font-weight: 700; padding: 9px 12px; border-bottom: 1px solid #e4e7ec; }
.tbl td { padding: 8px 12px; border-bottom: 1px solid #f1f3f6; color: #334155; }
.tbl tr:last-child td { border-bottom: none; }
.tbl .num { text-align: right; font-variant-numeric: tabular-nums; color: #475569; }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 7px; }
.mono { font-variant-numeric: tabular-nums; }

.foot { margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid #e4e7ec;
        color: #64748b; font-size: 0.80rem; }
.foot a { color: #1d4ed8; text-decoration: none; }

/* the theme's own accent is red, which is not in this palette */
html, body, .stApp { --primary-color: #1d4ed8 !important; }
div[data-testid="stSlider"] div[role="group"] > div > div:first-child {
    background-image: linear-gradient(#1d4ed8, #1d4ed8) !important; opacity: 0.22; }
div[data-testid="stSlider"] div[role="group"] > div > div[data-rac][style*="position: absolute"] {
    background-color: #1d4ed8 !important; }
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p { color: #1d4ed8 !important; }
div[data-testid="stSlider"] [data-testid="stSliderTickBar"] p { color: #94a3b8 !important; font-size: 0.74rem !important; }
div[data-testid="stExpander"] { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 12px; }
</style>
"""


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)


def engineer_frame(df: pd.DataFrame, ordinal_categories: dict) -> pd.DataFrame:
    """Recreate the four engineered features exactly as the notebook defines them.

    Works on one row or on many; the single form passes a one-row frame, so both
    paths share this function rather than copying its logic.
    """
    out = df.copy()
    out["seniority_index"] = (
        out["required_education"].map({k: i for i, k in enumerate(ordinal_categories["required_education"])})
        + out["experience_level"].map({k: i for i, k in enumerate(ordinal_categories["experience_level"])})
    )
    out["salary_log"] = np.log1p(out["median_salary_usd"])
    out["is_remote"] = (out["remote_work_ratio"] >= 0.5).astype(int)
    out["fully_remote"] = (out["remote_work_ratio"] >= 1.0).astype(int)
    return out


def engineer(row: dict, ordinal_categories: dict) -> pd.DataFrame:
    """Single-row entry point: the form's dict goes through the same frame builder."""
    return engineer_frame(pd.DataFrame([row]), ordinal_categories)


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


def table(headers, rows_html):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(rows_html)
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_").replace("__", "_")


class RawFrameModel:
    """The exported artifact, wrapped so it takes raw rows.

    The notebook exports the classifier that was scored (it takes the 52-column
    processed matrix) together with the fitted preprocessors as separate objects.
    This puts them back in the order the notebook used, so the app cannot re-fit,
    reorder or skip a step: numeric block (median impute, then scale), ordinal block
    (mode impute, then ordinal encode), nominal block (one-hot), concatenated in
    that order.
    """

    def __init__(self, art):
        pre = art["preprocessors"]
        self._num_steps = (pre["num_imputer"], pre["scaler"])
        self._ord_steps = (pre["ord_imputer"], pre["ord_encoder"])
        self._nom = pre["nom_encoder"]
        self._clf = art["pipeline"]
        self._numeric = list(art["numeric"])
        self._ordinal = list(art["ordinal"])
        self._nominal = list(art["nominal"])

    @property
    def classes_(self):
        return self._clf.classes_

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        num = frame[self._numeric].astype(float).to_numpy()
        for step in self._num_steps:
            num = step.transform(num)
        ordn = frame[self._ordinal].to_numpy(dtype=object)
        for step in self._ord_steps:
            ordn = step.transform(ordn)
        nom = self._nom.transform(frame[self._nominal].to_numpy(dtype=object))
        return np.hstack(
            [np.asarray(num, dtype=float), np.asarray(ordn, dtype=float), np.asarray(nom, dtype=float)]
        )

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self._clf.predict_proba(self.transform(frame))


artifact = load_artifact(str(MODEL_PATH))
ordinal_categories = artifact["ordinal_categories"]
pipeline = RawFrameModel(artifact)
metrics = artifact["test_metrics"]
classes = list(pipeline.classes_)

# The categories the model was trained on, read off its own fitted encoder, so the
# batch validator and the form cannot disagree about what a valid value is.
nominal_categories = {
    col: [str(c) for c in cats]
    for col, cats in zip(artifact["nominal"], artifact["preprocessors"]["nom_encoder"].categories_)
}

FIELD_NAMES = {
    "median_salary_usd": "Median salary",
    "remote_work_ratio": "Remote work share",
    "skill_transferability": "Skill transferability",
    "repetitive_task_score": "Routine task share",
    "seniority_index": "Seniority index",
    "salary_log": "Salary (log)",
    "is_remote": "Hybrid or remote",
    "fully_remote": "Fully remote",
    "required_education": "Required education",
    "experience_level": "Experience level",
    "ai_adoption_level": "AI adoption in the sector",
    "job_title": "Job title",
    "industry": "Industry",
    "country": "Labour market",
    "company_size": "Company size",
    "employment_type": "Employment type",
}


def importance_by_field(art) -> pd.Series:
    """Permutation importance summed back from the encoded columns onto its field.

    The notebook measures importance on the 52 processed columns, so a job title is
    spread over 20 one-hot columns. Summing them back is what makes the number
    readable next to the field the form actually asks for.
    """
    grouped = {}
    for name, value in art["permutation_importance"].items():
        field = name
        for col in art["nominal"]:
            if name.startswith(f"{col}_"):
                field = col
                break
        grouped[field] = grouped.get(field, 0.0) + float(value)
    return pd.Series(grouped).sort_values(ascending=False)


def plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"

TEMPLATE_ROWS = [
    {"job_title": "Nurse Practitioner", "industry": "Healthcare", "country": "United Kingdom",
     "company_size": "Startup (1-50)", "employment_type": "Full-time", "required_education": "Master's",
     "experience_level": "Mid", "ai_adoption_level": "Moderate", "median_salary_usd": 121348,
     "remote_work_ratio": 0.5, "skill_transferability": 0.80, "repetitive_task_score": 0.26},
    {"job_title": "AI & Machine Learning Engineer", "industry": "Technology", "country": "United Kingdom",
     "company_size": "Startup (1-50)", "employment_type": "Full-time", "required_education": "Master's",
     "experience_level": "Mid", "ai_adoption_level": "Transformative", "median_salary_usd": 165226,
     "remote_work_ratio": 1.0, "skill_transferability": 0.98, "repetitive_task_score": 0.15},
    {"job_title": "Data Entry & Administrative Clerk", "industry": "Finance", "country": "United States",
     "company_size": "Enterprise (500+)", "employment_type": "Full-time", "required_education": "High School",
     "experience_level": "Entry", "ai_adoption_level": "High", "median_salary_usd": 32000,
     "remote_work_ratio": 0.0, "skill_transferability": 0.22, "repetitive_task_score": 0.91},
]
TEMPLATE_CSV = pd.DataFrame(TEMPLATE_ROWS)[RAW_COLUMNS].to_csv(index=False)


def read_csv(data: bytes):
    """Parse an upload, or return a message that explains why it could not be parsed."""
    if not data or not data.strip():
        return None, "The file is empty."
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            frame = pd.read_csv(io.BytesIO(data), encoding=encoding)
        except pd.errors.EmptyDataError:
            return None, "The file has no rows in it."
        except pd.errors.ParserError as exc:
            last_error = f"The file could not be read as CSV ({exc})."
            continue
        except UnicodeDecodeError as exc:
            last_error = f"The file is not text in a readable encoding ({exc})."
            continue
        frame.columns = [str(c).strip() for c in frame.columns]
        return frame, None
    return None, last_error or "The file could not be read as CSV."


def validate(frame: pd.DataFrame):
    """Return (parsed frame, list of per-row reason lists). Empty list = row is usable."""
    out = frame.copy()
    reasons = [[] for _ in range(len(out))]

    def flag(index, message):
        if len(reasons[index]) < 3:
            reasons[index].append(message)

    for col in NUMERIC_COLUMNS:
        raw = out[col].tolist()
        parsed = pd.to_numeric(out[col], errors="coerce").tolist()
        low, high, described = NUMERIC_BOUNDS[col]
        for i, (raw_value, value) in enumerate(zip(raw, parsed)):
            if pd.isna(raw_value) or str(raw_value).strip() == "":
                flag(i, f"{col} is empty")
            elif pd.isna(value):
                flag(i, f"{col} is not a number: {str(raw_value).strip()[:20]!r}")
            elif not (low <= float(value) <= high):
                flag(i, f"{col} = {float(value):g} is outside {described}")
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col, allowed in list(ordinal_categories.items()) + list(nominal_categories.items()):
        cleaned = []
        for i, value in enumerate(out[col].tolist()):
            if pd.isna(value) or str(value).strip() == "":
                flag(i, f"{col} is empty")
                cleaned.append(np.nan)
                continue
            text = str(value).strip()
            cleaned.append(text)
            if text in allowed:
                continue
            guess = difflib.get_close_matches(text, allowed, n=1, cutoff=0.7)
            if guess:
                flag(i, f"{col} {text!r} is not a known value, did you mean {guess[0]!r}?")
            else:
                flag(i, f"{col} {text!r} is not one of the {len(allowed)} values the model was trained on")
        out[col] = pd.Series(cleaned, index=out.index, dtype=object)

    blank = out[RAW_COLUMNS].apply(
        lambda row: all(pd.isna(v) or str(v).strip() == "" for v in row), axis=1
    ).tolist()
    for i, is_blank in enumerate(blank):
        if is_blank:
            reasons[i] = ["every field is empty"]
    return out, reasons


def predict_rows(frame: pd.DataFrame):
    """Predict a frame that already passed validation, through the shared pipeline."""
    features = engineer_frame(frame, ordinal_categories)[artifact["features"]]
    proba = pipeline.predict_proba(features)
    return proba


def sweep_row(row: dict, target_class: str):
    """Move one field at a time across its whole range, every other field held fixed.

    Returns, per field, the lowest and highest probability of `target_class` that
    field alone can produce for this row, and which value produces each end.
    """
    index = classes.index(target_class)
    out = []
    for col in RAW_COLUMNS:
        if col in NUMERIC_COLUMNS:
            low, high = SWEEP_RANGE[col]
            values = np.linspace(low, high, 9)
        else:
            values = ordinal_categories.get(col) or nominal_categories.get(col) or []
        variants = pd.DataFrame([{**row, col: value} for value in values])[RAW_COLUMNS]
        proba = predict_rows(variants)[:, index]
        out.append({
            "field": col,
            "own": row[col],
            "low": float(proba.min()),
            "high": float(proba.max()),
            "spread": float(proba.max() - proba.min()),
            "low_at": values[int(np.argmin(proba))],
            "high_at": values[int(np.argmax(proba))],
        })
    return sorted(out, key=lambda item: -item["spread"])


def show_value(field: str, value) -> str:
    if field == "median_salary_usd":
        return f"${float(value):,.0f}"
    if field in NUMERIC_COLUMNS:
        return f"{float(value):.2f}"
    return str(value)


st.set_page_config(page_title="Workforce Outlook Classifier", page_icon="📊", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("# Workforce Outlook Classifier")
st.markdown(
    '<div class="hero-sub">Predict the 2030 employment outlook of a job profile, one at a time or a whole CSV at once. '
    "Trained on 12,800 job records from the course dataset and scored on 4,000 held-out rows; the two columns that "
    "generate the label (automation risk and projected growth) are excluded, along with every column derived from "
    "them.</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="chip-row">
      <div class="chip"><span class="k">Model</span><span class="v" style="font-size:0.95rem">{MODEL_LABELS.get(artifact['model_name'], artifact['model_name'])}</span></div>
      <div class="chip"><span class="k">Test accuracy</span><span class="v">{metrics['accuracy']:.1%}</span></div>
      <div class="chip"><span class="k">Macro F1</span><span class="v">{metrics['macro_f1']:.1%}</span></div>
      <div class="chip"><span class="k">Stable recall</span><span class="v">{metrics['stable_recall']:.1%}</span></div>
      <div class="chip"><span class="k">Rank by macro F1</span><span class="v">1 of 11</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Measured on the 4,000 held-out test rows with the model this app loads. The notebook's own run of the same "
    "configuration scores 91.2% accuracy, 84.5% macro F1 and 90.5% Stable recall; the half-point difference is the "
    "scikit-learn build, not the data, the seed or the split."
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

single_tab, batch_tab = st.tabs(["Single profile", "Batch CSV"])

with single_tab:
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
        imp = importance_by_field(artifact).head(6)
        top = float(imp.iloc[0]) if len(imp) else 1.0
        st.markdown(
            bars([
                (FIELD_NAMES.get(k, k), v / top if top else 0, "#334155", f"{v:.3f}")
                for k, v in imp.items()
            ]),
            unsafe_allow_html=True,
        )
        st.caption(
            "Permutation importance on the test rows: how much macro F1 drops when the column is shuffled, summed "
            "back from the encoded columns onto the field it came from. A property of the trained model, not of this "
            "one prediction."
        )

        st.markdown('<div class="sec">What moved this prediction</div>', unsafe_allow_html=True)
        sweeps = sweep_row(row, best)
        shown = sweeps[:5]
        sweep_rows = []
        for item in shown:
            sweep_rows.append(
                f'<tr><td>{FIELD_LABELS[item["field"]]}</td>'
                f'<td class="mono">{show_value(item["field"], item["own"])}</td>'
                f'<td class="num">{item["low"]:.0%} \u2192 {item["high"]:.0%}</td>'
                f'<td>{show_value(item["field"], item["high_at"])}</td></tr>'
            )
        st.markdown(
            table(
                ["field", "your value", f'probability of "{best}" across that field', "value that pushes it highest"],
                sweep_rows,
            ),
            unsafe_allow_html=True,
        )
        rest = sweeps[5:]
        rest_note = ""
        if rest:
            rest_note = (
                f" The {len(rest)} fields not shown move it by less than "
                f"{rest[0]['spread'] * 100:.0f} points each."
            )
        st.caption(
            "Each field is moved across its whole range with your other eleven values held fixed, and the range "
            "shown is how far the probability of this class travels. That is a statement about this row only, "
            "not about the model overall." + rest_note
        )

with batch_tab:
    st.markdown(
        '<div class="note">Upload a CSV with one job profile per row and the same twelve columns the form uses. '
        f"Every row gets a predicted class and the four class probabilities; up to {MAX_BATCH_ROWS:,} rows per file. "
        "Rows the app cannot read are listed with the reason instead of being dropped or guessed at.</div>",
        unsafe_allow_html=True,
    )

    template_col, columns_col = st.columns([1, 1.4], gap="large")
    with template_col:
        st.download_button(
            "Download a template CSV",
            data=TEMPLATE_CSV,
            file_name="workforce_batch_template.csv",
            mime="text/csv",
        )
    with columns_col:
        with st.expander("The twelve columns it expects"):
            rows_html = []
            for col in RAW_COLUMNS:
                if col in NUMERIC_COLUMNS:
                    low, high, described = NUMERIC_BOUNDS[col]
                    detail = f"number, {described}"
                else:
                    allowed = (ordinal_categories.get(col) or nominal_categories.get(col) or [])
                    detail = ", ".join(allowed)
                rows_html.append(f'<tr><td class="mono">{col}</td><td>{detail}</td></tr>')
            st.markdown(table(["column", "accepted values"], rows_html), unsafe_allow_html=True)

    upload = st.file_uploader("Job records (CSV)", type=["csv"], label_visibility="collapsed")

    if upload is None:
        st.markdown(
            '<div class="note">No file uploaded yet. The single-profile tab works as before.</div>',
            unsafe_allow_html=True,
        )
    else:
        frame, error = read_csv(upload.getvalue())
        if error is not None:
            st.markdown(f'<div class="bad">{error}</div>', unsafe_allow_html=True)
        else:
            missing = [c for c in RAW_COLUMNS if c not in frame.columns]
            if missing:
                st.markdown(
                    '<div class="bad">This file is missing '
                    + (f"{len(missing)} of the twelve required columns: " if len(missing) > 1 else "a required column: ")
                    + ", ".join(f"<code>{c}</code>" for c in missing)
                    + ". Nothing was predicted. Use the template above for the exact column names.</div>",
                    unsafe_allow_html=True,
                )
            elif len(frame) == 0:
                st.markdown('<div class="bad">The file has a header but no data rows.</div>', unsafe_allow_html=True)
            elif len(frame) > MAX_BATCH_ROWS:
                st.markdown(
                    f'<div class="bad">This file has {len(frame):,} rows and the app handles up to '
                    f"{MAX_BATCH_ROWS:,} per upload. Nothing was predicted. Split the file and upload the parts.</div>",
                    unsafe_allow_html=True,
                )
            else:
                parsed, reasons = validate(frame)
                usable = np.array([len(r) == 0 for r in reasons])
                n_ok, n_bad = int(usable.sum()), int((~usable).sum())

                proba = np.empty((len(parsed), len(classes)))
                proba[:] = np.nan
                if n_ok:
                    proba[usable] = predict_rows(parsed.loc[usable])
                predicted = np.array([None] * len(parsed), dtype=object)
                confidence = np.full(len(parsed), np.nan)
                if n_ok:
                    for i in np.flatnonzero(usable):
                        predicted[i] = classes[int(np.argmax(proba[i]))]
                        confidence[i] = float(np.max(proba[i]))

                st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="chip-row">
                      <div class="chip"><span class="k">Rows in file</span><span class="v">{len(parsed):,}</span></div>
                      <div class="chip"><span class="k">Predicted</span><span class="v">{n_ok:,}</span></div>
                      <div class="chip"><span class="k">Rejected</span><span class="v">{n_bad:,}</span></div>
                      <div class="chip"><span class="k">Mean confidence</span><span class="v">{
                          f"{np.nanmean(confidence):.1%}" if n_ok else "—"}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if n_ok:
                    counts = pd.Series(predicted[usable]).value_counts().reindex(ORDER).fillna(0).astype(int)
                    share = counts / counts.sum()
                    st.markdown('<div class="sec">Predicted class, per row</div>', unsafe_allow_html=True)
                    st.markdown(
                        bars([(c, share[c], CLASS_COLORS[c], f"{counts[c]:,} · {share[c]:.0%}") for c in ORDER]),
                        unsafe_allow_html=True,
                    )

                    high = int((confidence[usable] >= 0.75).sum())
                    mid = int(((confidence[usable] >= 0.55) & (confidence[usable] < 0.75)).sum())
                    low = int((confidence[usable] < 0.55).sum())
                    st.markdown('<div class="sec">Confidence of the predicted class</div>', unsafe_allow_html=True)
                    st.markdown(
                        bars([
                            ("75% and above", high / n_ok, "#067647", plural(high, "row")),
                            ("55% to 75%", mid / n_ok, "#b54708", plural(mid, "row")),
                            ("below 55%", low / n_ok, "#b42318", plural(low, "row")),
                        ]),
                        unsafe_allow_html=True,
                    )

                    preview_rows = []
                    for i in np.flatnonzero(usable)[:MAX_TABLE_ROWS]:
                        colour = CLASS_COLORS[predicted[i]]
                        preview_rows.append(
                            f'<tr><td class="num">{i + 1}</td>'
                            f'<td>{parsed.at[i, "job_title"]}</td>'
                            f'<td><span class="dot" style="background:{colour}"></span>'
                            f'<span style="color:{colour};font-weight:600">{predicted[i]}</span></td>'
                            f'<td class="num">{confidence[i]:.1%}</td></tr>'
                        )
                    st.markdown('<div class="sec">First rows</div>', unsafe_allow_html=True)
                    st.markdown(
                        table(["row", "job title", "predicted outlook", "confidence"], preview_rows),
                        unsafe_allow_html=True,
                    )
                    if n_ok > MAX_TABLE_ROWS:
                        st.markdown(
                            f'<div class="note">Showing the first {MAX_TABLE_ROWS} predicted rows of {n_ok:,}. '
                            "The download below has all of them.</div>",
                            unsafe_allow_html=True,
                        )

                if n_bad:
                    bad_rows = []
                    for i, why in enumerate(reasons):
                        if why:
                            bad_rows.append(
                                f'<tr><td class="num">{i + 1}</td><td>{"; ".join(why)}</td></tr>'
                            )
                    st.markdown('<div class="sec">Rows that could not be predicted</div>', unsafe_allow_html=True)
                    st.markdown(table(["row", "why"], bad_rows[:20]), unsafe_allow_html=True)
                    if n_bad > 20:
                        st.markdown(
                            f'<div class="note">Showing the first 20 of {n_bad:,} rejected rows. '
                            "Every rejected row and its reason is in the download.</div>",
                            unsafe_allow_html=True,
                        )

                # Download: every input column as uploaded, then the prediction.
                result = frame.copy()
                result["predicted_outlook"] = pd.Series(predicted, index=result.index)
                for idx, name in enumerate(classes):
                    result[f"prob_{slug(name)}"] = pd.Series(proba[:, idx], index=result.index).round(4)
                result["confidence"] = pd.Series(confidence, index=result.index).round(4)
                result["row_status"] = np.where(usable, "predicted", "rejected")
                result["rejected_reason"] = ["; ".join(why) if why else "" for why in reasons]
                st.download_button(
                    f"Download all {len(result):,} rows as CSV",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="workforce_outlook_predictions.csv",
                    mime="text/csv",
                )

with st.expander("What this model does not do"):
    st.write(
        "- It does not use `automation_risk_pct` or `projected_growth_2030`. The dataset generates "
        "`future_outlook` from those two columns, so a model that sees them scores about 100% without "
        "learning anything: a random forest on those two columns alone reaches 100.0% on the test rows and a "
        "depth-3 tree 97.9%. The columns derived from them are excluded for the same reason."
    )
    st.write(
        "- It does not predict individual careers. The records are job postings from the course dataset, and the "
        "output is the outlook attached to a profile like this one, not advice for a person."
    )
    st.write(
        "- It is not calibrated at the extremes. Read the probability as a ranking signal, and treat anything "
        "under about 60% as 'this profile sits between two classes'."
    )

st.markdown(
    f'<div class="foot">Course project: Workforce Outlook Classification · '
    f'<a href="{REPO_URL}" target="_blank">notebook, leakage audit and the eleven-model comparison</a></div>',
    unsafe_allow_html=True,
)
