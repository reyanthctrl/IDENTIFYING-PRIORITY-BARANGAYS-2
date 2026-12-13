import os
import re
import io
import unicodedata
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
)

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Barangay Priority Dashboard", layout="wide")

st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] {
    border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px 16px;
    background: #f8fafc; color: #1e293b; font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #1e40af !important; color: #ffffff !important; border-color: #1e40af !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
h1, h2, h3 { color: #1e3a8a; }
.dashboard-subtitle { font-size: 1.1rem; color: #475569; margin-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

st.title("Barangay Priority Dashboard")
st.markdown(
    '<div class="dashboard-subtitle">Classification-Based Techniques for Identifying Priority '
    'Barangays for Community Development &mdash; Agusan del Sur</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEFAULT_FILE = "Dataset_Final.xlsx"  # put the dataset next to app.py to load it automatically

# The workbook has two side-by-side tables separated by an empty column:
#   left  : one row per barangay
#   right : one row per road, starting at the column headed "Municipality"
# Columns are found by their header text, so an extra or missing column does not shift the data.
BRGY_KEYS = {  # internal name -> header keywords (first unused column to the left of the road table wins)
    "Region": ["region"], "Province": ["province"], "City": ["city", "municipality"],
    "Barangay": ["barangay"], "PSGC_Code": ["psgc"], "Latitude": ["latitude"], "Longitude": ["longitude"],
    "Households": ["household"], "Population": ["popol", "population"],
    "Poverty_Count": ["poverty"], "Unemployment_Count": ["unemploy"],
    "Water_Access": ["water"], "Internet_Access": ["internet"],
    "Priority_Level": ["priority"], "Health_Need": ["health"], "School_Need": ["school"],
    "Road_Level": ["road level"], "Hazard": ["disaster", "hazard"],
}
OPTIONAL_BRGY = ["PSGC_Code", "Road_Level", "Hazard"]
ROAD_COLS = [
    "Municipality", "Road_Name", "Year", "Total_km", "Fair", "Good", "Poor", "Bad",
    "Concrete", "Gravel", "Earth", "Paved", "Unpaved", "Road_Priority",
]

# Disaster names (when the dataset has them) are converted to High / Medium / Low
HAZARD_KEYWORDS = {
    "High": ["earthquake", "ground rupture", "liquefaction", "volcanic", "lahar", "landslide",
             "flood", "typhoon", "tropical storm", "storm surge", "epidemic"],
    "Medium": ["aftershock", "tropical depression", "shear line", "itcz", "heavy rain",
               "strong wind", "drought", "el nino", "el niño", "la nina", "la niña", "forest fire"],
    "Low": ["easterlies", "lightning", "tornado", "sinkhole", "structural fire", "red tide",
            "habagat", "amihan", "monsoon"],
}
LEVEL_NUM = {"Low": 0, "Medium": 1, "High": 2}

PRIORITY_ORDER = ["High Priority", "Medium Priority", "Low Priority"]
PRIORITY_CODE = {"Low Priority": 0, "Medium Priority": 1, "High Priority": 2}
CODE_PRIORITY = {v: k for k, v in PRIORITY_CODE.items()}
PALETTE = {"High Priority": "#b91c1c", "Medium Priority": "#f59e0b", "Low Priority": "#16a34a"}

# Need levels follow the rubric printed in the dataset
def need_poverty(n):      return "High" if n >= 300 else ("Medium" if n >= 101 else "Low")
def need_unemployment(n): return "High" if n >= 100 else ("Medium" if n >= 51 else "Low")
def need_water(p):        return "High" if p < 73 else ("Medium" if p < 78 else "Low")
def need_internet(p):     return "High" if p < 20 else ("Medium" if p < 30 else "Low")

NEED_COLS = {
    "Poverty": "Poverty_Need", "Unemployment": "Unemployment_Need", "Water": "Water_Need",
    "Internet": "Internet_Need", "Health": "Health_Need", "School": "School_Need",
    "Hazard": "Hazard_Level",
}

GAP_ACTIONS = {
    "Poverty": "Targeted livelihood, cash-for-work and social protection programs.",
    "Unemployment": "Skills training, job facilitation and local employment programs.",
    "Water": "New or expanded potable water supply facilities.",
    "Internet": "Expanded connectivity and community digital infrastructure.",
    "Health": "Build or upgrade health stations and add health personnel.",
    "School": "More classrooms, school facilities and safer access routes for students.",
    "Hazard": "Disaster risk reduction, early warning, evacuation sites and resilient infrastructure.",
}

BASE_FEATURES = [
    "Households", "Population", "Poverty_Count", "Unemployment_Count",
    "Water_Access", "Internet_Access", "Health_Need", "School_Need", "Hazard_Level",
]
ROAD_FEATURES = ["Road_Poor_Bad_Pct", "Road_Unpaved_Pct"]

FRIENDLY = {
    "Households": "Households", "Population": "Population",
    "Poverty_Count": "Poor residents", "Unemployment_Count": "Unemployed residents",
    "Water_Access": "Water access (%)", "Internet_Access": "Internet access (%)",
    "Health_Need": "Health facility need", "School_Need": "School access need",
    "Hazard_Level": "Hazard level",
    "Road_Poor_Bad_Pct": "Roads poor/bad (%)", "Road_Unpaved_Pct": "Roads unpaved (%)",
}


# ----------------------------------------------------------------------------
# Loading and cleaning
# ----------------------------------------------------------------------------
def strip_invisible(value):
    if not isinstance(value, str):
        return value
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Cf")
    value = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def name_key(text):
    """Lower-case, accent-free, punctuation-free key used to match road names to barangay names."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"\(.*?\)", " ", text)          # drop bracketed notes such as "(Pob.)"
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def hazard_level(text):
    """Disaster name -> High / Medium / Low (worst level wins if several names are listed)."""
    if not isinstance(text, str):
        return np.nan
    t = text.lower()
    found = [lvl for lvl, kws in HAZARD_KEYWORDS.items() if any(k in t for k in kws)]
    if not found:
        return np.nan
    return max(found, key=lambda l: LEVEL_NUM[l])


def hazard_label(text):
    """Tidy display name for a disaster, e.g. 'Shear line / heavy rain'."""
    if not isinstance(text, str):
        return np.nan
    t = re.sub(r"\s+", " ", text).strip()
    return t[:1].upper() + t[1:]


def first_word_level(v):
    if not isinstance(v, str):
        return np.nan
    v = v.strip().lower()
    for lvl in ("high", "medium", "low"):
        if v.startswith(lvl):
            return lvl.title()
    if v.startswith("mid") or v.startswith("moder"):
        return "Medium"
    return np.nan


def normalize_priority(v):
    if not isinstance(v, str):
        return np.nan
    v = v.strip().lower()
    if v.startswith("high"):
        return "High Priority"
    if v.startswith(("med", "mid", "moder")):
        return "Medium Priority"
    if v.startswith("low"):
        return "Low Priority"
    return np.nan


def locate_columns(raw):
    """Find each barangay column and the start of the road table by header text."""
    heads = [str(c).strip().lower() for c in raw.columns]
    road_start = next((i for i, h in enumerate(heads) if h == "municipality"), None)
    limit = road_start if road_start is not None else len(heads)
    found = {}
    for name, keys in BRGY_KEYS.items():
        for i in range(limit):
            if i not in found.values() and any(k in heads[i] for k in keys):
                found[name] = i
                break
    missing = [n for n in BRGY_KEYS if n not in found and n not in OPTIONAL_BRGY]
    if missing:
        raise ValueError("Could not find these columns in the header row: " + ", ".join(missing))
    return found, road_start


def link_roads_to_barangays(df, detail):
    """Match each road to the barangay(s) named in its Road Name, inside the same municipality.

    'Tagabase Bakingking Rd.' is linked to both Tagabase and Bakingking. Roads that carry no barangay
    name (e.g. 'Rizal Street') stay at municipality level.
    Returns (road table with 'Linked_Barangays', per-barangay aggregate).
    """
    by_city = {}
    for idx, row in df[["City", "Barangay"]].iterrows():
        key = name_key(row["Barangay"])
        if key:
            by_city.setdefault(str(row["City"]).lower(), []).append((key, idx))

    linked_names, link_pairs = [], []
    for ridx, road in detail.iterrows():
        rkey = f" {name_key(road['Road_Name'])} "
        hits = []
        for key, bidx in by_city.get(str(road["Municipality"]).lower(), []):
            if f" {key} " in rkey:
                hits.append((key, bidx))
        # keep the longest names only, so 'San Vicente' does not also match a barangay called 'Vicente'
        hits = [h for h in hits if not any(h[0] != o[0] and h[0] in o[0] for o in hits)]
        for _, bidx in hits:
            link_pairs.append((ridx, bidx))
        linked_names.append(", ".join(df.loc[b, "Barangay"] for _, b in hits))
    detail = detail.copy()
    detail["Linked_Barangays"] = linked_names

    if not link_pairs:
        return detail, pd.DataFrame()
    pairs = pd.DataFrame(link_pairs, columns=["road_idx", "brgy_idx"])
    joined = pairs.join(detail[["Total_km", "Good", "Fair", "Poor", "Bad", "Concrete", "Gravel", "Earth"]],
                        on="road_idx")
    agg = joined.groupby("brgy_idx").agg(
        Brgy_Roads=("road_idx", "count"), Brgy_Road_km=("Total_km", "sum"),
        Good=("Good", "sum"), Fair=("Fair", "sum"), Poor=("Poor", "sum"), Bad=("Bad", "sum"),
        Concrete=("Concrete", "sum"), Gravel=("Gravel", "sum"), Earth=("Earth", "sum"),
    )
    rated = agg[["Good", "Fair", "Poor", "Bad"]].sum(axis=1)
    surf = agg[["Concrete", "Gravel", "Earth"]].sum(axis=1)
    agg["Brgy_Poor_Bad_Pct"] = ((agg["Poor"] + agg["Bad"]) / rated.replace(0, np.nan) * 100)
    agg["Brgy_Unpaved_Pct"] = ((agg["Gravel"] + agg["Earth"]) / surf.replace(0, np.nan) * 100)
    return detail, agg


@st.cache_data(show_spinner="Reading and cleaning dataset...")
def load_and_clean(file_bytes: bytes, file_name: str):
    log = []
    buf = io.BytesIO(file_bytes)
    if file_name.lower().endswith(".csv"):
        raw = pd.read_csv(buf)
    else:
        raw = pd.read_excel(buf, sheet_name=0, header=0)

    found, road_start = locate_columns(raw)
    df = pd.DataFrame({name: raw.iloc[:, i] for name, i in found.items()})
    for col in OPTIONAL_BRGY:
        if col not in df:
            df[col] = np.nan
    roads = None
    if road_start is not None and raw.shape[1] >= road_start + len(ROAD_COLS):
        roads = raw.iloc[:, road_start:road_start + len(ROAD_COLS)].copy()
        roads.columns = ROAD_COLS
    n_raw = len(df)

    # text cleanup
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(strip_invisible)
            df[col] = df[col].replace("", np.nan)

    # Region / Province / City are only written on the first row of each group
    df[["Region", "Province", "City"]] = df[["Region", "Province", "City"]].ffill()
    log.append(("Fill down Region / Province / City (merged-cell layout)", int(raw.iloc[:, :3].isna().any(axis=1).sum())))

    # the row under the headers holds the rubric text and has no barangay name
    before = len(df)
    df = df[df["Barangay"].notna()].copy()
    log.append(("Drop legend / blank rows (no Barangay name)", before - len(df)))

    # priority label
    before = len(df)
    df["Priority_Level"] = df["Priority_Level"].map(normalize_priority)
    df = df.dropna(subset=["Priority_Level"])
    log.append(("Drop rows with missing / unreadable Priority_Level", before - len(df)))
    df = df.reset_index(drop=True)

    # numerics
    for col in ["Latitude", "Longitude", "Households", "Population", "Poverty_Count",
                "Unemployment_Count", "Water_Access", "Internet_Access"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # a barangay with zero households AND zero population is a missing record, not a real zero
    empty = (df["Households"] == 0) & (df["Population"] == 0)
    if empty.any():
        df.loc[empty, ["Households", "Population", "Poverty_Count", "Unemployment_Count"]] = np.nan
        log.append(("Zero households & population treated as missing", int(empty.sum())))

    for col in ["Households", "Population", "Poverty_Count", "Unemployment_Count",
                "Water_Access", "Internet_Access"]:
        miss = int(df[col].isna().sum())
        if miss:
            df[col] = df[col].fillna(df[col].median())
            log.append((f"Median imputation: {col}", miss))

    # counts cannot exceed the population
    for col in ["Poverty_Count", "Unemployment_Count"]:
        over = df[col] > df["Population"]
        if over.any():
            df.loc[over, col] = df.loc[over, "Population"]
            log.append((f"Cap {col} at Population", int(over.sum())))

    for col in ["Water_Access", "Internet_Access"]:
        bad = int(((df[col] < 0) | (df[col] > 100)).sum())
        df[col] = df[col].clip(0, 100)
        if bad:
            log.append((f"Clip out-of-range: {col}", bad))

    # Health / School are NEED levels in this dataset (High = no nearby facility)
    for col in ["Health_Need", "School_Need"]:
        df[col] = df[col].map(first_word_level)
        miss = int(df[col].isna().sum())
        if miss:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
            log.append((f"Mode imputation: {col}", miss))

    # Barangay-level road level given in the dataset (Low / Medium / High / Not rated)
    df["Road_Level"] = df["Road_Level"].map(first_word_level).fillna("Not rated")

    # Disaster names -> keep the name and convert it to Low/Medium/High (only if the dataset has them)
    if df["Hazard"].notna().any():
        df["Hazard"] = df["Hazard"].map(hazard_label)
        df["Hazard_Level"] = df["Hazard"].map(hazard_level)
        unknown = df.loc[df["Hazard_Level"].isna(), "Hazard"].dropna().unique().tolist()
        miss = int(df["Hazard_Level"].isna().sum())
        if miss:
            df["Hazard_Level"] = df["Hazard_Level"].fillna(df["Hazard_Level"].mode().iloc[0])
            log.append((f"Mode imputation: Hazard_Level (names not in legend: {', '.join(map(str, unknown)) or 'blank'})", miss))
        df["Hazard"] = df["Hazard"].fillna("Unspecified")
        log.append(("Convert disaster names to High/Medium/Low using the dataset legend", len(df)))
    else:
        df = df.drop(columns=["Hazard"])
        log.append(("No disaster / hazard column in this file: hazard is left out of the analysis", 0))

    # derived columns used for display and the rubric-based need levels
    df["Poverty_Pct"] = (df["Poverty_Count"] / df["Population"] * 100).round(1)
    df["Unemployment_Pct"] = (df["Unemployment_Count"] / df["Population"] * 100).round(1)
    df["Poverty_Need"] = df["Poverty_Count"].map(need_poverty)
    df["Unemployment_Need"] = df["Unemployment_Count"].map(need_unemployment)
    df["Water_Need"] = df["Water_Access"].map(need_water)
    df["Internet_Need"] = df["Internet_Access"].map(need_internet)

    # ---------------- roads ----------------
    muni = pd.DataFrame()
    road_detail = pd.DataFrame()
    df["Road_Source"] = "No road data"
    df["Brgy_Roads"] = 0
    df["Brgy_Road_km"] = 0.0
    df["Road_Names"] = ""
    for col in ROAD_FEATURES:
        df[col] = np.nan

    if roads is not None:
        roads = roads.dropna(how="all").copy()
        # the municipality name is written once per block in some exports
        roads["Municipality"] = roads["Municipality"].map(strip_invisible).replace("", np.nan).ffill()
        roads["Road_Name"] = roads["Road_Name"].map(strip_invisible)
        for col in ["Total_km", "Fair", "Good", "Poor", "Bad", "Concrete", "Gravel", "Earth"]:
            roads[col] = pd.to_numeric(roads[col], errors="coerce").fillna(0.0)
        roads["Road_Priority"] = roads["Road_Priority"].map(strip_invisible)

        is_total = roads["Municipality"].astype(str).str.contains("Total", case=False, na=False)
        totals = roads[is_total].copy()
        detail = roads[~is_total & roads["Municipality"].notna() & roads["Road_Name"].notna()].copy()
        log.append(("Road table: summary 'Total' rows excluded from road-level analysis", int(is_total.sum())))

        # fix municipality spelling differences against the barangay table
        city_lookup = {c.lower(): c for c in df["City"].dropna().unique()}
        detail["Municipality"] = detail["Municipality"].map(lambda m: city_lookup.get(str(m).lower(), m))

        detail, brgy_roads = link_roads_to_barangays(df, detail)
        n_linked = int((detail["Linked_Barangays"] != "").sum())
        log.append(("Roads linked to a barangay through the barangay name in the Road Name", f"{n_linked} / {len(detail)}"))
        road_detail = detail.reset_index(drop=True)

        # road names per barangay, for the registry
        names = {}
        for r in road_detail.itertuples():
            if r.Linked_Barangays:
                for b in r.Linked_Barangays.split(", "):
                    names.setdefault((str(r.Municipality).lower(), b), []).append(r.Road_Name)
        df["Road_Names"] = ["; ".join(names.get((str(c).lower(), b), [])) for c, b in zip(df["City"], df["Barangay"])]

        muni = detail.groupby("Municipality").agg(
            Roads=("Road_Name", "count"), Total_km=("Total_km", "sum"),
            Good=("Good", "sum"), Fair=("Fair", "sum"), Poor=("Poor", "sum"), Bad=("Bad", "sum"),
            Concrete=("Concrete", "sum"), Gravel=("Gravel", "sum"), Earth=("Earth", "sum"),
        ).reset_index()
        cond = muni[["Good", "Fair", "Poor", "Bad"]].sum(axis=1)
        surf = muni[["Concrete", "Gravel", "Earth"]].sum(axis=1)
        muni["Rated_km"] = cond
        muni["Road_Poor_Bad_Pct"] = np.where(cond > 0, (muni["Poor"] + muni["Bad"]) / cond.replace(0, np.nan) * 100, np.nan)
        muni["Road_Unpaved_Pct"] = np.where(surf > 0, (muni["Gravel"] + muni["Earth"]) / surf.replace(0, np.nan) * 100, np.nan)
        muni = muni.round(2)

        pri = totals.copy()
        pri["Municipality"] = pri["Municipality"].str.replace(r"\s*Total\s*$", "", regex=True).str.strip()
        pri = pri[~pri["Municipality"].str.lower().str.startswith("all")]
        muni = muni.merge(pri[["Municipality", "Road_Priority"]], on="Municipality", how="left")

        # 1) municipal averages as the fallback
        key = muni.set_index(muni["Municipality"].str.lower())[ROAD_FEATURES]
        city_key = df["City"].str.lower()
        for col in ROAD_FEATURES:
            df[col] = city_key.map(key[col])
        df.loc[df["Road_Poor_Bad_Pct"].notna(), "Road_Source"] = "Municipal average"

        # 2) barangay-specific values wherever the road name points to the barangay
        if not brgy_roads.empty:
            df["Brgy_Roads"] = df.index.map(brgy_roads["Brgy_Roads"]).fillna(0).astype(int)
            df["Brgy_Road_km"] = df.index.map(brgy_roads["Brgy_Road_km"]).fillna(0.0).round(2)
            for col, src in (("Road_Poor_Bad_Pct", "Brgy_Poor_Bad_Pct"), ("Road_Unpaved_Pct", "Brgy_Unpaved_Pct")):
                specific = df.index.map(brgy_roads[src])
                df[col] = np.where(pd.notna(specific), specific, df[col])
            has_specific = df.index.map(brgy_roads["Brgy_Poor_Bad_Pct"]).notna()
            df.loc[has_specific, "Road_Source"] = "Barangay roads (by road name)"
        df[ROAD_FEATURES] = df[ROAD_FEATURES].round(1)

        log.append(("Barangays with their own roads (matched by road name)", int((df["Road_Source"] == "Barangay roads (by road name)").sum())))
        log.append(("Barangays using their municipality's road average", int((df["Road_Source"] == "Municipal average").sum())))
        log.append(("Barangays with no road data (road features filled with the median when used)",
                    int((df["Road_Source"] == "No road data").sum())))

    log.append(("Rows retained out of rows read", f"{len(df)} / {n_raw}"))
    return df.reset_index(drop=True), muni, road_detail, log


# ----------------------------------------------------------------------------
# Data source
# ----------------------------------------------------------------------------
with st.sidebar:
    uploaded = st.file_uploader("Upload Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded is not None:
    file_bytes, file_name = uploaded.getvalue(), uploaded.name
elif os.path.exists(DEFAULT_FILE):
    with open(DEFAULT_FILE, "rb") as fh:
        file_bytes, file_name = fh.read(), DEFAULT_FILE
    st.sidebar.caption(f"Using bundled file: {DEFAULT_FILE}")
else:
    st.info("Please upload a dataset to view the dashboard.")
    st.stop()

try:
    df, muni, road_detail, log = load_and_clean(file_bytes, file_name)
except Exception as exc:
    st.error(f"Unable to read the dataset: {exc}")
    st.stop()

if len(df) < 30 or df["Priority_Level"].nunique() < 2:
    st.error("Not enough labelled barangays to train the classifiers.")
    st.stop()

has_roads = not muni.empty
has_hazard = "Hazard_Level" in df.columns

# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    use_roads = st.checkbox(
        "Add road indicators as model features", value=False, disabled=not has_roads,
        help="Roads are matched to a barangay when the road name contains the barangay name; otherwise the "
             "municipality average is used, and barangays with no road data get the median. Off by default.",
    )
    base_features = [f for f in BASE_FEATURES if has_hazard or f != "Hazard_Level"]
    features = base_features + (ROAD_FEATURES if use_roads else [])
    k_features = st.slider("Retained features (k)", 3, len(features), min(8, len(features)))

# ----------------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------------
def build_matrix(frame: pd.DataFrame, feats):
    X = frame[feats].copy()
    for col in ("Health_Need", "School_Need", "Hazard_Level"):
        if col in X:
            X[col] = X[col].map(LEVEL_NUM)
    for col in ROAD_FEATURES:
        if col in X:
            X[col] = X[col].fillna(X[col].median()).fillna(0.0)
    return X.astype(float)


def make_pipeline(estimator, k):
    # scaling and feature selection live inside the pipeline so they are fit on training data only
    return Pipeline([
        ("scale", MinMaxScaler()),
        ("select", SelectKBest(partial(mutual_info_classif, random_state=42), k=k)),
        ("clf", estimator),
    ])


def get_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Gaussian Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(kernel="rbf", random_state=42),
    }


@st.cache_data(show_spinner="Training classifiers...")
def run_models(X: pd.DataFrame, y: np.ndarray, k: int):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, fitted, cms = [], {}, {}
    for name, est in get_models().items():
        pipe = make_pipeline(est, k).fit(X_tr, y_tr)
        fitted[name] = pipe
        tr_pred, te_pred = pipe.predict(X_tr), pipe.predict(X_te)
        cv_acc = cross_val_score(make_pipeline(get_models()[name], k), X_tr, y_tr, cv=cv, scoring="accuracy").mean()
        rows.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_tr, tr_pred),
            "CV Accuracy": float(cv_acc),
            "Test Accuracy": accuracy_score(y_te, te_pred),
            "Precision": precision_score(y_te, te_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_te, te_pred, average="macro", zero_division=0),
            "F1": f1_score(y_te, te_pred, average="macro", zero_division=0),
        })
        cms[name] = confusion_matrix(y_te, te_pred, labels=[0, 1, 2])

    rf_pipe = fitted["Random Forest"]
    mask = rf_pipe.named_steps["select"].get_support()
    selected = [f for f, m in zip(X.columns, mask) if m]
    rf_imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=selected)

    # out-of-sample predictions for every barangay (each one is predicted by a model that never saw it)
    cv_pred = cross_val_predict(make_pipeline(get_models()["Random Forest"], k), X, y, cv=cv)

    mi_all = pd.Series(
        mutual_info_classif(MinMaxScaler().fit_transform(X), y, random_state=42), index=X.columns
    )
    return {
        "results": pd.DataFrame(rows).set_index("Model"), "cms": cms, "selected": selected,
        "rf_imp": rf_imp, "cv_pred": cv_pred, "mi": mi_all, "y_te": y_te,
        "n_train": len(y_tr), "n_test": len(y_te),
    }


X = build_matrix(df, features)
y = df["Priority_Level"].map(PRIORITY_CODE).values
out = run_models(X, y, k_features)
results_df, cms, selected_features = out["results"], out["cms"], out["selected"]
rf_importance, mi_all, y_te = out["rf_imp"], out["mi"], out["y_te"]
df["Predicted_Priority"] = [CODE_PRIORITY[c] for c in out["cv_pred"]]

# primary service gap: the dimension where the barangay ranks worst relative to all others
sev = {
    "Poverty": df["Poverty_Count"].rank(pct=True),
    "Unemployment": df["Unemployment_Count"].rank(pct=True),
    "Water": 1 - df["Water_Access"].rank(pct=True),
    "Internet": 1 - df["Internet_Access"].rank(pct=True),
    "Health": df["Health_Need"].map(LEVEL_NUM).rank(pct=True),
    "School": df["School_Need"].map(LEVEL_NUM).rank(pct=True),
}
if has_hazard:
    sev["Hazard"] = df["Hazard_Level"].map(LEVEL_NUM).rank(pct=True)
df["Primary_Gap"] = pd.DataFrame(sev).idxmax(axis=1)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tabs = st.tabs([
    "Overview",
    "Need Indicators",
    "Road Network",
    "Model Performance",
    "Feature Importance",
    "Confusion Matrix",
    "Priority Registry",
    "Policy Recommendations",
    "Data Preparation Log",
])

num_labels = {
    "Poverty_Count": "Poor residents", "Unemployment_Count": "Unemployed residents",
    "Poverty_Pct": "Poverty (% of population)", "Unemployment_Pct": "Unemployment (% of population)",
    "Water_Access": "Water access (%)", "Internet_Access": "Internet access (%)",
    "Population": "Population", "Households": "Households",
}

# ---------------------------- Overview ---------------------------------------
with tabs[0]:
    counts = df["Priority_Level"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Barangays evaluated", len(df))
    c2.metric("Municipalities", df["City"].nunique())
    c3.metric("High Priority", int(counts["High Priority"]))
    c4.metric("Medium Priority", int(counts["Medium Priority"]))
    c5.metric("Low Priority", int(counts["Low Priority"]))

    st.markdown("### Priority Map")
    shown = st.multiselect("Priority levels shown on map", PRIORITY_ORDER, default=PRIORITY_ORDER, key="map_filter")
    map_df = df[df["Priority_Level"].isin(shown)].copy()
    if map_df.empty:
        st.info("Select at least one priority level.")
    else:
        map_df["color"] = map_df["Priority_Level"].map(PALETTE)
        st.map(map_df, latitude="Latitude", longitude="Longitude", color="color", size=250)
        st.caption("Red = High, amber = Medium, green = Low priority.")

    st.markdown("### Priority Distribution")
    colA, colB = st.columns(2)
    with colA:
        bd_labels = {"City": "Municipality"}
        if has_hazard:
            bd_labels.update({"Hazard": "Disaster name", "Hazard_Level": "Hazard level"})
        bd_labels.update({
            "Health_Need": "Health facility need", "School_Need": "School access need",
            "Poverty_Need": "Poverty need", "Unemployment_Need": "Unemployment need",
            "Water_Need": "Water need", "Internet_Need": "Internet need",
            "Road_Level": "Road level (dataset)", "Road_Source": "Road data source",
        })
        breakdown = st.selectbox("Barangay count breakdown by:", list(bd_labels), format_func=bd_labels.get)
        ct = pd.crosstab(df[breakdown], df["Priority_Level"])
        ct = ct.reindex(columns=[c for c in PRIORITY_ORDER if c in ct.columns], fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE[c] for c in ct.columns])
        ax.set_ylabel("Barangay count")
        ax.set_xlabel(bd_labels[breakdown])
        ax.legend(title="Priority", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        plt.xticks(rotation=60, ha="right", fontsize=8)
        clean_axes(ax)
        plt.tight_layout()
        show(fig)

    with colB:
        ind = st.selectbox("Average indicator by municipality:", list(num_labels), format_func=num_labels.get)
        line_df = df.groupby(["City", "Priority_Level"])[ind].mean().unstack()
        line_df = line_df.reindex(columns=[c for c in PRIORITY_ORDER if c in line_df.columns])
        fig2, ax2 = plt.subplots(figsize=(8, 4.2))
        line_df.plot(kind="line", marker="o", ax=ax2, color=[PALETTE[c] for c in line_df.columns])
        ax2.set_xticks(range(len(line_df.index)))
        ax2.set_xticklabels(line_df.index, rotation=60, ha="right", fontsize=8)
        ax2.set_ylabel(f"Average {num_labels[ind].lower()}")
        ax2.set_xlabel("Municipality")
        ax2.legend(title="Priority", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        clean_axes(ax2)
        plt.tight_layout()
        show(fig2)
        st.caption("Gaps in a line mean that municipality has no barangay at that priority level.")

    st.write(
        f"Across the {len(df)} evaluated barangays, {int(counts['High Priority'])} "
        f"({counts['High Priority'] / len(df):.1%}) are classified High Priority and need immediate intervention."
    )

    st.markdown("### Indicator Averages by Priority Level")
    avg_cols = ["Population", "Households", "Poverty_Count", "Unemployment_Count",
                "Poverty_Pct", "Unemployment_Pct", "Water_Access", "Internet_Access"]
    summary = df.groupby("Priority_Level")[avg_cols].mean().round(2)
    summary = summary.reindex([c for c in PRIORITY_ORDER if c in summary.index])
    summary.columns = [num_labels.get(c, c) for c in summary.columns]
    st.dataframe(summary, width="stretch")

# ---------------------------- Need indicators -------------------------------
with tabs[1]:
    st.markdown("### Share of Barangays with High Need, by Municipality")
    need_cols = {k: v for k, v in NEED_COLS.items() if has_hazard or k != "Hazard"}
    high_share = pd.DataFrame({
        label: df.groupby("City")[col].apply(lambda s: (s == "High").mean() * 100)
        for label, col in need_cols.items()
    })
    high_share = high_share.loc[high_share.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(10, 0.45 * len(high_share) + 1.5))
    im = ax.imshow(high_share.values, cmap="Reds", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(high_share.shape[1]))
    ax.set_xticklabels(high_share.columns)
    ax.set_yticks(range(high_share.shape[0]))
    ax.set_yticklabels(high_share.index)
    for i in range(high_share.shape[0]):
        for j in range(high_share.shape[1]):
            v = high_share.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else "black")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("% of barangays at High need")
    plt.tight_layout()
    show(fig)
    st.caption("High need follows the dataset rubric: 300+ poor residents, 100+ unemployed residents, "
               "water access below 73%, internet below 20%, High health/school need"
               + (", High hazard level (earthquake, flood, landslide, typhoon, etc.)." if has_hazard else "."))

    st.markdown("### Indicator Distribution by Priority Level")
    dist_var = st.selectbox("Indicator:", list(num_labels), format_func=num_labels.get, key="dist_var")
    chart_type = st.radio("Chart type:", ["Box", "Line"], horizontal=True, key="dist_type")
    groups = [df.loc[df["Priority_Level"] == p, dist_var].dropna() for p in PRIORITY_ORDER]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if chart_type == "Box":
        # outlier circles hidden so only the box and whiskers are drawn
        bp = ax.boxplot(groups, tick_labels=PRIORITY_ORDER, patch_artist=True, showfliers=False)
        for patch, p in zip(bp["boxes"], PRIORITY_ORDER):
            patch.set_facecolor(PALETTE[p])
            patch.set_alpha(0.6)
        for med in bp["medians"]:
            med.set_color("black")
    else:
        means = [g.mean() for g in groups]
        ax.plot(PRIORITY_ORDER, means, color="#1e40af", marker="o", linewidth=2)
        for x, m in zip(PRIORITY_ORDER, means):
            ax.annotate(f"{m:.1f}", (x, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_ylabel(num_labels[dist_var] + (" (average)" if chart_type == "Line" else ""))
    clean_axes(ax)
    plt.tight_layout()
    show(fig)

    st.markdown("### Categorical Needs vs Priority")
    cat_options = ["Health_Need", "School_Need"] + (["Hazard_Level"] if has_hazard else [])
    cat_choice = st.radio("Need dimension:", cat_options, horizontal=True,
                          format_func=lambda c: FRIENDLY[c])
    cat_ct = pd.crosstab(df[cat_choice], df["Priority_Level"]).reindex(["High", "Medium", "Low"])
    cat_ct = cat_ct.reindex(columns=PRIORITY_ORDER, fill_value=0).fillna(0).astype(int)
    st.dataframe(cat_ct, width="stretch")
    st.write("Health, school and hazard columns are need levels: **High means the greatest need** "
             "(no nearby facility, or most severe hazard).")

    if has_hazard:
        st.markdown("### Disaster Names, Hazard Level and Priority")
        haz = (df.groupby(["Hazard", "Hazard_Level"]).agg(
                    Barangays=("Barangay", "count"),
                    High=("Priority_Level", lambda s: int((s == "High Priority").sum())),
                    Medium=("Priority_Level", lambda s: int((s == "Medium Priority").sum())),
                    Low=("Priority_Level", lambda s: int((s == "Low Priority").sum())))
                 .reset_index()
                 .rename(columns={"Hazard": "Disaster name", "Hazard_Level": "Hazard level",
                                  "High": "High Priority", "Medium": "Medium Priority", "Low": "Low Priority"}))
        haz["_l"] = haz["Hazard level"].map(LEVEL_NUM)
        haz = haz.sort_values(["_l", "Barangays"], ascending=[False, False]).drop(columns="_l")
        st.dataframe(haz, width="stretch", hide_index=True)
        st.caption("Each disaster name written in the dataset is converted to a hazard level with the legend: "
                   "High = earthquake, flood, landslide, typhoon and similar; Medium = aftershock, shear line / heavy "
                   "rain, drought and similar; Low = monsoon, red tide, lightning and similar.")

# ---------------------------- Road network ----------------------------------
with tabs[2]:
    st.markdown("### Road Network")
    if not has_roads:
        st.info("The uploaded file has no road table, so this tab is empty.")
    else:
        rm = muni.copy()
        n_linked_roads = int((road_detail["Linked_Barangays"] != "").sum())
        n_brgy_linked = int((df["Road_Source"] == "Barangay roads (by road name)").sum())
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Municipalities with road data", len(rm))
        c2.metric("Roads recorded", int(rm["Roads"].sum()))
        c3.metric("Total length (km)", f"{rm['Total_km'].sum():,.1f}")
        c4.metric("Roads matched to a barangay", f"{n_linked_roads} / {len(road_detail)}")
        c5.metric("Barangays with own roads", n_brgy_linked)

        colA, colB = st.columns(2)
        with colA:
            cond = rm.set_index("Municipality")[["Good", "Fair", "Poor", "Bad"]]
            cond = cond.loc[cond.sum(axis=1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            cond.plot(kind="bar", stacked=True, ax=ax, color=["#16a34a", "#84cc16", "#f59e0b", "#b91c1c"])
            ax.set_ylabel("Kilometres")
            ax.set_xlabel("")
            ax.set_title("Road condition (km)", fontsize=10)
            ax.legend(frameon=False)
            plt.xticks(rotation=60, ha="right", fontsize=8)
            clean_axes(ax)
            plt.tight_layout()
            show(fig)
        with colB:
            surf = rm.set_index("Municipality")[["Concrete", "Gravel", "Earth"]]
            surf = surf.loc[surf.sum(axis=1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            surf.plot(kind="bar", stacked=True, ax=ax, color=["#1e40af", "#94a3b8", "#a16207"])
            ax.set_ylabel("Kilometres")
            ax.set_xlabel("")
            ax.set_title("Road surface (km)", fontsize=10)
            ax.legend(frameon=False)
            plt.xticks(rotation=60, ha="right", fontsize=8)
            clean_axes(ax)
            plt.tight_layout()
            show(fig)

        st.markdown("#### By municipality")
        table = rm[["Municipality", "Roads", "Total_km", "Road_Poor_Bad_Pct", "Road_Unpaved_Pct", "Road_Priority"]].copy()
        table.columns = ["Municipality", "Roads", "Total km", "Poor/Bad (% of rated km)", "Unpaved (% of km)", "Road priority"]
        table = table.sort_values("Poor/Bad (% of rated km)", ascending=False, na_position="last")
        st.dataframe(table, width="stretch", hide_index=True)

        st.markdown("#### By road name")
        r1, r2, r3 = st.columns(3)
        with r1:
            road_city = st.selectbox("Municipality", ["All"] + sorted(road_detail["Municipality"].unique()), key="road_city")
        with r2:
            only_linked = st.checkbox("Only roads matched to a barangay", value=False, key="road_linked")
        with r3:
            road_search = st.text_input("Search road name", key="road_search")

        rv = road_detail.copy()
        if road_city != "All":
            rv = rv[rv["Municipality"] == road_city]
        if only_linked:
            rv = rv[rv["Linked_Barangays"] != ""]
        if road_search:
            rv = rv[rv["Road_Name"].str.contains(road_search, case=False, na=False, regex=False)]
        rv = rv.assign(Rated_km=rv[["Good", "Fair", "Poor", "Bad"]].sum(axis=1))
        rv["Poor/Bad (%)"] = np.where(
            rv["Rated_km"] > 0,
            ((rv["Poor"] + rv["Bad"]) / rv["Rated_km"].replace(0, np.nan) * 100).round(1), np.nan)
        rv = rv[["Municipality", "Road_Name", "Linked_Barangays", "Total_km", "Good", "Fair", "Poor", "Bad",
                 "Concrete", "Gravel", "Earth", "Poor/Bad (%)", "Road_Priority"]].rename(columns={
            "Road_Name": "Road name", "Linked_Barangays": "Barangay in road name", "Total_km": "Total km",
            "Road_Priority": "Road priority"})
        st.dataframe(rv.sort_values(["Municipality", "Road name"]), width="stretch", hide_index=True)
        st.download_button("Download road table as CSV", data=rv.to_csv(index=False).encode("utf-8"),
                           file_name="road_table.csv", mime="text/csv")

        missing = sorted(set(df["City"]) - set(rm["Municipality"]))
        st.write(
            "A road is linked to a barangay when its name contains that barangay's name inside the same municipality "
            "(for example *Tagabase Bakingking Rd.* is linked to both Tagabase and Bakingking). Street names that "
            "do not carry a barangay name (such as *Rizal Street*) stay at municipality level, so the municipal "
            "average is used for those barangays. "
            + (f"No road records exist for: {', '.join(missing)}. " if missing else "")
            + "Roads that are all 'Not rated' show no condition percentage."
        )

# ---------------------------- Model performance -----------------------------
with tabs[3]:
    st.markdown("### Algorithm Performance Metrics")
    st.caption(f"{out['n_train']} barangays for training, {out['n_test']} held out for testing. "
               "Feature scaling and selection are fit on the training split only.")
    disp = results_df.copy().round(3)
    st.dataframe(disp.style.highlight_max(axis=0, color="#dbeafe"), width="stretch")

    fig, ax = plt.subplots(figsize=(10, 3.5))
    results_df["F1"].sort_values().plot(kind="barh", ax=ax, color="#1e40af")
    ax.set_xlabel("Macro F1 Score")
    clean_axes(ax)
    plt.tight_layout()
    show(fig)

    best_model = results_df["F1"].idxmax()
    st.write(
        f"With {k_features} retained features, **{best_model}** achieves the highest macro F1 score "
        f"({results_df.loc[best_model, 'F1']:.3f}). Macro F1 weighs all three priority levels equally, which matters "
        f"because Low Priority barangays are the smallest group."
    )
    gap = results_df["Train Accuracy"] - results_df["Test Accuracy"]
    overfit = gap[gap > 0.15]
    if not overfit.empty:
        st.caption("Large train-vs-test gap (possible overfitting): " + ", ".join(overfit.index))

# ---------------------------- Feature importance ----------------------------
with tabs[4]:
    st.markdown("### Feature Importance Analysis")
    mi_sorted = mi_all.sort_values(ascending=False)
    mi_plot = mi_sorted.head(k_features).sort_values()
    mi_plot.index = [FRIENDLY[i] for i in mi_plot.index]

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        mi_plot.plot(kind="barh", ax=ax, color="#0e7490")
        ax.set_xlabel("Mutual Information Score")
        ax.set_title("Top features by mutual information", fontsize=10)
        clean_axes(ax)
        plt.tight_layout()
        show(fig)
    with c2:
        rf_plot = rf_importance.sort_values()
        rf_plot.index = [FRIENDLY[i] for i in rf_plot.index]
        fig, ax = plt.subplots(figsize=(6, 4))
        rf_plot.plot(kind="barh", ax=ax, color="#7c3aed")
        ax.set_xlabel("Random Forest Importance")
        ax.set_title("Random Forest on the retained features", fontsize=10)
        clean_axes(ax)
        plt.tight_layout()
        show(fig)

    top3 = [FRIENDLY[i] for i in mi_sorted.head(3).index]
    rf_top = FRIENDLY[rf_importance.idxmax()]
    st.write(
        f"The mutual information filter ranks **{', '.join(top3)}** as the three strongest predictors of priority level. "
        f"The Random Forest relies most on **{rf_top}** among the {len(selected_features)} retained features."
    )

# ---------------------------- Confusion matrix ------------------------------
with tabs[5]:
    st.markdown("### Confusion Matrix")
    cm_model = st.selectbox("Select classifier to audit:", list(cms.keys()), key="cm_select")
    cm = cms[cm_model]
    labels = ["Low", "Medium", "High"]
    c1, c2 = st.columns([1, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.tight_layout()
        show(fig)
    with c2:
        st.write("")
        acc = np.trace(cm) / max(cm.sum(), 1)
        high_total = int(cm[2].sum())
        high_correct = int(cm[2, 2])
        st.markdown(f"**Test accuracy:** {acc:.3f}")
        st.markdown(f"**High Priority recall:** {high_correct} of {high_total} actual High Priority barangays found")
        st.write(
            "The confusion matrix provides a detailed audit of the model's predictions during testing. "
            "A high number in the bottom-right diagonal indicates the model successfully identifies actual "
            "High Priority barangays without falsely downgrading them to lower tiers, which is critical "
            "for ensuring vulnerable communities are not missed."
        )

# ---------------------------- Registry --------------------------------------
with tabs[6]:
    st.markdown("### Barangay Priority Registry")
    reg_cols = ["City", "Barangay", "Priority_Level", "Predicted_Priority", "Population", "Poverty_Count",
                "Unemployment_Count", "Water_Access", "Internet_Access", "Health_Need", "School_Need"]
    if has_hazard:
        reg_cols += ["Hazard", "Hazard_Level"]
    reg_cols += ["Road_Level", "Road_Names", "Brgy_Roads", "Brgy_Road_km", "Road_Poor_Bad_Pct",
                 "Road_Source", "Primary_Gap"]
    registry = df[reg_cols].rename(columns={
        "City": "Municipality", "Priority_Level": "Actual Priority",
        "Predicted_Priority": "Predicted Priority (cross-validated)",
        "Poverty_Count": "Poor Residents", "Unemployment_Count": "Unemployed Residents",
        "Water_Access": "Water Access (%)", "Internet_Access": "Internet Access (%)",
        "Health_Need": "Health Need", "School_Need": "School Need",
        "Hazard": "Disaster", "Hazard_Level": "Hazard Level",
        "Road_Level": "Road Level", "Road_Names": "Road Names",
        "Brgy_Roads": "Roads Named After Barangay", "Brgy_Road_km": "Those Roads (km)",
        "Road_Poor_Bad_Pct": "Roads Poor/Bad (%)", "Road_Source": "Road Data Source",
        "Primary_Gap": "Primary Gap",
    })

    colA, colB, colC = st.columns(3)
    with colA:
        city_filter = st.selectbox("Filter by municipality", ["All"] + sorted(registry["Municipality"].unique()), key="city_filter")
    with colB:
        pri_filter = st.selectbox("Filter by actual priority", ["All"] + PRIORITY_ORDER, key="pri_filter")
    with colC:
        name_filter = st.text_input("Search barangay name", key="name_filter")

    view = registry.copy()
    if city_filter != "All":
        view = view[view["Municipality"] == city_filter]
    if pri_filter != "All":
        view = view[view["Actual Priority"] == pri_filter]
    if name_filter:
        view = view[view["Barangay"].str.contains(name_filter, case=False, na=False, regex=False)]

    rank = {"High Priority": 2, "Medium Priority": 1, "Low Priority": 0}
    view = (view.assign(_r=view["Actual Priority"].map(rank))
                .sort_values(["_r", "Municipality", "Barangay"], ascending=[False, True, True])
                .drop(columns="_r"))
    st.dataframe(view, width="stretch", hide_index=True)
    st.download_button("Download registry as CSV", data=view.to_csv(index=False).encode("utf-8"),
                       file_name="barangay_priority_registry.csv", mime="text/csv")
    st.write(f"Showing {len(view)} barangays, of which {int((view['Actual Priority'] == 'High Priority').sum())} "
             f"are High Priority. Predictions come from 5-fold cross-validation, so each barangay was "
             f"predicted by a model that did not train on it.")

    # ------------------------- Road dashboard ---------------------------------
    st.markdown("---")
    st.markdown("### Road Dashboard")
    if not has_roads:
        st.info("The dataset has no road table, so there is no road data to show.")
    else:
        st.caption("Follows the filters above. With a priority or barangay-name filter, only roads whose name "
                   "points to one of the barangays shown in the registry are listed.")

        prio_of = {(str(c).lower(), b): p for c, b, p in zip(df["City"], df["Barangay"], df["Priority_Level"])}
        rd = road_detail.copy()
        rd["Barangay (priority)"] = [
            ", ".join(f"{b} ({prio_of.get((str(m).lower(), b), 'n/a').replace(' Priority', '')})"
                      for b in s.split(", ")) if s else "Municipal level"
            for m, s in zip(rd["Municipality"], rd["Linked_Barangays"])
        ]

        if city_filter != "All":
            rd = rd[rd["Municipality"] == city_filter]
        if pri_filter != "All" or name_filter:
            shown_keys = {(str(m).lower(), b) for m, b in zip(view["Municipality"], view["Barangay"])}
            rd = rd[[any((str(m).lower(), b) in shown_keys for b in s.split(", ") if b)
                     for m, s in zip(rd["Municipality"], rd["Linked_Barangays"])]]

        rc1, rc2 = st.columns(2)
        with rc1:
            only_named = st.checkbox("Only roads named after a barangay", value=False, key="reg_road_linked")
        with rc2:
            reg_road_search = st.text_input("Search road name", key="reg_road_search")
        if only_named:
            rd = rd[rd["Linked_Barangays"] != ""]
        if reg_road_search:
            rd = rd[rd["Road_Name"].str.contains(reg_road_search, case=False, na=False, regex=False)]

        if rd.empty:
            st.info("No roads match the current filters.")
        else:
            rated = float(rd[["Good", "Fair", "Poor", "Bad"]].sum().sum())
            surf_km = float(rd[["Concrete", "Gravel", "Earth"]].sum().sum())
            pb = (rd["Poor"].sum() + rd["Bad"].sum()) / rated * 100 if rated > 0 else np.nan
            unp = (rd["Gravel"].sum() + rd["Earth"].sum()) / surf_km * 100 if surf_km > 0 else np.nan
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Roads", len(rd))
            m2.metric("Total length (km)", f"{rd['Total_km'].sum():,.1f}")
            m3.metric("Poor/Bad (% of rated km)", "n/a" if pd.isna(pb) else f"{pb:.1f}%")
            m4.metric("Unpaved (% of km)", "n/a" if pd.isna(unp) else f"{unp:.1f}%")
            m5.metric("Named after a barangay", int((rd["Linked_Barangays"] != "").sum()))

            grp = "Municipality" if city_filter == "All" else "Road_Name"
            cond = rd.groupby(grp)[["Good", "Fair", "Poor", "Bad"]].sum()
            cond = cond.loc[cond.sum(axis=1).sort_values(ascending=False).index].head(15)
            fig, ax = plt.subplots(figsize=(9, 3.8))
            cond.plot(kind="bar", stacked=True, ax=ax, color=["#16a34a", "#84cc16", "#f59e0b", "#b91c1c"])
            ax.set_ylabel("Kilometres")
            ax.set_xlabel("")
            ax.set_title("Road condition (km)" + ("" if grp == "Municipality" else " - 15 longest roads"), fontsize=10)
            ax.legend(frameon=False)
            plt.xticks(rotation=60, ha="right", fontsize=8)
            clean_axes(ax)
            plt.tight_layout()
            show(fig)

            rd["Rated_km"] = rd[["Good", "Fair", "Poor", "Bad"]].sum(axis=1)
            rd["Surface_km"] = rd[["Concrete", "Gravel", "Earth"]].sum(axis=1)
            rd["Poor/Bad (%)"] = np.where(rd["Rated_km"] > 0,
                                          (rd["Poor"] + rd["Bad"]) / rd["Rated_km"].replace(0, np.nan) * 100, np.nan)
            rd["Unpaved (%)"] = np.where(rd["Surface_km"] > 0,
                                         (rd["Gravel"] + rd["Earth"]) / rd["Surface_km"].replace(0, np.nan) * 100, np.nan)
            road_view = rd[["Municipality", "Road_Name", "Barangay (priority)", "Total_km", "Good", "Fair", "Poor",
                            "Bad", "Concrete", "Gravel", "Earth", "Poor/Bad (%)", "Unpaved (%)", "Road_Priority"]].rename(
                columns={"Road_Name": "Road name", "Total_km": "Total km", "Road_Priority": "Road priority"})
            road_view[["Poor/Bad (%)", "Unpaved (%)"]] = road_view[["Poor/Bad (%)", "Unpaved (%)"]].round(1)
            st.dataframe(road_view.sort_values(["Municipality", "Road name"]), width="stretch", hide_index=True)
            st.download_button("Download road data as CSV", data=road_view.to_csv(index=False).encode("utf-8"),
                               file_name="registry_road_data.csv", mime="text/csv")

# ---------------------------- Policy recommendations ------------------------
with tabs[7]:
    st.markdown("### Policy Recommendations & Gap Analysis")
    hp = df[df["Predicted_Priority"] == "High Priority"].copy()
    if hp.empty:
        st.write("No barangays are predicted as High Priority under the selected settings.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            gap_city = hp.groupby(["City", "Primary_Gap"]).size().reset_index(name="Barangays")
            gap_city = gap_city.sort_values(["Barangays", "City"], ascending=[False, True])
            gap_city = gap_city.rename(columns={"City": "Municipality", "Primary_Gap": "Primary Gap"})
            st.dataframe(gap_city, width="stretch", hide_index=True)
        with c2:
            top_gaps = hp["Primary_Gap"].value_counts()
            fig, ax = plt.subplots(figsize=(6, 3.4))
            top_gaps.sort_values().plot(kind="barh", ax=ax, color="#dc2626")
            ax.set_xlabel("Number of barangays")
            clean_axes(ax)
            plt.tight_layout()
            show(fig)

        top_gap, top_n = top_gaps.index[0], int(top_gaps.iloc[0])
        st.markdown("#### Automated Recommendations")
        st.write(f"Across the {len(hp)} barangays predicted as High Priority, **{top_gap.lower()}** is the most frequent "
                 f"primary gap, affecting {top_n} barangays. Suggested response: {GAP_ACTIONS[top_gap]}")
        worst = gap_city.iloc[0]
        st.write(f"**{worst['Municipality']}** has the largest cluster of High Priority barangays sharing one gap "
                 f"({worst['Barangays']} barangays, **{worst['Primary Gap'].lower()}**).")

        by_city = hp.groupby("City").size().sort_values(ascending=False)
        st.write("High Priority barangays per municipality: " + ", ".join(f"{c} ({n})" for c, n in by_city.items()) + ".")

        # road note for High Priority barangays that have their own poor roads
        bad_roads = hp[(hp["Road_Source"] == "Barangay roads (by road name)") & (hp["Road_Poor_Bad_Pct"] >= 50)]
        if not bad_roads.empty:
            st.write("High Priority barangays whose own roads are mostly poor or bad (road repair is also advised): "
                     + ", ".join(f"{r.Barangay} ({r.City}, {r.Road_Poor_Bad_Pct:.0f}%)" for r in bad_roads.itertuples()) + ".")

        with st.expander("What each gap means and the suggested response"):
            st.table(pd.DataFrame({"Gap": list(GAP_ACTIONS), "Suggested response": list(GAP_ACTIONS.values())}))

        detail_cols = ["City", "Barangay", "Primary_Gap", "Poverty_Count", "Unemployment_Count",
                       "Water_Access", "Internet_Access", "Health_Need", "School_Need"]
        if has_hazard:
            detail_cols.append("Hazard")
        detail = hp[detail_cols].rename(columns={
            "City": "Municipality", "Primary_Gap": "Primary Gap", "Poverty_Count": "Poor Residents",
            "Unemployment_Count": "Unemployed Residents", "Water_Access": "Water Access (%)",
            "Internet_Access": "Internet Access (%)", "Health_Need": "Health Need", "School_Need": "School Need",
            "Hazard": "Disaster",
        })
        detail["Suggested Response"] = detail["Primary Gap"].map(GAP_ACTIONS)
        st.dataframe(detail, width="stretch", hide_index=True)
        st.download_button("Download recommendations as CSV", data=detail.to_csv(index=False).encode("utf-8"),
                           file_name="barangay_policy_recommendations.csv", mime="text/csv")

# ---------------------------- Data prep log ---------------------------------
with tabs[8]:
    st.markdown("### Data Preparation Log")
    log_df = pd.DataFrame(log, columns=["Step", "Rows affected"])
    log_df["Rows affected"] = log_df["Rows affected"].astype(str)
    st.dataframe(log_df, width="stretch", hide_index=True)
    st.write(
        "Columns are located by their header text, so the barangay table and the road table are read correctly "
        "even if columns are added or moved. Poverty in the source file is stored as a **count of poor residents** "
        "(despite the column name `poverty_rate`), and Unemployment as a count of unemployed residents. The "
        "dashboard keeps them as counts, matching the dataset rubric, and also shows them as a percentage of "
        "population. Health and school columns are need levels where High means greatest need. If the file has a "
        "disaster / hazard column, its names are converted to High / Medium / Low with the legend. Roads are "
        "matched to barangays by the barangay name inside the Road Name."
    )
