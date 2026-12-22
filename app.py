import io
import os
import re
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
    train_test_split, StratifiedKFold, cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc,
)

# ============================================================================
# Page setup
# ============================================================================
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
.metric-card {
    border: 1px solid #cbd5e1; border-top: 4px solid #1e40af; border-radius: 8px;
    background: #ffffff; padding: 16px; text-align: center; margin-bottom: 8px;
}
.metric-card .label { color: #475569; font-weight: 600; }
.metric-card .value { color: #1e40af; font-size: 2rem; font-weight: 700; }
.metric-card .best { color: #475569; font-size: 0.9rem; }
.dashboard-subtitle { font-size: 1.1rem; color: #475569; margin-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

st.title("Barangay Priority Dashboard")
st.markdown(
    '<div class="dashboard-subtitle">Classification-Based Techniques for Identifying Priority '
    'Barangays for Community Development &mdash; Agusan del Sur</div>',
    unsafe_allow_html=True,
)

# ============================================================================
# Constants
# ============================================================================
# The first file found next to app.py is loaded automatically
DEFAULT_FILES = ["Dataset_Finalized.xlsx", "Dataset_Final_1.xlsx", "Dataset_Final.xlsx"]

# The workbook holds two side-by-side tables separated by an empty column:
#   left  : one row per barangay
#   right : one row per road, starting at the column headed "Municipality"
# Columns are found by header text, so an added or moved column does not shift the data.
# internal name -> list of alternatives; each alternative is a tuple of words that must ALL appear in the header
BRGY_KEYS = {
    "Region": [("region",)], "Province": [("province",)], "City": [("city",)],
    "Barangay": [("barangay",)], "PSGC_Code": [("psgc",)],
    "Latitude": [("latitude",)], "Longitude": [("longitude",)],
    "Households": [("household",)], "Population": [("popol",), ("population",)],
    "Poverty_Count": [("poverty",)], "Unemployment_Count": [("unemploy",)],
    "Water_Access": [("water",)], "Internet_Access": [("internet",)],
    "Hazard": [("disaster",), ("hazard",)],
    "Health_Km": [("health", "distance")], "Health_Min": [("health", "time")],
    "Health_Level": [("health", "level")],
    "School_Km": [("school", "distance")], "School_Min": [("school", "time")],
    "School_Level": [("school", "level")],
    "Priority_Level": [("priority",)],
}
OPTIONAL_BRGY = ["PSGC_Code"]
ROAD_COLS = [
    "Municipality", "Road_Name", "Year", "Total_km", "Fair", "Good", "Poor", "Bad",
    "Concrete", "Gravel", "Earth", "Paved", "Unpaved", "Road_Level",
]
ROAD_NUM = ["Total_km", "Fair", "Good", "Poor", "Bad", "Concrete", "Gravel", "Earth", "Paved", "Unpaved"]

# Disaster names are converted to High / Medium / Low with the legend printed in the dataset
HAZARD_KEYWORDS = {
    "High": ["earthquake", "ground rupture", "liquefaction", "volcanic", "lahar", "landslide",
             "flood", "typhoon", "tropical storm", "storm surge", "epidemic"],
    "Medium": ["aftershock", "tropical depression", "shear line", "itcz", "heavy rain",
               "strong wind", "drought", "el nino", "el niño", "la nina", "la niña", "forest fire"],
    "Low": ["easterlies", "lightning", "tornado", "sinkhole", "structural fire", "red tide",
            "habagat", "amihan", "monsoon"],
}
LEVEL_NUM = {"Low": 0, "Medium": 1, "High": 2}
ROAD_LEVEL_NUM = {"Not rated": -1, "Low": 0, "Medium": 1, "High": 2}
NUM_ROAD_LEVEL = {v: k for k, v in ROAD_LEVEL_NUM.items()}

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
# service gap -> (column that ranks how severe it is, column holding its need level)
GAP_SOURCES = {
    "Poverty": ("Poverty_Count", "Poverty_Need", True),
    "Unemployment": ("Unemployment_Count", "Unemployment_Need", True),
    "Water": ("Water_Access", "Water_Need", False),
    "Internet": ("Internet_Access", "Internet_Need", False),
    "Health": ("Health_Km", "Health_Need", True),
    "School": ("School_Km", "School_Need", True),
    "Hazard": ("Hazard_Num", "Hazard_Level", True),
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
    "Water_Access", "Internet_Access", "Hazard_Level",
    "Health_Km", "Health_Min", "Health_Need", "School_Km", "School_Min", "School_Need",
]
ROAD_FEATURES = ["Road_Poor_Bad_Pct", "Road_Unpaved_Pct"]
LOCATION_FEATURES = ["Latitude", "Longitude"]

FRIENDLY = {
    "Households": "Households", "Population": "Population",
    "Poverty_Count": "Poor residents", "Unemployment_Count": "Unemployed residents",
    "Water_Access": "Water access (%)", "Internet_Access": "Internet access (%)",
    "Hazard_Level": "Hazard level",
    "Health_Km": "Distance to health facility (km)", "Health_Min": "Health travel time (min)",
    "Health_Need": "Health need level",
    "School_Km": "Distance to high school (km)", "School_Min": "School travel time (min)",
    "School_Need": "School need level",
    "Road_Poor_Bad_Pct": "Roads poor/bad (%)", "Road_Unpaved_Pct": "Roads unpaved (%)",
    "Latitude": "Latitude", "Longitude": "Longitude",
}

# Numeric indicators that can be charted
NUM_LABELS = {
    "Poverty_Count": "Poor residents", "Unemployment_Count": "Unemployed residents",
    "Poverty_Pct": "Poverty (% of population)", "Unemployment_Pct": "Unemployment (% of population)",
    "Water_Access": "Water access (%)", "Internet_Access": "Internet access (%)",
    "Health_Km": "Distance to health facility (km)", "Health_Min": "Health travel time (min)",
    "School_Km": "Distance to high school (km)", "School_Min": "School travel time (min)",
    "Population": "Population", "Households": "Households",
}


# ============================================================================
# Cleaning helpers
# ============================================================================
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
    text = re.sub(r"\(.*?\)", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def hazard_level(text):
    """Disaster name -> High / Medium / Low (the worst level wins if several names are listed)."""
    if not isinstance(text, str):
        return np.nan
    t = text.lower()
    found = [lvl for lvl, kws in HAZARD_KEYWORDS.items() if any(k in t for k in kws)]
    return max(found, key=lambda lv: LEVEL_NUM[lv]) if found else np.nan


def hazard_label(text):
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
    if v.startswith(("mid", "moder")):
        return "Medium"
    return np.nan


def normalize_road_level(v):
    lvl = first_word_level(v)
    return lvl if isinstance(lvl, str) else "Not rated"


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
    for name, alternatives in BRGY_KEYS.items():
        for words in alternatives:
            hit = next((i for i in range(limit)
                        if i not in found.values() and all(w in heads[i] for w in words)), None)
            if hit is not None:
                found[name] = hit
                break
    missing = [n for n in BRGY_KEYS if n not in found and n not in OPTIONAL_BRGY]
    if missing:
        raise ValueError("Could not find these columns in the header row: " + ", ".join(missing))
    return found, road_start


def link_roads_to_barangays(df, detail):
    """Match each road to the barangay(s) named in its Road Name, inside the same municipality.

    'Aguinaldo - Odiong Rd.' is linked to both Aguinaldo and Odiong. Roads that carry no barangay
    name stay at municipality level. Returns (road table with 'Linked_Barangays', per-barangay aggregate).
    """
    by_city = {}
    for idx, row in df[["City", "Barangay"]].iterrows():
        key = name_key(row["Barangay"])
        if key:
            by_city.setdefault(str(row["City"]).lower(), []).append((key, idx))

    linked_names, link_pairs = [], []
    for ridx, road in detail.iterrows():
        rkey = f" {name_key(road['Road_Name'])} "
        hits = [(k, b) for k, b in by_city.get(str(road["Municipality"]).lower(), []) if f" {k} " in rkey]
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
    joined = pairs.join(detail[["Total_km", "Good", "Fair", "Poor", "Bad", "Concrete", "Gravel", "Earth",
                                "Road_Level"]], on="road_idx")
    joined["lvl_num"] = joined["Road_Level"].map(ROAD_LEVEL_NUM)
    agg = joined.groupby("brgy_idx").agg(
        Brgy_Roads=("road_idx", "count"), Brgy_Road_km=("Total_km", "sum"),
        Good=("Good", "sum"), Fair=("Fair", "sum"), Poor=("Poor", "sum"), Bad=("Bad", "sum"),
        Concrete=("Concrete", "sum"), Gravel=("Gravel", "sum"), Earth=("Earth", "sum"),
        Worst=("lvl_num", "max"),
    )
    rated = agg[["Good", "Fair", "Poor", "Bad"]].sum(axis=1)
    surf = agg[["Concrete", "Gravel", "Earth"]].sum(axis=1)
    agg["Brgy_Poor_Bad_Pct"] = (agg["Poor"] + agg["Bad"]) / rated.replace(0, np.nan) * 100
    agg["Brgy_Unpaved_Pct"] = (agg["Gravel"] + agg["Earth"]) / surf.replace(0, np.nan) * 100
    agg["Brgy_Road_Level"] = agg["Worst"].map(NUM_ROAD_LEVEL)
    return detail, agg


# ============================================================================
# Loading and cleaning
# ============================================================================
@st.cache_data(show_spinner="Reading and cleaning dataset...")
def load_and_clean(file_bytes: bytes, file_name: str):
    log, flags = [], []
    buf = io.BytesIO(file_bytes)
    raw = pd.read_csv(buf) if file_name.lower().endswith(".csv") else pd.read_excel(buf, sheet_name=0, header=0)

    found, road_start = locate_columns(raw)
    df = pd.DataFrame({name: raw.iloc[:, i] for name, i in found.items()})
    if "PSGC_Code" not in df:
        df["PSGC_Code"] = np.nan

    # the row under the headers holds the rubric text (no barangay name): keep it as the legend
    legend = {}
    for _, row in raw[raw.iloc[:, found["Barangay"]].isna()].iterrows():
        for name in ("Poverty_Count", "Unemployment_Count", "Water_Access", "Internet_Access",
                     "Hazard", "Priority_Level"):
            v = row.iloc[found[name]]
            if name not in legend and isinstance(v, str) and v.strip():
                legend[name] = v.strip()

    roads = None
    if road_start is not None and raw.shape[1] >= road_start + len(ROAD_COLS):
        roads = raw.iloc[:, road_start:road_start + len(ROAD_COLS)].copy()
        roads.columns = ROAD_COLS
    n_raw = len(df)

    # text cleanup
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(strip_invisible).replace("", np.nan)

    # Region / Province / City are only written on the first row of each group (merged cells)
    n_fill = int(df[["Region", "Province", "City"]].isna().any(axis=1).sum())
    df[["Region", "Province", "City"]] = df[["Region", "Province", "City"]].ffill()
    log.append(("Fill down Region / Province / City (merged-cell layout)", n_fill))

    before = len(df)
    df = df[df["Barangay"].notna()].copy()
    log.append(("Drop legend / blank rows (no Barangay name)", before - len(df)))

    before = len(df)
    df["Priority_Level"] = df["Priority_Level"].map(normalize_priority)
    df = df.dropna(subset=["Priority_Level"]).reset_index(drop=True)
    log.append(("Drop rows with missing / unreadable Priority_Level", before - len(df)))

    num_cols = ["Latitude", "Longitude", "Households", "Population", "Poverty_Count", "Unemployment_Count",
                "Water_Access", "Internet_Access", "Health_Km", "Health_Min", "School_Km", "School_Min"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # households AND population both zero = a missing record, not a real zero
    empty = (df["Households"] == 0) & (df["Population"] == 0)
    if empty.any():
        df.loc[empty, ["Households", "Population", "Poverty_Count", "Unemployment_Count"]] = np.nan
        log.append(("Zero households & population treated as missing", int(empty.sum())))

    for col in [c for c in num_cols if c not in ("Latitude", "Longitude")]:
        miss = int(df[col].isna().sum())
        if miss:
            df[col] = df[col].fillna(df[col].median())
            log.append((f"Median imputation: {col}", miss))

    zero_pov = df[df["Poverty_Count"] == 0]
    if len(zero_pov):
        flags.append(("Poverty count reported as 0 (kept as given, may be an unreported value)",
                      len(zero_pov), ", ".join(f"{b} ({c})" for b, c in zip(zero_pov["Barangay"], zero_pov["City"]))))

    for col in ["Poverty_Count", "Unemployment_Count"]:
        over = df[col] > df["Population"]
        if over.any():
            flags.append((f"{col} larger than Population (capped at Population)", int(over.sum()),
                          ", ".join(f"{b} ({c})" for b, c in zip(df.loc[over, "Barangay"], df.loc[over, "City"]))))
            df.loc[over, col] = df.loc[over, "Population"]
            log.append((f"Cap {col} at Population", int(over.sum())))

    for col in ["Water_Access", "Internet_Access"]:
        bad = int(((df[col] < 0) | (df[col] > 100)).sum())
        df[col] = df[col].clip(0, 100)
        if bad:
            log.append((f"Clip out-of-range: {col}", bad))

    # Health / School levels are NEED levels (High = hardest to reach a facility)
    for col, src in (("Health_Need", "Health_Level"), ("School_Need", "School_Level")):
        df[col] = df[src].map(first_word_level)
        miss = int(df[col].isna().sum())
        if miss:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
            log.append((f"Mode imputation: {col}", miss))
    df = df.drop(columns=["Health_Level", "School_Level"])

    # school level does not follow distance alone in this file: report it
    sch_range = df.groupby("School_Need")["School_Km"].agg(["min", "max"])
    if {"High", "Low"} <= set(sch_range.index) and sch_range.loc["High", "min"] < sch_range.loc["Medium", "min"]:
        odd = df[(df["School_Need"] == "High") & (df["School_Km"] <= df.loc[df["School_Need"] == "Medium", "School_Km"].min())]
        if len(odd):
            flags.append(("School level is High although distance is within the Low/Medium range (kept as given)",
                          len(odd), ", ".join(f"{b} ({c}, {d:g} km)" for b, c, d in zip(odd["Barangay"], odd["City"], odd["School_Km"]))))

    # disaster name -> hazard level
    df["Hazard"] = df["Hazard"].map(hazard_label)
    df["Hazard_Level"] = df["Hazard"].map(hazard_level)
    unknown = df.loc[df["Hazard_Level"].isna(), "Hazard"].dropna().unique().tolist()
    miss = int(df["Hazard_Level"].isna().sum())
    if miss:
        df["Hazard_Level"] = df["Hazard_Level"].fillna(df["Hazard_Level"].mode().iloc[0])
        log.append((f"Mode imputation: Hazard_Level (names not in legend: {', '.join(map(str, unknown)) or 'blank'})", miss))
    df["Hazard"] = df["Hazard"].fillna("Unspecified")
    df["Hazard_Num"] = df["Hazard_Level"].map(LEVEL_NUM)
    log.append(("Convert disaster names to High/Medium/Low using the dataset legend", len(df)))

    if df["PSGC_Code"].isna().any():
        miss_psgc = df[df["PSGC_Code"].isna()]
        flags.append(("PSGC code missing", len(miss_psgc),
                      ", ".join(f"{b} ({c})" for b, c in zip(miss_psgc["Barangay"], miss_psgc["City"]))))
    dup = df[df.duplicated("Barangay", keep=False)]
    if len(dup):
        flags.append(("Barangay names shared by several municipalities (always pair name with municipality)",
                      int(dup["Barangay"].nunique()), ", ".join(sorted(dup["Barangay"].unique())[:12]) + " ..."))

    # derived columns
    df["Poverty_Pct"] = (df["Poverty_Count"] / df["Population"] * 100).round(1)
    df["Unemployment_Pct"] = (df["Unemployment_Count"] / df["Population"] * 100).round(1)
    df["Poverty_Need"] = df["Poverty_Count"].map(need_poverty)
    df["Unemployment_Need"] = df["Unemployment_Count"].map(need_unemployment)
    df["Water_Need"] = df["Water_Access"].map(need_water)
    df["Internet_Need"] = df["Internet_Access"].map(need_internet)

    needs = pd.DataFrame({k: df[c] for k, c in NEED_COLS.items()})
    df["High_Need_Count"] = (needs == "High").sum(axis=1)
    df["High_Needs"] = needs.apply(lambda r: ", ".join(k for k, v in r.items() if v == "High"), axis=1)

    # ---------------- roads ----------------
    muni = pd.DataFrame()
    road_detail = pd.DataFrame()
    df["Road_Source"] = "No road data"
    df["Brgy_Roads"] = 0
    df["Brgy_Road_km"] = 0.0
    df["Road_Names"] = ""
    df["Road_Level"] = "No road data"
    for col in ROAD_FEATURES:
        df[col] = np.nan

    if roads is not None:
        roads = roads.dropna(how="all").copy()
        roads["Municipality"] = roads["Municipality"].map(strip_invisible).replace("", np.nan).ffill()
        roads["Road_Name"] = roads["Road_Name"].map(strip_invisible)
        for col in ROAD_NUM:
            roads[col] = pd.to_numeric(roads[col], errors="coerce").fillna(0.0)
        roads["Year"] = pd.to_numeric(roads["Year"], errors="coerce")
        roads["Road_Level"] = roads["Road_Level"].map(normalize_road_level)

        is_total = roads["Municipality"].astype(str).str.contains("Total", case=False, na=False)
        totals = roads[is_total].copy()
        detail = roads[~is_total & roads["Municipality"].notna() & roads["Road_Name"].notna()].copy()
        log.append(("Road table: summary 'Total' rows excluded from road-level analysis", int(is_total.sum())))

        grand = totals[totals["Municipality"].str.lower().str.startswith("all")]
        if len(grand):
            file_km = float(grand["Total_km"].iloc[0])
            log.append(("Road length check: roads listed vs 'All municipalities Total' (km)",
                        f"{detail['Total_km'].sum():.2f} vs {file_km:.2f}"))

        city_lookup = {c.lower(): c for c in df["City"].dropna().unique()}
        detail["Municipality"] = detail["Municipality"].map(lambda m: city_lookup.get(str(m).lower(), m))

        detail, brgy_roads = link_roads_to_barangays(df, detail)
        n_linked = int((detail["Linked_Barangays"] != "").sum())
        log.append(("Roads linked to a barangay through the barangay name in the Road Name", f"{n_linked} / {len(detail)}"))
        road_detail = detail.reset_index(drop=True)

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
        muni["Road_Poor_Bad_Pct"] = (muni["Poor"] + muni["Bad"]) / cond.replace(0, np.nan) * 100
        muni["Road_Unpaved_Pct"] = (muni["Gravel"] + muni["Earth"]) / surf.replace(0, np.nan) * 100
        muni = muni.round(2)

        lvl = totals.copy()
        lvl["Municipality"] = lvl["Municipality"].str.replace(r"\s*Total\s*$", "", regex=True).str.strip()
        lvl = lvl[~lvl["Municipality"].str.lower().str.startswith("all")]
        lvl["Municipality"] = lvl["Municipality"].map(lambda m: city_lookup.get(str(m).lower(), m))
        muni = muni.merge(lvl[["Municipality", "Road_Level"]], on="Municipality", how="left")
        muni["Road_Level"] = muni["Road_Level"].fillna("Not rated")

        # 1) municipal values as the fallback
        key = muni.set_index(muni["Municipality"].str.lower())[ROAD_FEATURES + ["Road_Level"]]
        city_key = df["City"].str.lower()
        for col in ROAD_FEATURES:
            df[col] = city_key.map(key[col])
        muni_level = city_key.map(key["Road_Level"])
        df["Road_Level"] = muni_level.fillna("No road data")
        df.loc[df["Road_Poor_Bad_Pct"].notna(), "Road_Source"] = "Municipal average"

        # 2) barangay-specific values wherever the road name points to the barangay
        if not brgy_roads.empty:
            idx = df.index.to_series()
            df["Brgy_Roads"] = idx.map(brgy_roads["Brgy_Roads"]).fillna(0).astype(int)
            df["Brgy_Road_km"] = idx.map(brgy_roads["Brgy_Road_km"]).fillna(0.0).round(2)
            for col, src in (("Road_Poor_Bad_Pct", "Brgy_Poor_Bad_Pct"), ("Road_Unpaved_Pct", "Brgy_Unpaved_Pct")):
                specific = idx.map(brgy_roads[src])
                df[col] = specific.where(specific.notna(), df[col])
            has_pb = idx.map(brgy_roads["Brgy_Poor_Bad_Pct"]).notna()
            worst = idx.map(brgy_roads["Brgy_Road_Level"])
            use_worst = has_pb & worst.notna() & (worst != "Not rated")
            df["Road_Level"] = worst.where(use_worst, df["Road_Level"])
            df.loc[has_pb, "Road_Source"] = "Barangay roads (by road name)"
        df[ROAD_FEATURES] = df[ROAD_FEATURES].round(1)

        for lbl, n in (("Barangays with their own roads (matched by road name)", "Barangay roads (by road name)"),
                       ("Barangays using their municipality's road average", "Municipal average"),
                       ("Barangays with no road data (road features filled with the median when used)", "No road data")):
            log.append((lbl, int((df["Road_Source"] == n).sum())))

        no_roads = sorted(set(df["City"]) - set(muni["Municipality"]))
        if no_roads:
            flags.append(("Municipalities with barangays but no road records", len(no_roads), ", ".join(no_roads)))
        n_unrated = int((detail["Road_Level"] == "Not rated").sum())
        if n_unrated:
            flags.append(("Roads with no condition rating (shown as 'Not rated')", n_unrated,
                          "no condition or surface km recorded for them"))

    log.append(("Rows retained out of rows read", f"{len(df)} / {n_raw}"))
    return {"df": df.reset_index(drop=True), "muni": muni, "roads": road_detail,
            "log": log, "flags": flags, "legend": legend}


# ============================================================================
# Data source
# ============================================================================
with st.sidebar:
    uploaded = st.file_uploader("Upload Dataset (CSV or Excel)", type=["csv", "xlsx"])

if uploaded is not None:
    file_bytes, file_name = uploaded.getvalue(), uploaded.name
elif any(os.path.exists(f) for f in DEFAULT_FILES):
    DEFAULT_FILE = next(f for f in DEFAULT_FILES if os.path.exists(f))
    with open(DEFAULT_FILE, "rb") as fh:
        file_bytes, file_name = fh.read(), DEFAULT_FILE
    st.sidebar.caption(f"Using bundled file: {DEFAULT_FILE}")
else:
    st.info("Please upload a dataset to view the dashboard.")
    st.stop()

try:
    data = load_and_clean(file_bytes, file_name)
except Exception as exc:
    st.error(f"Unable to read the dataset: {exc}")
    st.stop()
df, muni, road_detail = data["df"], data["muni"], data["roads"]
log, flags, legend = data["log"], data["flags"], data["legend"]

if len(df) < 30 or df["Priority_Level"].nunique() < 2:
    st.error("Not enough labelled barangays to train the classifiers.")
    st.stop()

has_roads = not muni.empty


# ============================================================================
# Modelling
# ============================================================================
def build_matrix(frame: pd.DataFrame, feats):
    X = frame[feats].copy()
    for col in ("Health_Need", "School_Need", "Hazard_Level"):
        if col in X:
            X[col] = X[col].map(LEVEL_NUM)
    for col in ROAD_FEATURES + LOCATION_FEATURES:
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
    # settings limit model complexity to reduce overfitting (chosen by 5-fold CV on the training split)
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42),
        "Gaussian Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(kernel="rbf", C=1, gamma="scale", random_state=42),
    }


def class_scores(model, X):
    """One score per class, needed for ROC curves (SVM has no probabilities by default)."""
    s = model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)
    return np.column_stack([-s, s]) if s.ndim == 1 else s


def macro_roc(y_true, scores):
    """Average of the one-vs-rest ROC curves of all classes."""
    grid = np.linspace(0, 1, 201)
    tprs, aucs = [], []
    for c in range(scores.shape[1]):
        fpr, tpr, _ = roc_curve((y_true == c).astype(int), scores[:, c])
        aucs.append(auc(fpr, tpr))
        tprs.append(np.interp(grid, fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    return np.r_[0.0, grid], np.r_[0.0, mean_tpr], float(np.mean(aucs))


@st.cache_data(show_spinner="Training classifiers...")
def run_models(X: pd.DataFrame, y: np.ndarray, k: int, version: str = "tuned-v4"):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, fitted, cms, cms_cv, cv_preds = [], {}, {}, {}, {}
    rocs, rocs_cv = {}, {}
    for name, est in get_models().items():
        pipe = make_pipeline(est, k).fit(X_tr, y_tr)
        fitted[name] = pipe
        tr_pred, te_pred = pipe.predict(X_tr), pipe.predict(X_te)
        # out-of-sample prediction for every barangay (each one predicted by a model that never saw it)
        cv_pred = cross_val_predict(make_pipeline(get_models()[name], k), X, y, cv=cv)
        cv_preds[name] = cv_pred
        method = "predict_proba" if hasattr(est, "predict_proba") else "decision_function"
        cv_score = cross_val_predict(make_pipeline(get_models()[name], k), X, y, cv=cv, method=method)
        rocs[name] = macro_roc(y_te, class_scores(pipe, X_te))
        if cv_score.ndim == 1:
            cv_score = np.column_stack([-cv_score, cv_score])
        rocs_cv[name] = macro_roc(y, cv_score)
        rows.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_tr, tr_pred),
            "Test Accuracy": accuracy_score(y_te, te_pred),
            "Precision": precision_score(y_te, te_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_te, te_pred, average="macro", zero_division=0),
            "F1": f1_score(y_te, te_pred, average="macro", zero_division=0),
            "CV Accuracy (all)": accuracy_score(y, cv_pred),
            "CV F1 (all)": f1_score(y, cv_pred, average="macro", zero_division=0),
            "CV Precision": precision_score(y, cv_pred, average="macro", zero_division=0),
            "CV Recall": recall_score(y, cv_pred, average="macro", zero_division=0),
        })
        cms[name] = confusion_matrix(y_te, te_pred, labels=np.unique(y))
        cms_cv[name] = confusion_matrix(y, cv_pred, labels=np.unique(y))

    rf_pipe = fitted["Random Forest"]
    mask = rf_pipe.named_steps["select"].get_support()
    selected = [f for f, m in zip(X.columns, mask) if m]
    rf_imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=selected)
    mi_all = pd.Series(mutual_info_classif(MinMaxScaler().fit_transform(X), y, random_state=42), index=X.columns)
    return {
        "results": pd.DataFrame(rows).set_index("Model"), "cms": cms, "cms_cv": cms_cv, "rocs": rocs, "rocs_cv": rocs_cv,
        "selected": selected, "rf_imp": rf_imp, "cv_preds": cv_preds, "mi": mi_all,
        "n_train": len(y_tr), "n_test": len(y_te),
        "baseline": float(np.bincount(y).max() / len(y)),
    }


# ============================================================================
# Sidebar controls
# ============================================================================
with st.sidebar:
    st.markdown("---")
    st.markdown("**Model settings**")
    use_roads = st.checkbox(
        "Add road indicators as features", value=False, disabled=not has_roads,
        help="Roads are matched to a barangay when the road name contains the barangay name; otherwise the "
             "municipality average is used, and barangays with no road data get the median.")
    use_location = st.checkbox(
        "Add latitude / longitude as features", value=False,
        help="Lets the models pick up geographic clustering of priority levels.")
    features = BASE_FEATURES + (ROAD_FEATURES if use_roads else []) + (LOCATION_FEATURES if use_location else [])
    k_features = st.slider("Retained features (k)", 3, len(features), min(8, len(features)))
    pred_model = st.selectbox("Model used for 'Predicted Priority'", list(get_models()), index=0)

X = build_matrix(df, features)
y = df["Priority_Level"].map(PRIORITY_CODE).values
out = run_models(X, y, k_features)
results_df, selected_features = out["results"], out["selected"]
rf_importance, mi_all = out["rf_imp"], out["mi"]
df["Predicted_Priority"] = [CODE_PRIORITY[c] for c in out["cv_preds"][pred_model]]

# primary service gap: highest need level first, then the worst percentile rank among all barangays
gap_score = {}
for gap, (value_col, need_col, higher_is_worse) in GAP_SOURCES.items():
    pct = df[value_col].rank(pct=True)
    pct = pct if higher_is_worse else 1 - pct
    gap_score[gap] = df[need_col].map(LEVEL_NUM) + 0.99 * pct
df["Primary_Gap"] = pd.DataFrame(gap_score).idxmax(axis=1)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


COLUMN_HELP = [  # (words in the column name, meaning); first match wins
    ("predicted", "priority level guessed by the computer model"),
    ("% high priority", "share of the municipality's barangays that are High Priority"),
    ("rank", "position among all barangays; 1 means worst"),
    ("all-barangay average", "average of all barangays, for comparison"),
    ("average", "average value for comparison"),
    ("primary gap", "the barangay's most serious problem"),
    ("high needs", "needs rated High (count or list)"),
    ("suggested", "recommended action"), ("current situation", "the recorded figures"),
    ("barangay (priority)", "barangay named in the road name, with its priority"),
    ("barangay in road name", "barangay matched from the road name"),
    ("barangays", "number of barangays"), ("municipality", "town or city"), ("city", "town or city"),
    ("unemploy", "unemployed residents (count, %, or need level, as shown)"),
    ("poverty", "poor residents (count, %, or need level, as shown)"),
    ("water", "water supply access (% or need level)"), ("internet", "internet access (% or need level)"),
    ("health", "access to a health facility (km, minutes or need level)"),
    ("school", "access to a high school (km, minutes or need level)"),
    ("hazard", "disaster type or its risk level"), ("disaster", "disaster type or risk"),
    ("poor/bad", "percent of rated road length that is Poor or Bad"),
    ("unpaved", "gravel or earth road (km or %)"), ("paved", "paved road (km)"),
    ("road level", "road rating given in the dataset"), ("road name", "name of the road"),
    ("roads", "number of roads"), ("km", "length or distance in kilometres"),
    ("good", "road km in good condition"), ("fair", "road km in fair condition"),
    ("poor", "road km in poor condition"), ("bad", "road km in bad condition"),
    ("concrete", "concrete road km"), ("gravel", "gravel road km"), ("earth", "earth road km"),
    ("priority", "priority level or number of barangays at that level"),
    ("population", "number of residents"), ("household", "number of households"),
    ("train accuracy", "share correct on the data used for learning"),
    ("test accuracy", "share correct on unseen test barangays"),
    ("cv accuracy", "share correct in 5-round cross-validation"),
    ("accuracy", "share of predictions that are correct"),
    ("auc", "how well the model separates the levels (0.5 = guessing, 1 = perfect)"),
    ("precision", "of those predicted as a level, how many really are"),
    ("recall", "of those really in a level, how many were found"),
    ("f1", "balance of precision and recall (0 to 1, higher is better)"),
    ("found", "actual barangays of that level the model identified"),
    ("indicator", "what is being measured"), ("value", "recorded figure"),
    ("level", "High, Medium or Low rating"), ("total", "total count or length"),
    ("barangay", "barangay name"), ("year", "year recorded for the road"),
    ("region", "region"), ("province", "province"), ("latitude", "map position, north-south"),
    ("longitude", "map position, east-west"), ("psgc", "official geographic code"),
    ("step", "cleaning action done"), ("rows affected", "how many records it changed"),
    ("check", "data problem looked for"), ("count", "how many were found"), ("details", "which records"),
    ("gap", "type of problem"), ("model", "computer method used"),
]


def show_table(data, note="", **kwargs):
    frame = getattr(data, "data", data)
    names = ([frame.index.name] if frame.index.name else []) + list(frame.columns)
    if note:
        st.markdown(note)
    with st.expander("What do the columns mean? (click to open)"):
        lines = []
        for c in names:
            key = str(c).lower().replace("_", " ")
            meaning = next((m for w, m in COLUMN_HELP if w in key), None)
            if meaning:
                lines.append(f"- **{c}**: {meaning}")
        st.markdown("\n".join(lines))
    st.dataframe(data, **kwargs)


def guide(shows, learn, how):
    st.info(f"**What this tab shows:** {shows}\n\n**What you will learn:** {learn}\n\n**How to use it:** {how}")


def about(shows, learn):
    st.markdown(f"**What this shows:** {shows}  \n**What you will learn:** {learn}")


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


with st.expander("How to use this dashboard (read me first)", expanded=True):
    st.markdown(
        "This dashboard helps identify which barangays in Agusan del Sur need help first.\n\n"
        "1. **Click a tab** below. Each one starts with a short guide.\n"
        "2. **Use the switches, lists and sliders** to change what is shown.\n"
        "3. **Left sidebar:** upload a new dataset, add road or location data to the models, "
        "set how many indicators they use, and pick the model behind *Predicted Priority*.\n\n"
        "**High** = needs attention first, **Medium** = next, **Low** = least urgent. "
        "**Actual** priority comes from the dataset; **Predicted** is the computer's estimate."
    )

# ============================================================================
# Tabs
# ============================================================================
tabs = st.tabs([
    "Overview", "Barangay Profile", "Need Indicators", "Health & School Access", "Road Inventory and Condition",
    "Model Evaluation", "Feature Importance", "Priority Registry",
    "Policy Recommendations", "Data & Preparation",
])

# ---------------------------- Overview ---------------------------------------
with tabs[0]:
    guide(*('An overview of all evaluated barangays: the totals, a priority map, comparison charts and summary tables for each municipality.', 'How many barangays are High, Medium or Low Priority, where they are, and how municipalities differ. Start here for the general picture.', 'Choose priority levels for the map and use View by to compare municipalities or barangays.'))
    counts = df["Priority_Level"].value_counts().reindex(PRIORITY_ORDER, fill_value=0)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Barangays evaluated", len(df))
    c2.metric("Municipalities", df["City"].nunique())
    c3.metric("Population", f"{int(df['Population'].sum()):,}")
    c4.metric("High Priority", int(counts["High Priority"]))
    c5.metric("Medium Priority", int(counts["Medium Priority"]))
    c6.metric("Low Priority", int(counts["Low Priority"]))

    st.markdown("### Priority Map")
    shown = st.multiselect("Priority levels shown on map", PRIORITY_ORDER, default=PRIORITY_ORDER, key="map_filter")
    map_df = df[df["Priority_Level"].isin(shown)].dropna(subset=["Latitude", "Longitude"]).copy()
    if map_df.empty:
        st.info("Select at least one priority level.")
    else:
        map_df["color"] = map_df["Priority_Level"].map(PALETTE)
        about('This map shows one dot for every barangay at its recorded location. Red means High, amber means Medium and green means Low Priority.', 'You will see where priority barangays are located. Several red dots close together suggest an area that may need coordinated help.')
        st.map(map_df, latitude="Latitude", longitude="Longitude", color="color", size=250)
        st.caption("Red = High, amber = Medium, green = Low priority.")

    st.markdown("### Priority Distribution")
    dist_view = st.radio("View by", ["Municipality", "Barangay"], horizontal=True, key="dist_view")
    if dist_view == "Municipality":
        colA, colB = st.columns(2)
        with colA:
            bd_labels = {
                "City": "Municipality", "Hazard": "Disaster name", "Hazard_Level": "Hazard level",
                "Health_Need": "Health need", "School_Need": "School need",
                "Poverty_Need": "Poverty need", "Unemployment_Need": "Unemployment need",
                "Water_Need": "Water need", "Internet_Need": "Internet need",
                "Road_Level": "Road level", "Road_Source": "Road data source",
            }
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
            about('Each bar is one group from the list above, and its height is the number of barangays in it. The colors divide the bar by priority level.', 'You will learn which groups are largest and which have the most High Priority barangays. A tall bar is not always urgent, so check how much of it is red.')
            show(fig)

        with colB:
            ind = st.selectbox("Average indicator by municipality:", list(NUM_LABELS), format_func=NUM_LABELS.get)
            line_df = df.groupby(["City", "Priority_Level"])[ind].mean().unstack()
            line_df = line_df.reindex(columns=[c for c in PRIORITY_ORDER if c in line_df.columns])
            fig2, ax2 = plt.subplots(figsize=(8, 4.2))
            line_df.plot(kind="line", marker="o", ax=ax2, color=[PALETTE[c] for c in line_df.columns])
            ax2.set_xticks(range(len(line_df.index)))
            ax2.set_xticklabels(line_df.index, rotation=60, ha="right", fontsize=8)
            ax2.set_ylabel(f"Average {NUM_LABELS[ind].lower()}")
            ax2.set_xlabel("Municipality")
            ax2.legend(title="Priority", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
            clean_axes(ax2)
            plt.tight_layout()
            about('This chart shows the average of your chosen indicator in each municipality, with a separate line for each priority level.', 'You will learn how municipalities differ and whether High Priority barangays have different averages from the rest. Each dot is an average, not one barangay.')
            show(fig2)
            st.caption("Gaps in a line mean that municipality has no barangay at that priority level.")
    else:
        d1, d2 = st.columns(2)
        with d1:
            d_city = st.selectbox("Municipality", sorted(df["City"].unique()), key="dist_city")
        with d2:
            d_ind = st.selectbox("Indicator", list(NUM_LABELS), format_func=NUM_LABELS.get, key="dist_brgy_ind")
        sub = df[df["City"] == d_city].sort_values(d_ind)
        for holder, level in zip(st.columns(3), PRIORITY_ORDER):
            holder.metric(level, int((sub["Priority_Level"] == level).sum()))

        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.28 * len(sub) + 1)))
        bars = ax.barh(sub["Barangay"], sub[d_ind], color=sub["Priority_Level"].map(PALETTE).tolist())
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set_xlabel(NUM_LABELS[d_ind])
        ax.set_title(f"Barangays of {d_city}, colored by priority level", fontsize=11)
        ax.tick_params(axis="y", labelsize=8)
        ax.margins(x=0.1)
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar is one barangay in the chosen municipality. Its length is the value of your chosen indicator and its color is the priority level.', 'You will find the highest and lowest barangays. For most indicators a longer bar means a greater concern, but for water and internet access a longer bar is better.')
        show(fig)
        st.caption("Red = High, amber = Medium, green = Low priority.")

    st.write(
        f"Across the {len(df)} evaluated barangays, {int(counts['High Priority'])} "
        f"({counts['High Priority'] / len(df):.1%}) are classified High Priority and need immediate intervention."
    )

    st.markdown("### Municipality Summary")
    ms = df.groupby("City").agg(
        Barangays=("Barangay", "count"), Households=("Households", "sum"), Population=("Population", "sum"),
        High=("Priority_Level", lambda s: int((s == "High Priority").sum())),
        Medium=("Priority_Level", lambda s: int((s == "Medium Priority").sum())),
        Low=("Priority_Level", lambda s: int((s == "Low Priority").sum())),
        Water=("Water_Access", "mean"), Internet=("Internet_Access", "mean"),
        Health_km=("Health_Km", "mean"), School_km=("School_Km", "mean"),
    )
    ms["% High"] = (ms["High"] / ms["Barangays"] * 100).round(1)
    ms = ms.round(1).reset_index().rename(columns={
        "City": "Municipality", "High": "High Priority", "Medium": "Medium Priority", "Low": "Low Priority",
        "Water": "Avg water access (%)", "Internet": "Avg internet access (%)",
        "Health_km": "Avg km to health facility", "School_km": "Avg km to high school",
        "% High": "% High Priority"})
    about('This table totals and averages the barangays of each municipality and lists first those with the largest share of High Priority.', 'You will learn which municipalities may need attention first. Compare the percentage as well as the count, because municipalities have different numbers of barangays.')
    show_table(ms.sort_values("% High Priority", ascending=False), width="stretch", hide_index=True)

    st.markdown("### Indicator Averages by Priority Level")
    avg_cols = ["Population", "Households", "Poverty_Count", "Unemployment_Count", "Poverty_Pct",
                "Unemployment_Pct", "Water_Access", "Internet_Access", "Health_Km", "Health_Min",
                "School_Km", "School_Min"]
    summary = df.groupby("Priority_Level")[avg_cols].mean().round(2)
    summary = summary.reindex([c for c in PRIORITY_ORDER if c in summary.index])
    summary.columns = [NUM_LABELS.get(c, c) for c in summary.columns]
    about('This table gives the average figures of High, Medium and Low Priority barangays side by side.', 'You will see how the three groups differ, for example in population, poverty or distance. A difference in averages does not prove that it causes the priority level.')
    show_table(summary, width="stretch")

# ---------------------------- Barangay profile -------------------------------
with tabs[1]:
    guide(*('A detailed record of one barangay, followed by a ranking of all barangays on the need you choose.', 'The strengths and weaknesses of a barangay compared with its municipality and with all barangays.', 'Select a municipality and barangay, then pick a classification to rank.'))
    st.markdown("### Barangay Profile")
    pc1, pc2 = st.columns(2)
    with pc1:
        p_city = st.selectbox("Municipality", sorted(df["City"].unique()), key="prof_city")
    with pc2:
        p_brgy = st.selectbox("Barangay", sorted(df.loc[df["City"] == p_city, "Barangay"]), key="prof_brgy")
    row = df[(df["City"] == p_city) & (df["Barangay"] == p_brgy)].iloc[0]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Actual priority", row["Priority_Level"].replace(" Priority", ""))
    m2.metric("Predicted priority", row["Predicted_Priority"].replace(" Priority", ""))
    m3.metric("Population", f"{int(row['Population']):,}")
    m4.metric("Households", f"{int(row['Households']):,}")
    m5.metric("Primary gap", row["Primary_Gap"])

    st.write(f"**{row['Barangay']}**, {row['City']}, {row['Province']}, {row['Region']}"
             + (f" (PSGC {int(row['PSGC_Code'])})" if pd.notna(row["PSGC_Code"]) else ""))

    spec = [
        ("Poor residents", "Poverty_Count", "Poverty_Need", True, "{:.0f}"),
        ("Unemployed residents", "Unemployment_Count", "Unemployment_Need", True, "{:.0f}"),
        ("Water access (%)", "Water_Access", "Water_Need", False, "{:.1f}"),
        ("Internet access (%)", "Internet_Access", "Internet_Need", False, "{:.1f}"),
        ("Distance to nearest BHS/RHU (km)", "Health_Km", "Health_Need", True, "{:.1f}"),
        ("Health travel time (min)", "Health_Min", "Health_Need", True, "{:.0f}"),
        ("Distance to nearest high school (km)", "School_Km", "School_Need", True, "{:.1f}"),
        ("School travel time (min)", "School_Min", "School_Need", True, "{:.0f}"),
    ]
    prof_rows = []
    city_df = df[df["City"] == p_city]
    for label, col, need_col, higher_worse, fmt in spec:
        val = row[col]
        rank = int((df[col] > val).sum() + 1) if higher_worse else int((df[col] < val).sum() + 1)
        prof_rows.append({
            "Indicator": label, "Value": fmt.format(val), "Need level": row[need_col],
            f"{p_city} average": fmt.format(city_df[col].mean()),
            "All-barangay average": fmt.format(df[col].mean()),
            "Rank (1 = worst)": f"{rank} of {len(df)}",
        })
    prof_rows.append({
        "Indicator": f"Disaster: {row['Hazard']}", "Value": row["Hazard"], "Need level": row["Hazard_Level"],
        f"{p_city} average": "", "All-barangay average": "", "Rank (1 = worst)": "",
    })
    about("This table lists the selected barangay's figures and need levels, next to the municipal and overall averages and its rank.", 'You will learn where this barangay does better or worse than others. A rank of 1 means it is the worst on that indicator.')
    show_table(pd.DataFrame(prof_rows), width="stretch", hide_index=True)
    st.write(f"High-need dimensions: **{row['High_Needs'] or 'none'}** ({int(row['High_Need_Count'])} of 7).")

    st.markdown("---")
    st.markdown("### All Barangays by Classification")
    classes = {
        "Poverty": ("Poverty_Count", "Poverty_Need", True, "%.0f", "Poor residents"),
        "Unemployment": ("Unemployment_Count", "Unemployment_Need", True, "%.0f", "Unemployed residents"),
        "Water": ("Water_Access", "Water_Need", False, "%.1f", "Water access (%)"),
        "Internet": ("Internet_Access", "Internet_Need", False, "%.1f", "Internet access (%)"),
        "Health": ("Health_Km", "Health_Need", True, "%.1f", "Distance to health facility (km)"),
        "School": ("School_Km", "School_Need", True, "%.1f", "Distance to high school (km)"),
        "Disaster risk": ("Hazard", "Hazard_Level", True, None, "Disaster"),
    }
    choice = st.radio("Classification", list(classes), horizontal=True, key="class_choice")
    col, level_col, higher_worse, fmt, value_label = classes[choice]

    if fmt:
        rank = df[col].rank(method="min", ascending=not higher_worse)
    else:
        rank = df[level_col].map(LEVEL_NUM).rank(method="min", ascending=False)
    result = pd.DataFrame({"Barangay": df["Barangay"], "Municipality": df["City"],
                           value_label: df[col], "Level": df[level_col]})
    settings = {}
    if fmt:
        result["All-barangay average"] = df[col].mean()
        settings = {c: st.column_config.NumberColumn(format=fmt) for c in (value_label, "All-barangay average")}
    result["Rank (1 = worst)"] = rank.astype(int)
    result = result.sort_values(["Rank (1 = worst)", "Municipality", "Barangay"])
    about('This table ranks all barangays on the need you selected, starting with the worst.', 'You will learn which barangays should be checked first for that need. Barangays with equal values share the same rank.')
    show_table(result, width="stretch", hide_index=True, height=600, column_config=settings)
    st.caption("Barangays with the same value share the same rank. Disaster risk is ranked by its level only.")
    st.download_button("Download this table as CSV", data=result.to_csv(index=False).encode("utf-8"),
                       file_name="barangay_classification.csv", mime="text/csv", key="dl_class")

# ---------------------------- Need indicators -------------------------------
with tabs[2]:
    guide(*('The seven community needs: poverty, unemployment, water, internet, health facility access, high school access and disaster risk.', 'Which needs are most common, where they are concentrated, and what a particular barangay lacks.', 'Use View by to choose all barangays, one municipality or one barangay.'))
    st.markdown("### Community Need Indicators")
    need_view = st.radio("View by", ["All barangays", "Municipality", "Barangay"], horizontal=True, key="need_view")
    dims = {"Poverty": "Poverty", "Unemployment": "Unemployment", "Water": "Water supply",
            "Internet": "Internet access", "Health": "Health facility access",
            "School": "High school access", "Hazard": "Disaster risk"}

    def color_level(v):
        return {"High": "background-color: #fee2e2; color: #991b1b",
                "Medium": "background-color: #fef3c7; color: #92400e",
                "Low": "background-color: #dcfce7; color: #166534"}.get(v, "")

    if need_view == "All barangays":
        st.write("Which needs are most common, where they are concentrated, and how they relate to priority level.")
        high = pd.DataFrame({label: df[NEED_COLS[k]] == "High" for k, label in dims.items()})
        totals = high.sum().sort_values(ascending=False)

        n1, n2, n3 = st.columns(3)
        n1.metric("Most widespread need", totals.index[0])
        n2.metric("Barangays with that high need", f"{int(totals.iloc[0])} of {len(df)}")
        n3.metric("Barangays with 4 or more high needs", int((df["High_Need_Count"] >= 4).sum()))

        with st.expander("How is High need defined?"):
            about('This table states the condition a barangay must meet to be rated High on each need.', 'You will understand why a barangay is marked High, so that the rating can be explained and checked.')
            st.table(pd.DataFrame({
                "Indicator": list(dims.values()),
                "A barangay has High need when": [
                    "300 or more residents are poor", "100 or more residents are unemployed",
                    "Water access is below 73%", "Internet access is below 20%",
                    "The dataset rates health access as High need",
                    "The dataset rates school access as High need",
                    "Its listed disaster is rated High in the dataset legend"],
            }))

        st.markdown("#### 1. How common is each need?")
        share = (totals / len(df) * 100).sort_values()
        fig, ax = plt.subplots(figsize=(9, 3.6))
        bars = ax.barh(share.index, share.values, color="#1e40af")
        ax.bar_label(bars, labels=[f"{int(totals[i])} barangays ({share[i]:.0f}%)" for i in share.index],
                     padding=4, fontsize=8)
        ax.set_xlim(0, 125)
        ax.set_xlabel("Share of all barangays with High need (%)")
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar shows the number and percentage of all barangays that have a High need for one service.', 'You will learn which needs are the most widespread. The longest bar is the need that affects the most barangays, not necessarily the most severe one.')
        show(fig)

        st.markdown("#### 2. Where are the needs concentrated?")
        by_city = high.groupby(df["City"]).mean() * 100
        by_city = by_city.loc[by_city.mean(axis=1).sort_values(ascending=False).index, totals.index]
        by_city.index.name = "Municipality"
        about('This table shows, for each municipality, the percentage of its barangays rated High on each need. A longer bar means a larger percentage.', 'You will learn where each need is concentrated. For example, 60% means six of every ten barangays there have a High need, not 60% of its residents.')
        show_table(
            by_city.round(0).reset_index(), width="stretch", hide_index=True,
            column_config={c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=100)
                           for c in by_city.columns})
        st.caption("Percentage of each municipality's barangays with High need. Municipalities with the highest "
                   "overall need are listed first. Click a column name to sort.")

        st.markdown("#### 3. Typical values by priority level")
        dist_var = st.selectbox("Choose an indicator", list(NUM_LABELS), format_func=NUM_LABELS.get, key="dist_var")
        med = df.groupby("Priority_Level")[dist_var].median().reindex(PRIORITY_ORDER)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        bars = ax.bar(PRIORITY_ORDER, med.values, color=[PALETTE[p] for p in PRIORITY_ORDER])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set_ylabel(f"Median {NUM_LABELS[dist_var].lower()}")
        ax.margins(y=0.15)
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar is the median, or middle, value of your chosen indicator among the barangays of one priority level.', 'You will learn what a typical barangay in each level looks like. The median is used so that a few very large or small values do not distort the picture.')
        show(fig)
        st.caption("The median is the middle barangay in each group, so a few extreme values do not distort it.")

        st.markdown("#### 4. How does need level relate to priority?")
        cat = st.radio("Choose a need", list(dims), horizontal=True, format_func=dims.get, key="need_dim")
        ct = pd.crosstab(df[NEED_COLS[cat]], df["Priority_Level"]).reindex(
            index=["High", "Medium", "Low"], columns=PRIORITY_ORDER, fill_value=0).fillna(0).astype(int)
        pct = (ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100).fillna(0)
        pct.index = [f"{lvl} need (n={int(ct.loc[lvl].sum())})" for lvl in ct.index]
        fig, ax = plt.subplots(figsize=(9, 3))
        pct.iloc[::-1].plot(kind="barh", stacked=True, ax=ax, color=[PALETTE[p] for p in PRIORITY_ORDER])
        for container in ax.containers:
            ax.bar_label(container, labels=[f"{v:.0f}%" if v >= 7 else "" for v in container.datavalues],
                         label_type="center", color="white", fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of barangays (%)")
        ax.set_ylabel("")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar is one need level and adds up to 100%. The colors show how its barangays are divided among the three priority levels.', 'You will learn whether barangays with a High need also tend to be High Priority. Check the number n, because a percentage from few barangays is less reliable.')
        show(fig)

        st.markdown("#### 5. Disaster risk by type")
        haz = pd.crosstab([df["Hazard"], df["Hazard_Level"]], df["Priority_Level"]).reindex(
            columns=PRIORITY_ORDER, fill_value=0)
        haz["Total barangays"] = haz.sum(axis=1)
        haz = haz.reset_index().rename(columns={"Hazard": "Disaster", "Hazard_Level": "Risk level"})
        about('This table groups barangays by their listed disaster and shows its risk level and the number in each priority level.', 'You will learn which hazards affect the most barangays, which can guide disaster preparation.')
        show_table(haz.sort_values("Total barangays", ascending=False), width="stretch", hide_index=True)
        if "Hazard" in legend:
            with st.expander("Disaster risk legend from the dataset"):
                st.text(legend["Hazard"])

    elif need_view == "Municipality":
        town = st.selectbox("Municipality", sorted(df["City"].unique()), key="need_town")
        sub = df[df["City"] == town]
        share = pd.DataFrame({
            "This municipality": [(sub[NEED_COLS[k]] == "High").mean() * 100 for k in dims],
            "All barangays": [(df[NEED_COLS[k]] == "High").mean() * 100 for k in dims],
        }, index=list(dims.values())).sort_values("This municipality")

        t1, t2, t3 = st.columns(3)
        t1.metric("Barangays", len(sub))
        t2.metric("High Priority barangays", int((sub["Priority_Level"] == "High Priority").sum()))
        t3.metric("Most widespread need", share.index[-1])

        st.markdown(f"#### Share of barangays with High need: {town}")
        fig, ax = plt.subplots(figsize=(9, 4.2))
        share.plot(kind="barh", ax=ax, color=["#1e40af", "#cbd5e1"], width=0.75)
        ax.set_xlabel("Barangays with High need (%)")
        ax.set_xlim(0, 100)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        clean_axes(ax)
        plt.tight_layout()
        about('The dark bars show the share of High-need barangays in this municipality, and the grey bars show the share among all barangays.', 'You will learn which needs are unusually common here. A dark bar longer than its grey bar means the need is more widespread than overall.')
        show(fig)

        st.markdown("#### Need level of each barangay")
        table = sub.sort_values(["High_Need_Count", "Barangay"], ascending=[False, True])
        table = table[["Barangay", "Priority_Level", "High_Need_Count"] + [NEED_COLS[k] for k in dims]]
        table = table.rename(columns={"Priority_Level": "Priority", "High_Need_Count": "High needs",
                                      **{NEED_COLS[k]: v for k, v in dims.items()}})
        about('This table shows the High, Medium or Low rating of every barangay in the municipality on each need.', 'You will learn which barangays have several High needs at once. These are listed first and may benefit from combined programs.')
        show_table(table.style.map(color_level, subset=list(dims.values())), width="stretch", hide_index=True)

    else:
        s1, s2 = st.columns(2)
        with s1:
            town = st.selectbox("Municipality", sorted(df["City"].unique()), key="need_brgy_town")
        with s2:
            name = st.selectbox("Barangay", sorted(df.loc[df["City"] == town, "Barangay"]), key="need_brgy")
        rec = df[(df["City"] == town) & (df["Barangay"] == name)].iloc[0]

        b1, b2, b3 = st.columns(3)
        b1.metric("Priority level", rec["Priority_Level"])
        b2.metric("High needs", f"{int(rec['High_Need_Count'])} of {len(dims)}")
        b3.metric("Primary gap", dims[rec["Primary_Gap"]])

        current = {
            "Poverty": f"{rec['Poverty_Count']:.0f} poor residents",
            "Unemployment": f"{rec['Unemployment_Count']:.0f} unemployed residents",
            "Water": f"{rec['Water_Access']:.1f}% with access",
            "Internet": f"{rec['Internet_Access']:.1f}% with access",
            "Health": f"{rec['Health_Km']:.1f} km, {rec['Health_Min']:.0f} min",
            "School": f"{rec['School_Km']:.1f} km, {rec['School_Min']:.0f} min",
            "Hazard": str(rec["Hazard"]),
        }
        profile = pd.DataFrame([{
            "Indicator": label, "Current situation": current[k], "Need level": rec[NEED_COLS[k]],
            "Suggested action": GAP_ACTIONS[k] if rec[NEED_COLS[k]] == "High" else "",
        } for k, label in dims.items()])
        st.markdown(f"#### Need profile: {name}, {town}")
        about("This table shows the selected barangay's current figure, need level and suggested action for each need.", 'You will learn what this barangay lacks and what may help. A suggested action appears only where the need is High.')
        show_table(profile.style.map(color_level, subset=["Need level"]), width="stretch", hide_index=True)

        st.markdown(f"#### Needs in percentage: {name}, {town}")
        line = {"Barangay": name}
        for k, label in dims.items():
            value_col, _, higher_is_worse = GAP_SOURCES[k]
            better = df[value_col] < rec[value_col] if higher_is_worse else df[value_col] > rec[value_col]
            line[label] = round(float(better.mean() * 100))
        about('The percentages rank this barangay against all others. For example, 80% means it is worse off than 80% of barangays on that need.', 'You will learn its weak points relative to others. This is not the share of residents affected, and it can differ from the High, Medium or Low rating, which follows fixed rules.')
        st.dataframe(
            pd.DataFrame([line]), width="stretch", hide_index=True,
            column_config={label: st.column_config.ProgressColumn(label, format="%d%%", min_value=0, max_value=100)
                           for label in dims.values()})
        st.caption("A longer bar means a more serious need. For example, 80% means this barangay is worse off "
                   "than 80% of all barangays on that need.")

# ---------------------------- Health & school access ------------------------
with tabs[3]:
    guide(*('The distance and travel time from each barangay to the nearest health facility and high school.', 'Which communities have the most difficulty reaching these basic services.', 'Compare the charts, then use Rank by and the slider to list the farthest barangays.'))
    st.markdown("### Distance and Travel Time to Health Facilities and High Schools")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Avg km to BHS/RHU", f"{df['Health_Km'].mean():.1f}")
    a2.metric("Avg health travel (min)", f"{df['Health_Min'].mean():.0f}")
    a3.metric("High health need", int((df["Health_Need"] == "High").sum()))
    a4.metric("Avg km to high school", f"{df['School_Km'].mean():.1f}")
    a5.metric("High school need", int((df["School_Need"] == "High").sum()))

    cA, cB = st.columns(2)
    for holder, (km, mins, title) in zip(
            (cA, cB),
            (("Health_Km", "Health_Min", "Health facility (BHS/RHU)"), ("School_Km", "School_Min", "Nearest high school"))):
        with holder:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for p in PRIORITY_ORDER:
                sub = df[df["Priority_Level"] == p]
                ax.scatter(sub[km], sub[mins], s=22, alpha=0.7, color=PALETTE[p], label=p)
            ax.set_xlabel("Distance (km)")
            ax.set_ylabel("Travel time (min)")
            ax.set_title(title, fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            clean_axes(ax)
            plt.tight_layout()
            about(f'{title}: each dot is one barangay, placed by its distance and travel time and colored by priority level.', 'You will learn which barangays are hardest to reach. Dots near the top right are both far and slow, while a high dot with a short distance may point to poor roads or transport.')
            show(fig)

    cC, cD = st.columns(2)
    for holder, (col, title, color) in zip(
            (cC, cD), (("Health_Km", "Average km to health facility", "#0e7490"),
                       ("School_Km", "Average km to nearest high school", "#7c3aed"))):
        with holder:
            avg = df.groupby("City")[col].mean().sort_values()
            fig, ax = plt.subplots(figsize=(6.5, 4))
            avg.plot(kind="barh", ax=ax, color=color)
            ax.set_xlabel(title)
            ax.set_ylabel("")
            clean_axes(ax)
            plt.tight_layout()
            about(f'{title}: each bar is the average distance for the barangays of one municipality.', 'You will learn where residents travel farthest for this service. Because this is an average, some barangays may be much farther than the bar shows.')
            show(fig)

    st.markdown("#### Hardest-to-reach barangays")
    which = st.radio("Rank by:", ["Health facility", "High school"], horizontal=True, key="access_rank")
    km_col, min_col, need_col = (("Health_Km", "Health_Min", "Health_Need") if which == "Health facility"
                                 else ("School_Km", "School_Min", "School_Need"))
    top_n = st.slider("Barangays to list", 5, 50, 15, key="access_n")
    far = df.sort_values([km_col, min_col], ascending=False).head(top_n)[
        ["City", "Barangay", km_col, min_col, need_col, "Priority_Level"]].rename(columns={
            "City": "Municipality", km_col: "Distance (km)", min_col: "Travel time (min)",
            need_col: "Need level", "Priority_Level": "Actual Priority"})
    about('This table lists the barangays farthest from the service you selected, with their travel time, need level and priority.', 'You will learn which communities should be checked first when planning new facilities or transport.')
    show_table(far, width="stretch", hide_index=True)
    st.caption("A distance of 0 km means the dataset records a facility at (or inside) the barangay.")

# ---------------------------- Road network ----------------------------------
with tabs[4]:
    guide(*('The recorded roads with their length, condition and surface type.', 'Which areas have roads that need repair or are still unpaved, which affects access to services and markets.', 'Filter by municipality or road level, or search a road name.'))
    st.markdown("### Road Inventory and Condition")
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
            about('Each stacked bar shows the kilometres of Good, Fair, Poor and Bad road in one municipality.', 'You will learn where repair is most needed. The orange and red parts are Poor and Bad roads, and a longer network naturally has a taller bar.')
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
            about('Each stacked bar shows the kilometres of concrete, gravel and earth road in one municipality.', 'You will learn where unpaved roads are concentrated. Gravel and earth roads are more likely to be difficult to use in heavy rain.')
            show(fig)

        st.markdown("#### By municipality")
        table = rm[["Municipality", "Roads", "Total_km", "Road_Poor_Bad_Pct", "Road_Unpaved_Pct", "Road_Level"]].copy()
        table.columns = ["Municipality", "Roads", "Total km", "Poor/Bad (% of rated km)",
                         "Unpaved (% of surfaced km)", "Road level"]
        table = table.sort_values("Poor/Bad (% of rated km)", ascending=False, na_position="last")
        about('This table summarizes the number, length, condition and surface of roads in each municipality.', 'You will learn which road networks are in the poorest state. A higher Poor/Bad or Unpaved percentage means a larger share needs improvement.')
        show_table(table, width="stretch", hide_index=True)

        st.markdown("#### By road name")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            road_city = st.selectbox("Municipality", ["All"] + sorted(road_detail["Municipality"].unique()), key="road_city")
        with r2:
            road_lvl = st.selectbox("Road level", ["All", "High", "Medium", "Low", "Not rated"], key="road_lvl")
        with r3:
            only_linked = st.checkbox("Only roads matched to a barangay", value=False, key="road_linked")
        with r4:
            road_search = st.text_input("Search road name", key="road_search")

        rv = road_detail.copy()
        if road_city != "All":
            rv = rv[rv["Municipality"] == road_city]
        if road_lvl != "All":
            rv = rv[rv["Road_Level"] == road_lvl]
        if only_linked:
            rv = rv[rv["Linked_Barangays"] != ""]
        if road_search:
            rv = rv[rv["Road_Name"].str.contains(road_search, case=False, na=False, regex=False)]
        rv = rv.assign(Rated_km=rv[["Good", "Fair", "Poor", "Bad"]].sum(axis=1))
        rv["Poor/Bad (%)"] = np.where(
            rv["Rated_km"] > 0, ((rv["Poor"] + rv["Bad"]) / rv["Rated_km"].replace(0, np.nan) * 100).round(1), np.nan)
        rv = rv[["Municipality", "Road_Name", "Year", "Linked_Barangays", "Total_km", "Good", "Fair", "Poor", "Bad",
                 "Concrete", "Gravel", "Earth", "Paved", "Unpaved", "Poor/Bad (%)", "Road_Level"]].rename(columns={
            "Road_Name": "Road name", "Linked_Barangays": "Barangay in road name", "Total_km": "Total km",
            "Road_Level": "Road level"})
        about('This table lists each recorded road with its length, condition, surface and any barangay named in it.', 'You will find the details of a specific road. Use the filters above to narrow the list.')
        show_table(rv.sort_values(["Municipality", "Road name"]), width="stretch", hide_index=True)
        st.download_button("Download road table as CSV", data=rv.to_csv(index=False).encode("utf-8"),
                           file_name="road_table.csv", mime="text/csv")

        missing = sorted(set(df["City"]) - set(rm["Municipality"]))
        st.write(
            "A road is linked to a barangay when its name contains that barangay's name inside the same municipality "
            "(for example *Aguinaldo - Odiong Rd.* is linked to both Aguinaldo and Odiong). Roads whose names do "
            "not carry a barangay name stay at municipality level, so the municipal average is used for those "
            "barangays. "
            + (f"No road records exist for: {', '.join(missing)}. " if missing else "")
            + "Roads with level 'Not rated' have no condition or surface kilometres recorded."
        )

# ---------------------------- Model evaluation ------------------------------
with tabs[5]:
    guide(*('The results of four classification models, which are computer methods that learn from the data to assign a priority class.', 'How often each model is correct and what mistakes it makes, so that you can judge how far to trust its predictions.', 'Use Predict to choose two or three classes and Based on to choose the testing method.'))
    st.markdown("### Model Evaluation")
    target = st.radio("Predict:", ["High vs Not High Priority", "Three levels (Low, Medium, High)"],
                      horizontal=True, key="eval_target")
    two = target.startswith("High")
    labels = ["Not High", "High"] if two else ["Low", "Medium", "High"]
    ev = run_models(X, (y == PRIORITY_CODE["High Priority"]).astype(int), k_features) if two else out
    ev_results = ev["results"]
    if two:
        st.caption("Low and Medium are combined as Not High. The other tabs still use all three levels.")
    basis_eval = st.radio("Based on:", ["Test split", "Cross-validation (all barangays)"],
                          horizontal=True, key="eval_basis")
    is_test = basis_eval == "Test split"
    matrices = ev["cms"] if is_test else ev["cms_cv"]
    curves = ev["rocs"] if is_test else ev["rocs_cv"]
    st.caption(f"{ev['n_train']} barangays for training, {ev['n_test']} held out for testing. "
               "Precision, recall, F1 and AUC are macro averages, so every class counts equally.")

    cols = (["Test Accuracy", "Precision", "Recall", "F1"] if is_test
            else ["CV Accuracy (all)", "CV Precision", "CV Recall", "CV F1 (all)"])
    scores = ev_results[cols].copy()
    scores.columns = ["Accuracy", "Precision", "Recall", "F1-Score"]

    # ---- best score per metric
    st.markdown("#### Performance Metrics")
    for holder, metric in zip(st.columns(4), scores.columns):
        best = scores[metric].max()
        winners = ", ".join(scores.index[np.isclose(scores[metric], best)])
        holder.markdown(
            f'<div class="metric-card"><div class="label">{metric}</div>'
            f'<div class="value">{best:.2%}</div><div class="best">Best: {winners}</div></div>',
            unsafe_allow_html=True)

    # ---- comparison table
    st.markdown("#### Detailed Algorithm Comparison")
    table = scores.copy()
    table["ROC-AUC"] = [curves[m][2] for m in table.index]
    table["Train Accuracy"] = ev_results["Train Accuracy"]
    about('This table compares the four models on each score. A higher value is better, and the best in each column is highlighted.', 'Accuracy is the share of correct answers, precision is how often a predicted class is right, and recall is how many actual cases are found. F1 balances precision and recall.')
    show_table(table.style.format("{:.4f}").highlight_max(axis=0, props="background-color: #dbeafe; color: #0f172a;"),
               width="stretch")

    st.info(f"Reference point: always predicting the most common class would be right "
            f"{ev['baseline']:.1%} of the time. Models close to that are learning little.")
    gap = ev_results["Train Accuracy"] - ev_results["Test Accuracy"]
    overfit = gap[gap > 0.15]
    if not overfit.empty:
        st.caption("Large train-vs-test gap (possible overfitting): " + ", ".join(overfit.index))

    # ---- ROC curves
    st.markdown("#### ROC-AUC Curves")
    _, mid, _ = st.columns([1, 4, 1])
    with mid:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for name, (fpr, tpr, score) in curves.items():
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {score:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12)
        ax.legend(loc="lower right", fontsize=9)
        clean_axes(ax)
        plt.tight_layout()
        about('These curves show how well each model separates the classes as the decision cut-off changes. Three-level results are an average of the classes.', 'A curve nearer the top left corner is better. An AUC of 1 is perfect, while 0.5, the dashed line, is no better than guessing.')
        show(fig)

    # ---- confusion matrices
    st.markdown("#### Confusion Matrices")
    st.caption("Rows are actual levels, columns are predicted levels. The diagonal boxes are correct. "
               "Darker means a larger share of that row.")
    summary_rows = []
    about('Each grid compares the actual class, in the rows, with the class the model predicted, in the columns.', 'You will learn which mistakes each model makes. The diagonal boxes are correct answers, and every other box is a wrong one.')
    grid = st.columns(2) + st.columns(2)
    for holder, (name, cm) in zip(grid, matrices.items()):
        pct = cm / cm.sum(axis=1, keepdims=True)
        summary_rows.append({"Model": name, "Correct predictions": f"{np.trace(cm)} of {cm.sum()}",
                             **{f"{lvl} found": f"{cm[i, i]} of {cm[i].sum()} ({pct[i, i]:.0%})"
                                for i, lvl in reversed(list(enumerate(labels)))}})
        with holder:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(name, fontsize=12, fontweight="bold")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center",
                            color="white" if pct[i, j] > 0.5 else "black")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    about('This table counts how many barangays of each actual class every model identified correctly.', 'You will learn whether a model misses a particular class, which an overall accuracy score can hide.')
    show_table(pd.DataFrame(summary_rows), "**Summary by priority level**", width="stretch", hide_index=True)

    st.markdown("#### Why These Four Algorithms?")
    st.info(
        "**Decision Tree** gives rules that are easy to follow and explain. **Random Forest** combines many trees, "
        "which usually makes it more stable and shows which indicators matter. **Gaussian Naive Bayes** is a fast, "
        "simple probability baseline that can work on small datasets. **Support Vector Machine** can draw curved "
        "boundaries between classes."
    )

# ---------------------------- Feature importance ----------------------------
with tabs[6]:
    guide(*('The indicators that the models use to predict the three priority levels.', 'Which indicators are most closely related to priority. This helps explain the predictions but does not prove cause.', 'Move Retained features (k) in the sidebar.'))
    st.markdown("### Feature Importance Analysis")
    mi_sorted = mi_all.sort_values(ascending=False)
    mi_plot = mi_sorted.head(k_features).sort_values()
    mi_plot.index = [FRIENDLY[i] for i in mi_plot.index]

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        mi_plot.plot(kind="barh", ax=ax, color="#0e7490")
        ax.set_xlabel("Mutual Information Score")
        ax.set_title("Top features by mutual information", fontsize=10)
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar shows how much information an indicator carries about the three priority levels.', 'You will learn which indicators are most related to priority. A longer bar means a stronger relationship, but it does not prove cause.')
        show(fig)
    with c2:
        rf_plot = rf_importance.sort_values()
        rf_plot.index = [FRIENDLY[i] for i in rf_plot.index]
        fig, ax = plt.subplots(figsize=(6, 4.2))
        rf_plot.plot(kind="barh", ax=ax, color="#7c3aed")
        ax.set_xlabel("Random Forest Importance")
        ax.set_title("Random Forest on the retained features", fontsize=10)
        clean_axes(ax)
        plt.tight_layout()
        about('Each bar shows how much the Random Forest relied on an indicator when making its decisions.', 'You will learn what drives this model. The values are relative to one another and may differ from the chart beside it, which measures importance in another way.')
        show(fig)

    top3 = [FRIENDLY[i] for i in mi_sorted.head(3).index]
    rf_top = FRIENDLY[rf_importance.idxmax()]
    st.write(
        f"The mutual information filter ranks **{', '.join(top3)}** as the three strongest predictors of priority "
        f"level. The Random Forest relies most on **{rf_top}** among the {len(selected_features)} retained features."
    )
    st.caption("Mutual information scores near zero mean a feature carries little information about the priority label.")

# ---------------------------- Registry --------------------------------------
with tabs[7]:
    guide(*('A searchable list of barangays with their actual and predicted priority, indicators and connected roads.', 'The full picture of any barangay or group of barangays, which you can also download.', 'Filter or search, then download the list as CSV.'))
    st.markdown("### Barangay Priority Registry")
    reg_cols = ["City", "Barangay", "Priority_Level", "Predicted_Priority", "Population", "Households",
                "Poverty_Count", "Unemployment_Count", "Water_Access", "Internet_Access",
                "Health_Km", "Health_Min", "Health_Need", "School_Km", "School_Min", "School_Need",
                "Hazard", "Hazard_Level", "High_Needs", "Primary_Gap"]
    registry = df[reg_cols].rename(columns={
        "City": "Municipality", "Priority_Level": "Actual Priority",
        "Predicted_Priority": "Predicted Priority (cross-validated)",
        "Poverty_Count": "Poor Residents", "Unemployment_Count": "Unemployed Residents",
        "Water_Access": "Water Access (%)", "Internet_Access": "Internet Access (%)",
        "Health_Km": "Health km", "Health_Min": "Health min", "Health_Need": "Health Need",
        "School_Km": "School km", "School_Min": "School min", "School_Need": "School Need",
        "Hazard": "Disaster", "Hazard_Level": "Hazard Level",
        "High_Needs": "High Needs", "Primary_Gap": "Primary Gap",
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
    about('This table lists each barangay with its actual and predicted priority, main figures, High needs and primary gap.', "You will learn how the model's estimate compares with the recorded priority. Where they differ, the barangay is worth reviewing.")
    show_table(view, width="stretch", hide_index=True)
    st.download_button("Download registry as CSV", data=view.to_csv(index=False).encode("utf-8"),
                       file_name="barangay_priority_registry.csv", mime="text/csv")
    st.write(f"Showing {len(view)} barangays, of which {int((view['Actual Priority'] == 'High Priority').sum())} "
             f"are High Priority. Predictions ({pred_model}) come from 5-fold cross-validation, so each barangay "
             f"was predicted by a model that did not train on it.")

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

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            only_named = st.checkbox("Only roads named after a barangay", value=False, key="reg_road_linked")
        with rc2:
            reg_lvl = st.selectbox("Road level", ["All", "High", "Medium", "Low", "Not rated"], key="reg_road_lvl")
        with rc3:
            reg_road_search = st.text_input("Search road name", key="reg_road_search")
        if only_named:
            rd = rd[rd["Linked_Barangays"] != ""]
        if reg_lvl != "All":
            rd = rd[rd["Road_Level"] == reg_lvl]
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
            m4.metric("Unpaved (% of surfaced km)", "n/a" if pd.isna(unp) else f"{unp:.1f}%")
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
            about('This chart shows the road condition in kilometres for your current filters, with up to 15 bars.', 'You will learn which places or roads in the filtered list have the most Poor and Bad road and may need repair.')
            show(fig)

            rd["Rated_km"] = rd[["Good", "Fair", "Poor", "Bad"]].sum(axis=1)
            rd["Surface_km"] = rd[["Concrete", "Gravel", "Earth"]].sum(axis=1)
            rd["Poor/Bad (%)"] = np.where(rd["Rated_km"] > 0,
                                          (rd["Poor"] + rd["Bad"]) / rd["Rated_km"].replace(0, np.nan) * 100, np.nan)
            rd["Unpaved (%)"] = np.where(rd["Surface_km"] > 0,
                                         (rd["Gravel"] + rd["Earth"]) / rd["Surface_km"].replace(0, np.nan) * 100, np.nan)
            road_view = rd[["Municipality", "Road_Name", "Barangay (priority)", "Total_km", "Good", "Fair", "Poor",
                            "Bad", "Concrete", "Gravel", "Earth", "Poor/Bad (%)", "Unpaved (%)", "Road_Level"]].rename(
                columns={"Road_Name": "Road name", "Total_km": "Total km", "Road_Level": "Road level"})
            road_view[["Poor/Bad (%)", "Unpaved (%)"]] = road_view[["Poor/Bad (%)", "Unpaved (%)"]].round(1)
            about('This table lists the roads matching your filters, with their length, condition and surface.', 'You will learn which roads are connected to the listed barangays. Roads without a barangay name are marked as municipal level.')
            show_table(road_view.sort_values(["Municipality", "Road name"]), width="stretch", hide_index=True)
            st.download_button("Download road data as CSV", data=road_view.to_csv(index=False).encode("utf-8"),
                               file_name="registry_road_data.csv", mime="text/csv")

# ---------------------------- Policy recommendations ------------------------
with tabs[8]:
    guide(*('The main problems of High Priority barangays and a suggested response to each.', 'What kind of support is needed and where. The suggestions guide planning and are not final decisions.', 'Switch between actual and predicted priority.'))
    st.markdown("### Policy Recommendations & Gap Analysis")
    basis = st.radio("High Priority barangays are taken from:", ["Actual priority (dataset)", "Predicted priority (model)"],
                     horizontal=True, key="policy_basis")
    basis_col = "Priority_Level" if basis.startswith("Actual") else "Predicted_Priority"
    hp = df[df[basis_col] == "High Priority"].copy()
    if hp.empty:
        st.write("No barangays are High Priority under the selected settings.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            gap_city = hp.groupby(["City", "Primary_Gap"]).size().reset_index(name="Barangays")
            gap_city = gap_city.sort_values(["Barangays", "City"], ascending=[False, True])
            gap_city = gap_city.rename(columns={"City": "Municipality", "Primary_Gap": "Primary Gap"})
            about('This table counts the High Priority barangays in each municipality by their most serious problem.', 'You will learn where the same problem is clustered, which can support one shared program for several barangays.')
            show_table(gap_city, width="stretch", hide_index=True)
        with c2:
            top_gaps = hp["Primary_Gap"].value_counts()
            fig, ax = plt.subplots(figsize=(6, 3.4))
            top_gaps.sort_values().plot(kind="barh", ax=ax, color="#dc2626")
            ax.set_xlabel("Number of barangays")
            clean_axes(ax)
            plt.tight_layout()
            about('Each bar counts the High Priority barangays that have a particular problem as their most serious one.', 'You will learn which problem is most often the main concern. The longest bar points to the support that may reach the most barangays.')
            show(fig)

        top_gap, top_n = top_gaps.index[0], int(top_gaps.iloc[0])
        st.markdown("#### Automated Recommendations")
        st.write(f"Across the {len(hp)} High Priority barangays, **{top_gap.lower()}** is the most frequent "
                 f"primary gap, affecting {top_n} barangays. Suggested response: {GAP_ACTIONS[top_gap]}")
        worst = gap_city.iloc[0]
        st.write(f"**{worst['Municipality']}** has the largest cluster of High Priority barangays sharing one gap "
                 f"({worst['Barangays']} barangays, **{worst['Primary Gap'].lower()}**).")

        by_city = hp.groupby("City").size().sort_values(ascending=False)
        st.write("High Priority barangays per municipality: " + ", ".join(f"{c} ({n})" for c, n in by_city.items()) + ".")

        multi = hp[hp["High_Need_Count"] >= 4].sort_values("High_Need_Count", ascending=False)
        if not multi.empty:
            st.write("High Priority barangays with four or more High-need dimensions: "
                     + ", ".join(f"{r.Barangay} ({r.City}, {int(r.High_Need_Count)})" for r in multi.itertuples()) + ".")

        bad_roads = hp[(hp["Road_Source"] == "Barangay roads (by road name)") & (hp["Road_Poor_Bad_Pct"] >= 50)]
        if not bad_roads.empty:
            st.write("High Priority barangays whose own roads are mostly poor or bad (road repair is also advised): "
                     + ", ".join(f"{r.Barangay} ({r.City}, {r.Road_Poor_Bad_Pct:.0f}%)" for r in bad_roads.itertuples()) + ".")

        with st.expander("What each gap means and the suggested response"):
            about('This table explains each type of gap and the response suggested for it.', 'You will learn what action is proposed for each problem. These are planning guides that local officials should still validate.')
            st.table(pd.DataFrame({"Gap": list(GAP_ACTIONS), "Suggested response": list(GAP_ACTIONS.values())}))
            st.caption("Primary gap = the dimension with the highest rubric need level; ties are broken by how the "
                       "barangay ranks against all others on that indicator.")

        detail = hp[["City", "Barangay", "Primary_Gap", "High_Needs", "Poverty_Count", "Unemployment_Count",
                     "Water_Access", "Internet_Access", "Health_Km", "School_Km", "Hazard"]].rename(columns={
            "City": "Municipality", "Primary_Gap": "Primary Gap", "High_Needs": "High Needs",
            "Poverty_Count": "Poor Residents", "Unemployment_Count": "Unemployed Residents",
            "Water_Access": "Water Access (%)", "Internet_Access": "Internet Access (%)",
            "Health_Km": "Health km", "School_Km": "School km", "Hazard": "Disaster"})
        detail["Suggested Response"] = detail["Primary Gap"].map(GAP_ACTIONS)
        about('This table lists each High Priority barangay with its main gap, High needs, key figures and suggested response.', 'You will learn what action may suit each barangay and the figures that support it.')
        show_table(detail, width="stretch", hide_index=True)
        st.download_button("Download recommendations as CSV", data=detail.to_csv(index=False).encode("utf-8"),
                           file_name="barangay_policy_recommendations.csv", mime="text/csv")

# ---------------------------- Data & preparation ----------------------------
with tabs[9]:
    guide(*('How the dataset was cleaned, what problems were found in it and what the cleaned tables contain.', 'How reliable the data is and which records should be verified before making decisions.', 'Read the log and flags, or download the tables.'))
    st.markdown("### Data Preparation Log")
    log_df = pd.DataFrame(log, columns=["Step", "Rows affected"])
    log_df["Rows affected"] = log_df["Rows affected"].astype(str)
    about('This table records each step used to clean the data and how many records it affected.', 'You will learn how the original file was prepared, so that the results can be traced and repeated.')
    show_table(log_df, width="stretch", hide_index=True)

    st.markdown("### Data Quality Flags")
    if flags:
        about('This table lists possible problems found in the data and the records involved.', 'You will learn which values should be verified with the source before they are used for decisions.')
        show_table(pd.DataFrame(flags, columns=["Check", "Count", "Details"]).astype({"Count": str}),
                     width="stretch", hide_index=True)
    else:
        st.write("No issues flagged.")

    if legend:
        with st.expander("Rubric text printed in the dataset"):
            names = {"Poverty_Count": "Poverty", "Unemployment_Count": "Unemployment", "Water_Access": "Water access",
                     "Internet_Access": "Internet access", "Hazard": "Disaster risk", "Priority_Level": "Priority level"}
            for key, txt in legend.items():
                st.markdown(f"**{names.get(key, key)}**")
                st.text(txt)

    st.markdown("### Complete Cleaned Barangay Table")
    about('This table is the barangay data after cleaning, including the columns the dashboard calculated.', 'You will see the exact values behind the charts and results, and you can download them for checking.')
    show_table(df, width="stretch", hide_index=True)
    st.download_button("Download cleaned barangay table as CSV", data=df.to_csv(index=False).encode("utf-8"),
                       file_name="barangays_cleaned.csv", mime="text/csv")
    if has_roads:
        st.markdown("### Complete Road Table")
        about('This table is the road data after cleaning.', 'You will see the exact road records behind the road charts, and you can download them for checking.')
        show_table(road_detail, width="stretch", hide_index=True)
        st.download_button("Download road table as CSV", data=road_detail.to_csv(index=False).encode("utf-8"),
                           file_name="roads_cleaned.csv", mime="text/csv", key="dl_roads_full")

    st.write(
        "Columns are located by their header text, so the barangay table and the road table are read correctly even "
        "if columns are added or moved. Poverty and unemployment are stored as counts of residents, matching the "
        "dataset rubric, and are also shown as a percentage of population. Health and school levels are need levels "
        "where High means hardest to reach. Disaster names are converted to High / Medium / Low with the legend. "
        "Roads are matched to barangays by the barangay name inside the Road Name."
    )
