import os
import re
import io
import json
import difflib
import unicodedata
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:  # shown as a friendly message where the map is drawn
    go = None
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
#   columns A-Q  : one row per barangay
#   columns S-AF : one row per road (has a Road Name; Municipality is the only location)
BRGY_COLS = [
    "Region", "Province", "City", "Barangay", "PSGC_Code", "Latitude", "Longitude",
    "Households", "Population", "Poverty_Count", "Unemployment_Count",
    "Water_Access", "Internet_Access", "Health_Need", "School_Need", "Hazard", "Priority_Level",
]
ROAD_COLS = [
    "Municipality", "Road_Name", "Year", "Total_km", "Fair", "Good", "Poor", "Bad",
    "Concrete", "Gravel", "Earth", "Paved", "Unpaved", "Road_Priority",
]
OPTIONAL_COLS = {"Region", "Province", "PSGC_Code", "Hazard"}
HEADER_ALIASES = {   # internal name -> accepted header texts (lower case)
    "Region": ["region name", "region"], "Province": ["province name", "province"],
    "City": ["city name", "city", "municipality name"], "Barangay": ["barangay name", "barangay"],
    "PSGC_Code": ["psgc_code", "psgc code"], "Latitude": ["latitude"], "Longitude": ["longitude"],
    "Households": ["# of total households", "households"], "Population": ["popolation", "population"],
    "Poverty_Count": ["poverty_rate", "poverty_count"], "Unemployment_Count": ["unemployment_count"],
    "Water_Access": ["access_to_water (%)", "access to water (%)"],
    "Internet_Access": ["internet_access (%)", "internet access (%)"],
    "Health_Need": ["health_facility_access"], "School_Need": ["school_access"],
    "Hazard": ["disaster_risk_level"], "Priority_Level": ["priority_level"],
}

# Disaster_Risk_Level holds disaster NAMES. Each name is converted to High / Medium / Low
# using the legend printed in the dataset (row under the headers).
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
PALETTE = {"High Priority": "#b91c1c", "Medium Priority": "#f97316", "Low Priority": "#16a34a"}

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


def safe_mode(series, default):
    """Most common value, or `default` when the column has no values at all."""
    m = series.dropna().mode()
    return m.iloc[0] if len(m) else default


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


# ----------------------------------------------------------------------------
# Road geometry (OpenStreetMap) for the road map
# ----------------------------------------------------------------------------
# The workbook lists road NAMES but no coordinates, so the line of each road is looked up in
# OpenStreetMap (Overpass API) once per municipality and saved to ROAD_GEOM_FILE. After the first
# download the map works offline.
ROAD_GEOM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "road_geometry_cache.json")
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
BBOX_PAD = 0.05          # degrees (~5.5 km) added around a municipality's barangays
MAX_ROAD_DIST = 0.08     # degrees (~9 km): a matched road must lie this close to one of the municipality's barangays

ROAD_LEVELS = ["High", "Medium", "Low", "Not rated"]
ROAD_RGB = {"High": [220, 38, 38], "Medium": [249, 115, 22], "Low": [22, 163, 74], "Not rated": [148, 163, 184]}
ROAD_HEX = {"High": "#dc2626", "Medium": "#f97316", "Low": "#16a34a", "Not rated": "#94a3b8"}

_TYPE_WORDS = {
    "rd": "road", "road": "road", "st": "street", "str": "street", "street": "street",
    "ave": "avenue", "av": "avenue", "avenue": "avenue", "blvd": "boulevard", "boulevard": "boulevard",
    "hwy": "highway", "highway": "highway", "dr": "drive", "drive": "drive",
}
_DROP_WORDS = {"brgy", "barangay", "the", "of"}


def road_name_parts(name):
    """-> (frozenset of core words, frozenset of road types) e.g. 'Aguinaldo - Odiong Rd.' -> ({aguinaldo, odiong}, {road})."""
    if not isinstance(name, str):
        return frozenset(), frozenset()
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\(.*?\)", " ", text)
    core, types = set(), set()
    for tok in re.findall(r"[a-z0-9]+", text):
        if tok in _TYPE_WORDS:
            types.add(_TYPE_WORDS[tok])
        elif tok not in _DROP_WORDS:
            core.add(tok)
    return frozenset(core), frozenset(types)


def _types_ok(a, b):
    return not a or not b or bool(a & b)   # 'Aguinaldo Ave.' must not match 'Aguinaldo Street'


def match_road_to_ways(road_name, index):
    """Find OSM ways for one dataset road. index = {core_set: [(types, [paths])]}. -> (paths, how)."""
    core, types = road_name_parts(road_name)
    if not core:
        return [], ""

    def collect(keys):
        out = []
        for k in keys:
            for t, paths in index[k]:
                if _types_ok(types, t):
                    out.extend(paths)
        return out

    paths = collect([core] if core in index else [])
    if paths:
        return paths, "name match"
    if len(core) >= 2:      # partial: all words of one name appear in the other (needs 2+ words)
        keys = [k for k in index if len(k) >= 2 and (core <= k or k <= core)]
        paths = collect(keys)
        if paths:
            return paths, "partial name match"
    lookup = {" ".join(sorted(k)): k for k in index}
    close = difflib.get_close_matches(" ".join(sorted(core)), list(lookup), n=2, cutoff=0.9)
    paths = collect([lookup[c] for c in close])
    if paths:
        return paths, "similar name"
    return [], ""


def fetch_osm_ways(bbox):
    """All named highways inside bbox (south, west, north, east) -> list of {'n': name, 'g': [[lon, lat], ...]}."""
    import requests
    s, w, n, e = bbox
    query = f'[out:json][timeout:120];way["highway"]["name"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});out geom tags;'
    last_err = None
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, timeout=(10, 150),
                                 headers={"User-Agent": "barangay-priority-dashboard/1.0"})
            if resp.status_code != 200:
                last_err = f"{url} answered HTTP {resp.status_code}"
                continue
            elements = resp.json().get("elements", [])
        except Exception as exc:  # network down, timeout, bad JSON ...
            last_err = f"{url}: {exc}"
            continue
        ways = []
        for el in elements:
            geom = el.get("geometry")
            tags = el.get("tags", {})
            if el.get("type") != "way" or not geom or len(geom) < 2:
                continue
            path = [[round(p["lon"], 5), round(p["lat"], 5)] for p in geom]
            names = {tags.get("name", "")}
            for extra in ("alt_name", "old_name", "name:en"):
                names.update(x.strip() for x in tags.get(extra, "").split(";"))
            for nm in names:
                if nm:
                    ways.append({"n": nm, "g": path})
        return ways
    raise RuntimeError(last_err or "no Overpass server could be reached")


@st.cache_resource
def geometry_store():
    """In-memory copy of the geometry cache file: {'rev': int, 'munis': {municipality: [ways]}}."""
    store = {"rev": 0, "munis": {}}
    try:
        with open(ROAD_GEOM_FILE, "r", encoding="utf-8") as fh:
            store["munis"] = json.load(fh).get("munis", {})
    except (OSError, ValueError):
        pass
    return store


def save_geometry_store(store):
    try:
        with open(ROAD_GEOM_FILE, "w", encoding="utf-8") as fh:
            json.dump({"munis": store["munis"]}, fh, separators=(",", ":"))
    except OSError:
        pass  # read-only hosting: the download stays in memory for this server session


def municipality_bbox(frame, city):
    sub = frame[frame["City"] == city].dropna(subset=["Latitude", "Longitude"])
    if sub.empty:
        return None
    return (sub["Latitude"].min() - BBOX_PAD, sub["Longitude"].min() - BBOX_PAD,
            sub["Latitude"].max() + BBOX_PAD, sub["Longitude"].max() + BBOX_PAD)


@st.cache_data(show_spinner=False)
def build_road_lines(rev, roads, brgys):
    """Attach OSM geometry to every road. -> (segments table, per-road status table).

    rev only exists so the cache refreshes after new geometry is downloaded.
    """
    store = geometry_store()
    segments, status = [], []
    for city, group in roads.groupby("Municipality"):
        ways = store["munis"].get(city)
        bx = brgys[brgys["City"] == city].dropna(subset=["Latitude", "Longitude"])
        pts = bx[["Latitude", "Longitude"]].to_numpy()
        index = {}
        for w in ways or []:
            core, types = road_name_parts(w["n"])
            if core:
                index.setdefault(core, []).append((types, [w["g"]]))
        for _, road in group.iterrows():
            paths, how = ([], "")
            if ways:
                paths, how = match_road_to_ways(road["Road_Name"], index)
            if paths and len(pts):
                near = []
                for g in paths:
                    arr = np.asarray(g)
                    lat_c, lon_c = arr[:, 1].mean(), arr[:, 0].mean()
                    if np.sqrt(((pts[:, 0] - lat_c) ** 2 + (pts[:, 1] - lon_c) ** 2)).min() <= MAX_ROAD_DIST:
                        near.append(g)
                paths = near
                if not paths:
                    how = ""
            kind = "OpenStreetMap line"
            if not paths:
                # fallback: a road named after 2+ barangays is drawn as a straight line between them
                linked = [b.strip() for b in str(road.get("Linked_Barangays", "")).split(",") if b.strip()]
                coords = bx[bx["Barangay"].isin(linked)][["Longitude", "Latitude"]].to_numpy().tolist()
                if len(coords) >= 2:
                    paths, how, kind = [coords], "straight line between named barangays", "Approximate line"
            status.append({
                "Municipality": city, "Road name": road["Road_Name"], "Road priority": road["Road_Priority"],
                "Total km": road["Total_km"],
                "Placed on map": "yes" if paths else "no",
                "Method": how if paths else ("no geometry downloaded" if not ways else "name not found in OpenStreetMap"),
            })
            for g in paths:
                segments.append({
                    "Municipality": city, "Road_Name": road["Road_Name"], "Road_Priority": road["Road_Priority"],
                    "Total_km": float(road["Total_km"]), "Line": kind, "path": g,
                    "color": ROAD_RGB.get(road["Road_Priority"], ROAD_RGB["Not rated"]),
                })
    return pd.DataFrame(segments), pd.DataFrame(status)


def ensure_road_geometry(roads, brgys):
    """Download missing municipalities from OpenStreetMap (once), with progress. Returns the store."""
    store = geometry_store()
    todo = [c for c in sorted(roads["Municipality"].unique()) if c not in store["munis"]]
    if not todo or st.session_state.get("geom_failed"):
        return store
    bar = st.progress(0.0, text="Downloading road lines from OpenStreetMap (first time only)...")
    failed = {}
    for i, city in enumerate(todo):
        bar.progress(i / len(todo), text=f"Downloading roads of {city} ({i + 1}/{len(todo)})...")
        bbox = municipality_bbox(brgys, city)
        if bbox is None:
            continue
        try:
            store["munis"][city] = fetch_osm_ways(bbox)
            store["rev"] += 1
            save_geometry_store(store)
        except Exception as exc:
            failed[city] = str(exc)
    bar.empty()
    if failed:
        st.session_state["geom_failed"] = failed
    return store


def priority_view_state(frame, city):
    """(lat, lon, zoom) that fits the barangays of the chosen municipality, or the whole province."""
    sub = frame if city == "All municipalities" else frame[frame["City"] == city]
    sub = sub.dropna(subset=["Latitude", "Longitude"])
    if sub.empty:
        return 8.5, 125.8, 8.0
    span = max(sub["Latitude"].max() - sub["Latitude"].min(), sub["Longitude"].max() - sub["Longitude"].min(), 0.02)
    zoom = float(np.clip(np.log2(394 / span), 6, 13))    # Plotly map zoom (512 px tiles)
    return float(sub["Latitude"].mean()), float(sub["Longitude"].mean()), round(zoom, 1)


def base_map(lat, lon, zoom):
    """Plotly map figure on free OpenStreetMap-style tiles (no token needed). Works on old and new Plotly."""
    fig = go.Figure()
    layout = dict(style="carto-positron", center=dict(lat=lat, lon=lon), zoom=zoom)
    fig.update_layout(
        **({"map": layout} if hasattr(go, "Scattermap") else {"mapbox": layout}),
        margin=dict(l=0, r=0, t=0, b=0), height=640, legend=dict(orientation="h", y=1.02, x=0),
        hoverlabel=dict(font_size=13),
    )
    return fig


def map_trace(**kw):
    return (go.Scattermap if hasattr(go, "Scattermap") else go.Scattermapbox)(**kw)


def show_map(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:               # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def legend_html(items):
    return " &nbsp; ".join(
        f'<span style="display:inline-block;width:14px;height:14px;border-radius:50%;background:{c};'
        f'vertical-align:middle;margin-right:4px"></span>{t}' for t, c in items)


@st.cache_data(show_spinner="Reading and cleaning dataset...")
def load_and_clean(file_bytes: bytes, file_name: str):
    log = []
    buf = io.BytesIO(file_bytes)
    if file_name.lower().endswith(".csv"):
        raw = pd.read_csv(buf)
    else:
        raw = pd.read_excel(buf, sheet_name=0, header=0)

    # Columns are found by their header text (first match wins), so the order in the workbook does not matter.
    # Duplicate headers such as a second 'Priority_Level' or a copied 'Road level' column are ignored.
    heads = [str(c).strip().lower() for c in raw.columns]
    picked, missing = {}, []
    for name, aliases in HEADER_ALIASES.items():
        pos = next((heads.index(a) for a in aliases if a in heads), None)
        if pos is None:
            if name in OPTIONAL_COLS:
                picked[name] = pd.Series(np.nan, index=raw.index)
            else:
                missing.append(f"{name} (looked for: {', '.join(aliases)})")
        else:
            picked[name] = raw.iloc[:, pos]
    if missing:
        raise ValueError("Column(s) not found in the first sheet: " + "; ".join(missing))
    df = pd.DataFrame(picked)[BRGY_COLS].copy()

    roads = None
    if "municipality" in heads:
        r0 = heads.index("municipality")
        if raw.shape[1] >= r0 + len(ROAD_COLS):
            roads = raw.iloc[:, r0:r0 + len(ROAD_COLS)].copy()
            roads.columns = ROAD_COLS
    n_raw = len(df)

    # text cleanup
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(strip_invisible)
            df[col] = df[col].replace("", np.nan)

    # Region / Province / City are only written on the first row of each group
    n_filled = int(df.loc[df["Barangay"].notna(), ["Region", "Province", "City"]].isna().any(axis=1).sum())
    df[["Region", "Province", "City"]] = df[["Region", "Province", "City"]].ffill()
    log.append(("Fill down Region / Province / City (merged-cell layout)", n_filled))

    # the row under the headers holds the rubric text and has no barangay name
    before = len(df)
    df = df[df["Barangay"].notna()].copy()
    log.append(("Drop legend / blank rows (no Barangay name)", before - len(df)))
    if df.empty:
        raise ValueError("No barangay names were found in column D. Check that the first sheet has the barangay "
                         "table in columns A-Q with headers in row 1.")

    # priority label
    before = len(df)
    df["Priority_Level"] = df["Priority_Level"].map(normalize_priority)
    df = df.dropna(subset=["Priority_Level"])
    if df.empty:
        raise ValueError("Column Q (Priority_Level) has no readable High / Medium / Low values.")
    log.append(("Drop rows with missing / unreadable Priority_Level", before - len(df)))
    df = df.reset_index(drop=True)

    # numerics
    for col in ["Latitude", "Longitude", "Households", "Population", "Poverty_Count",
                "Unemployment_Count", "Water_Access", "Internet_Access"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # map needs valid coordinates (Philippines bounding box); keep the row for modelling either way
    bad_xy = ~(df["Latitude"].between(4, 22) & df["Longitude"].between(116, 128))
    if bad_xy.any():
        df.loc[bad_xy, ["Latitude", "Longitude"]] = np.nan
        log.append(("Missing / invalid coordinates (barangay not drawn on the map)", int(bad_xy.sum())))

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
            df[col] = df[col].fillna(safe_mode(df[col], "Medium"))
            log.append((f"Mode imputation: {col}", miss))

    # Disaster_Risk_Level contains disaster NAMES -> keep the name and convert it to Low/Medium/High
    df["Hazard"] = df["Hazard"].map(hazard_label)
    df["Hazard_Level"] = df["Hazard"].map(hazard_level)
    if df["Hazard"].notna().any():
        unknown = df.loc[df["Hazard_Level"].isna(), "Hazard"].dropna().unique().tolist()
        miss = int(df["Hazard_Level"].isna().sum())
        if miss:
            df["Hazard_Level"] = df["Hazard_Level"].fillna(safe_mode(df["Hazard_Level"], "Medium"))
            log.append((f"Mode imputation: Hazard_Level (names not in legend: {', '.join(map(str, unknown)) or 'blank'})", miss))
        df["Hazard"] = df["Hazard"].fillna("Unspecified")
        log.append(("Convert disaster names to High/Medium/Low using the dataset legend", len(df)))
    else:
        df["Hazard"] = "Not in dataset"
        log.append(("No Disaster_Risk_Level column: hazard is left out of the model and charts", 0))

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
HAS_HAZARD = bool(df["Hazard_Level"].notna().any())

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
    features = [f for f in BASE_FEATURES if HAS_HAZARD or f != "Hazard_Level"] + (ROAD_FEATURES if use_roads else [])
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
severity = pd.DataFrame({
    "Poverty": df["Poverty_Count"].rank(pct=True),
    "Unemployment": df["Unemployment_Count"].rank(pct=True),
    "Water": 1 - df["Water_Access"].rank(pct=True),
    "Internet": 1 - df["Internet_Access"].rank(pct=True),
    "Health": df["Health_Need"].map(LEVEL_NUM).rank(pct=True),
    "School": df["School_Need"].map(LEVEL_NUM).rank(pct=True),
    **({"Hazard": df["Hazard_Level"].map(LEVEL_NUM).rank(pct=True)} if HAS_HAZARD else {}),
})
df["Primary_Gap"] = severity.idxmax(axis=1)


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
    if go is None:
        st.error("The map needs Plotly. Install it with:  pip install plotly")
    else:
        mc1, mc2 = st.columns([3, 2])
        with mc1:
            map_mode = st.radio("Map view", ["Priority level (barangay dots)", "Road map (road priority lines)"],
                                horizontal=True, key="map_mode")
        with mc2:
            zoom_city = st.selectbox("Zoom to", ["All municipalities"] + sorted(df["City"].unique()), key="map_zoom")
        v_lat, v_lon, v_zoom = priority_view_state(df, zoom_city)

        if map_mode.startswith("Priority"):
            # ---------- dots: one per barangay, red / orange / green ----------
            shown = st.multiselect("Priority levels shown on map", PRIORITY_ORDER, default=PRIORITY_ORDER, key="map_filter")
            map_df = df[df["Priority_Level"].isin(shown)].dropna(subset=["Latitude", "Longitude"])
            if map_df.empty:
                st.info("Select at least one priority level.")
            else:
                fig = base_map(v_lat, v_lon, v_zoom)
                for level in PRIORITY_ORDER:
                    sub = map_df[map_df["Priority_Level"] == level]
                    if sub.empty:
                        continue
                    fig.add_trace(map_trace(
                        lat=sub["Latitude"], lon=sub["Longitude"], mode="markers", name=level,
                        marker=dict(size=11, color=PALETTE[level], opacity=0.9),
                        customdata=np.stack([sub["Barangay"], sub["City"], sub["Priority_Level"],
                                             sub["Predicted_Priority"]], axis=-1),
                        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Actual: %{customdata[2]}"
                                      "<br>Predicted: %{customdata[3]}<extra></extra>",
                    ))
                show_map(fig)
        elif not has_roads:
            st.info("The uploaded file has no road table, so the road map is not available.")
        else:
            # ---------- lines: one per road, coloured by the road's own priority ----------
            road_levels = st.multiselect("Road priority shown", ROAD_LEVELS, default=["High", "Medium", "Low"],
                                         key="road_map_filter")
            oc1, oc2, oc3 = st.columns(3)
            with oc1:
                show_names = st.checkbox("Show road names on the map", value=True, key="road_names")
            with oc2:
                show_dots = st.checkbox("Show barangay dots", value=False, key="road_dots")
            with oc3:
                show_approx = st.checkbox("Straight lines for roads not found in OpenStreetMap", value=False,
                                          key="road_approx", help="Only for roads named after two or more barangays.")

            if st.session_state.get("geom_failed"):
                for city, msg in st.session_state["geom_failed"].items():
                    st.warning(f"Could not download roads for {city}: {msg}")
                if st.button("Retry download"):
                    st.session_state["geom_failed"] = None
                    st.rerun()
            ensure_road_geometry(road_detail, df)
            lines, road_status = build_road_lines(geometry_store()["rev"], road_detail, df)

            if lines.empty or not (lines["Line"] == "OpenStreetMap line").any():
                st.warning("No road lines could be placed yet. The road shapes are downloaded from OpenStreetMap "
                           "the first time this view opens, so the computer running Streamlit needs internet access. "
                           "Fix the connection and press 'Retry download'.")
            if not lines.empty:
                vis = lines[lines["Road_Priority"].isin(road_levels)]
                if not show_approx:
                    vis = vis[vis["Line"] == "OpenStreetMap line"]
                if zoom_city != "All municipalities":
                    vis = vis[vis["Municipality"] == zoom_city]

                fig = base_map(v_lat, v_lon, v_zoom)
                if show_dots:
                    d = df.dropna(subset=["Latitude", "Longitude"])
                    fig.add_trace(map_trace(
                        lat=d["Latitude"], lon=d["Longitude"], mode="markers", name="Barangays",
                        marker=dict(size=6, color="#64748b", opacity=0.6), text=d["Barangay"],
                        hovertemplate="%{text}<extra></extra>"))
                for level in ROAD_LEVELS:
                    sub = vis[vis["Road_Priority"] == level]
                    if sub.empty:
                        continue
                    lat, lon, hov = [], [], []
                    for r in sub.itertuples():
                        tip = f"<b>{r.Road_Name}</b><br>{r.Municipality}<br>Road priority: {level}<br>{r.Total_km} km"
                        if r.Line != "OpenStreetMap line":
                            tip += "<br><i>approximate line</i>"
                        lon += [p[0] for p in r.path] + [None]
                        lat += [p[1] for p in r.path] + [None]
                        hov += [tip] * len(r.path) + [None]
                    fig.add_trace(map_trace(
                        lat=lat, lon=lon, mode="lines", name=f"{level} priority road" if level != "Not rated" else level,
                        line=dict(width=4, color=ROAD_HEX[level]), text=hov, hoverinfo="text"))
                if show_names and not vis.empty:
                    mid = vis.drop_duplicates("Road_Name")
                    pts = [p[len(p) // 2] for p in mid["path"]]
                    fig.add_trace(map_trace(
                        lat=[p[1] for p in pts], lon=[p[0] for p in pts], mode="text", text=mid["Road_Name"],
                        textfont=dict(size=11, color="#0f172a"), showlegend=False, hoverinfo="skip"))
                show_map(fig)

                placed = road_status[road_status["Placed on map"] == "yes"]
                st.caption(f"{len(placed)} of {len(road_status)} roads were placed on the map. Roads are found in "
                           "OpenStreetMap by their name, so roads with unusual spellings or that are not mapped there "
                           "cannot be drawn.")
                with st.expander("Road placement report (which roads are on the map and which are not)"):
                    st.dataframe(road_status.sort_values(["Placed on map", "Municipality", "Road name"]),
                                 width="stretch", hide_index=True)
                    st.download_button("Download placement report as CSV",
                                       data=road_status.to_csv(index=False).encode("utf-8"),
                                       file_name="road_map_placement.csv", mime="text/csv")

    st.markdown("### Priority Distribution")
    colA, colB = st.columns(2)
    with colA:
        bd_labels = {
            "City": "Municipality",
            "Health_Need": "Health facility need", "School_Need": "School access need",
            "Poverty_Need": "Poverty need", "Unemployment_Need": "Unemployment need",
            "Water_Need": "Water need", "Internet_Need": "Internet need",
            "Road_Source": "Road data source",
        }
        if HAS_HAZARD:
            bd_labels.update({"Hazard": "Disaster name", "Hazard_Level": "Hazard level"})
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
    high_share = pd.DataFrame({
        label: df.groupby("City")[col].apply(lambda s: (s == "High").mean() * 100)
        for label, col in NEED_COLS.items() if HAS_HAZARD or label != "Hazard"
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
               "water access below 73%, internet below 20%, High health/school need, High hazard level "
               "(earthquake, flood, flash flood, landslide, typhoon, etc.).")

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
    cat_choice = st.radio("Need dimension:", ["Health_Need", "School_Need"] + (["Hazard_Level"] if HAS_HAZARD else []), horizontal=True,
                          format_func=lambda c: FRIENDLY[c])
    cat_ct = pd.crosstab(df[cat_choice], df["Priority_Level"]).reindex(["High", "Medium", "Low"])
    cat_ct = cat_ct.reindex(columns=PRIORITY_ORDER, fill_value=0).fillna(0).astype(int)
    st.dataframe(cat_ct, width="stretch")
    st.write("Health, school and hazard columns are need levels: **High means the greatest need** "
             "(no nearby facility, or most severe hazard).")

    if HAS_HAZARD:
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
    registry = df[[
        "City", "Barangay", "Priority_Level", "Predicted_Priority", "Population", "Poverty_Count",
        "Unemployment_Count", "Water_Access", "Internet_Access", "Health_Need", "School_Need",
        ] + (["Hazard", "Hazard_Level"] if HAS_HAZARD else []) + [
        "Brgy_Roads", "Brgy_Road_km", "Road_Poor_Bad_Pct", "Road_Source", "Primary_Gap",
    ]].rename(columns={
        "City": "Municipality", "Priority_Level": "Actual Priority",
        "Predicted_Priority": "Predicted Priority (cross-validated)",
        "Poverty_Count": "Poor Residents", "Unemployment_Count": "Unemployed Residents",
        "Water_Access": "Water Access (%)", "Internet_Access": "Internet Access (%)",
        "Health_Need": "Health Need", "School_Need": "School Need",
        "Hazard": "Disaster", "Hazard_Level": "Hazard Level",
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

        detail = hp[["City", "Barangay", "Primary_Gap", "Poverty_Count", "Unemployment_Count",
                     "Water_Access", "Internet_Access", "Health_Need", "School_Need"]
                    + (["Hazard"] if HAS_HAZARD else [])].rename(columns={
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
        "Poverty in the source file is stored as a **count of poor residents** (despite the column name "
        "`poverty_rate`), and Unemployment as a count of unemployed residents. The dashboard keeps them as counts, "
        "matching the dataset rubric, and also shows them as a percentage of population. Health, school and hazard "
        "columns are need levels where High means greatest need. `Disaster_Risk_Level` holds disaster names, which "
        "are converted to High / Medium / Low with the legend. Roads are matched to barangays by the barangay name "
        "inside the Road Name."
    )
