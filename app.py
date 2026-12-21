"""Barangay Priority Dashboard (Agusan del Sur).  Run with:  streamlit run app.py"""
import re
from functools import partial

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------- Settings ----------------
FILE = "Dataset_Finalized.xlsx"
# Short names for the first 21 columns of the file, in order
COLS = ["Region", "Province", "Municipality", "Barangay", "PSGC", "Latitude", "Longitude",
        "Households", "Population", "Poor", "Unemployed", "Water", "Internet", "Disaster",
        "Health_km", "Health_min", "Health_level", "School_km", "School_min", "School_level", "Priority"]
ROAD_COLS = ["Municipality", "Road", "Year", "Km", "Fair", "Good", "Poor", "Bad",
             "Concrete", "Gravel", "Earth", "Paved", "Unpaved", "Level"]
PRIORITIES = ["High", "Medium", "Low"]
COLORS = {"High": "#b91c1c", "Medium": "#f59e0b", "Low": "#16a34a"}
SCORE = {"Low": 0, "Medium": 1, "High": 2}
HIGH_HAZARDS = ["earthquake", "rupture", "liquefaction", "volcanic", "lahar", "landslide",
                "flood", "typhoon", "tropical storm", "storm surge", "epidemic"]
MEDIUM_HAZARDS = ["aftershock", "tropical depression", "shear line", "itcz", "heavy rain",
                  "strong wind", "drought", "el nino", "el niño", "la nina", "la niña", "forest fire"]
NEEDS = ["Poverty", "Unemployment", "Water", "Internet", "Health", "School", "Hazard"]
ACTIONS = {
    "Poverty": "Livelihood and social protection programs",
    "Unemployment": "Skills training and local job programs",
    "Water": "Potable water supply facilities",
    "Internet": "Better internet connectivity",
    "Health": "Build or upgrade health stations",
    "School": "More school facilities and safer access",
    "Hazard": "Disaster preparedness and evacuation sites",
}
FEATURES = {
    "Households": "Households", "Population": "Population", "Poor": "Poor residents",
    "Unemployed": "Unemployed residents", "Water": "Water access", "Internet": "Internet access",
    "Hazard_score": "Hazard level", "Health_km": "Distance to health center",
    "Health_min": "Time to health center", "Health_score": "Health need",
    "School_km": "Distance to high school", "School_min": "Time to high school",
    "School_score": "School need",
}


# ---------------- Data loading and cleaning ----------------
def level(value, high, medium):
    return "High" if value >= high else "Medium" if value >= medium else "Low"


def first_level(text):
    text = str(text).strip().lower()
    if text.startswith("high"):
        return "High"
    if text.startswith(("med", "mid", "moder")):
        return "Medium"
    return "Low" if text.startswith("low") else None


def hazard(text):
    if pd.isna(text):
        return None
    text = str(text).lower()
    if any(word in text for word in HIGH_HAZARDS):
        return "High"
    if any(word in text for word in MEDIUM_HAZARDS):
        return "Medium"
    return "Low"


@st.cache_data
def load_data(file):
    raw = pd.read_excel(file)

    df = raw.iloc[:, :21].copy()
    df.columns = COLS
    places = ["Region", "Province", "Municipality"]
    df[places] = df[places].ffill()                     # merged cells
    df = df[df["Barangay"].notna()].copy()
    for col in places + ["Barangay"]:
        df[col] = df[col].astype(str).str.split().str.join(" ")
    df["Priority"] = df["Priority"].map(first_level)
    df = df.dropna(subset=["Priority"]).reset_index(drop=True)

    numbers = ["Households", "Population", "Poor", "Unemployed", "Water", "Internet",
               "Health_km", "Health_min", "School_km", "School_min"]
    df[numbers] = df[numbers].apply(pd.to_numeric, errors="coerce")
    empty = (df["Households"] == 0) & (df["Population"] == 0)
    df.loc[empty, ["Households", "Population", "Poor", "Unemployed"]] = None
    df[numbers] = df[numbers].fillna(df[numbers].median())
    for col in ["Poor", "Unemployed"]:
        df[col] = df[col].clip(upper=df["Population"])
    df[["Water", "Internet"]] = df[["Water", "Internet"]].clip(0, 100)

    # Need level for each of the seven indicators
    df["Poverty_need"] = df["Poor"].apply(level, args=(300, 101))
    df["Unemployment_need"] = df["Unemployed"].apply(level, args=(100, 51))
    df["Water_need"] = df["Water"].apply(lambda p: "High" if p < 73 else "Medium" if p < 78 else "Low")
    df["Internet_need"] = df["Internet"].apply(lambda p: "High" if p < 20 else "Medium" if p < 30 else "Low")
    for name, source in [("Health_need", df["Health_level"].map(first_level)),
                         ("School_need", df["School_level"].map(first_level)),
                         ("Hazard_need", df["Disaster"].map(hazard))]:
        df[name] = source.fillna(source.mode()[0])
    for name in ["Health", "School", "Hazard"]:
        df[name + "_score"] = df[name + "_need"].map(SCORE)

    # Ranking: priority level first, then need score (0 to 100), then raw severity
    scores = pd.DataFrame({n: df[n + "_need"].map(SCORE) for n in NEEDS})
    df["Need_score"] = (scores.sum(axis=1) / 14 * 100).round()
    severity = pd.DataFrame({
        "Poverty": df["Poor"].rank(pct=True), "Unemployment": df["Unemployed"].rank(pct=True),
        "Water": 1 - df["Water"].rank(pct=True), "Internet": 1 - df["Internet"].rank(pct=True),
        "Health": df["Health_km"].rank(pct=True), "School": df["School_km"].rank(pct=True),
        "Hazard": df["Hazard_score"].rank(pct=True)})
    combined = scores + 0.99 * severity
    df["Main_gap"] = combined[NEEDS].idxmax(axis=1)
    order = df.assign(p=df["Priority"].map(SCORE), s=combined.mean(axis=1)).sort_values(
        ["p", "Need_score", "s"], ascending=False).index
    df["Rank"] = pd.Series(range(1, len(df) + 1), index=order)

    roads = raw.iloc[:, 22:36].copy()
    roads.columns = ROAD_COLS
    roads["Municipality"] = roads["Municipality"].ffill()
    roads = roads[roads["Road"].notna() & ~roads["Municipality"].astype(str).str.contains("Total", case=False)]
    km = ["Km", "Fair", "Good", "Poor", "Bad", "Concrete", "Gravel", "Earth"]
    roads[km] = roads[km].apply(pd.to_numeric, errors="coerce").fillna(0)
    return df, roads


# ---------------- Models ----------------
@st.cache_data
def train(df):
    X, y = df[list(FEATURES)].astype(float), df["Priority"]
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(class_weight="balanced", random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, predictions = [], {}
    for name, model in models.items():
        pipe = Pipeline([("scale", MinMaxScaler()),
                         ("select", SelectKBest(partial(mutual_info_classif, random_state=42), k=8)),
                         ("model", model)])
        pred = cross_val_predict(pipe, X, y, cv=cv)
        predictions[name] = pred
        macro = dict(average="macro", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(y, pred),
                     "Precision": precision_score(y, pred, **macro),
                     "Recall": recall_score(y, pred, **macro), "F1": f1_score(y, pred, **macro)})
    weights = mutual_info_classif(MinMaxScaler().fit_transform(X), y, random_state=42)
    importance = pd.Series(weights, index=list(FEATURES.values()))
    return pd.DataFrame(rows).set_index("Model"), predictions, importance


# ---------------- Chart helper ----------------
def bar_chart(values, title, colors="#1e40af", number="{:.0f}"):
    """Horizontal bars, largest on top, with the value written beside each bar."""
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(values) + 1))
    bars = ax.barh([str(i) for i in values.index], values.values, color=colors)
    ax.bar_label(bars, labels=[number.format(v) for v in values.values], padding=4)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xticks([])
    ax.margins(x=0.12)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)


# ---------------- Page ----------------
st.set_page_config(page_title="Barangay Priority Dashboard", layout="wide")
st.title("Barangay Priority Dashboard")
st.caption("Which barangays in Agusan del Sur need help first, and what do they need?")

upload = st.sidebar.file_uploader("Upload dataset (optional)", type="xlsx")
try:
    data, all_roads = load_data(upload or FILE)
except FileNotFoundError:
    st.info(f"Upload the dataset, or place {FILE} beside app.py.")
    st.stop()
results, predictions, importance = train(data)

st.sidebar.header("Choose what to view")
town = st.sidebar.selectbox("Municipality", ["All municipalities"] + sorted(data["Municipality"].unique()))
pool = data if town == "All municipalities" else data[data["Municipality"] == town]
pick = st.sidebar.selectbox(
    "Barangay", [-1] + list(pool.sort_values("Barangay").index),
    format_func=lambda i: "All barangays" if i == -1
    else f"{data.at[i, 'Barangay']} ({data.at[i, 'Municipality']})")
view = pool if pick == -1 else data.loc[[pick]]

overview, ranking, profile, road_tab, model_tab = st.tabs(
    ["Overview", "Ranking", "Barangay Profile", "Roads", "Model Results"])

with overview:
    counts = view["Priority"].value_counts().reindex(PRIORITIES, fill_value=0)
    cols = st.columns(4)
    cols[0].metric("Barangays", len(view))
    for col, p in zip(cols[1:], PRIORITIES):
        col.metric(f"{p} priority", int(counts[p]))
    bar_chart(counts, "Number of barangays per priority level", [COLORS[p] for p in PRIORITIES])
    shares = pd.Series({n: (view[n + "_need"] == "High").mean() * 100 for n in NEEDS})
    bar_chart(shares.sort_values(ascending=False), "Barangays with HIGH need, by indicator", number="{:.0f}%")
    points = view.dropna(subset=["Latitude", "Longitude"])
    st.subheader("Map")
    st.map(points.assign(color=points["Priority"].map(COLORS)),
           latitude="Latitude", longitude="Longitude", color="color", size=250)
    st.caption("Red is High priority, orange is Medium, green is Low.")

with ranking:
    st.subheader("Barangay ranking (1 = most in need)")
    st.caption("Ranked by priority level, then by need score (100 = all seven needs are High).")
    table = view.sort_values("Rank")[["Rank", "Barangay", "Municipality", "Priority", "Need_score", "Main_gap"]]
    table = table.rename(columns={"Need_score": "Need score", "Main_gap": "Main need"})
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download ranking", table.to_csv(index=False), "barangay_ranking.csv")

with profile:
    # Follows the sidebar. With "All barangays", the top-ranked one in view is shown.
    r = data.loc[pick] if pick != -1 else view.sort_values("Rank").iloc[0]
    st.subheader(f"{r['Barangay']}, {r['Municipality']}")
    if pick == -1:
        st.caption("Showing the top-ranked barangay. Choose another one in the sidebar.")
    a, b, c = st.columns(3)
    a.metric("Rank", f"{r['Rank']} of {len(data)}")
    b.metric("Priority", r["Priority"])
    c.metric("Need score", f"{r['Need_score']:.0f} / 100")
    st.dataframe(pd.DataFrame({
        "Indicator": NEEDS,
        "Value": [f"{r['Poor']:.0f} residents", f"{r['Unemployed']:.0f} residents", f"{r['Water']:.1f}% access",
                  f"{r['Internet']:.1f}% access", f"{r['Health_km']:.1f} km", f"{r['School_km']:.1f} km",
                  str(r["Disaster"])],
        "Need level": [r[n + "_need"] for n in NEEDS]}), hide_index=True, width="stretch")
    st.success(f"Main need: {r['Main_gap']}. Suggested action: {ACTIONS[r['Main_gap']]}.")

with road_tab:
    roads = all_roads[all_roads["Municipality"].isin(view["Municipality"])]
    if pick != -1:
        name = re.escape(data.at[pick, "Barangay"])
        roads = roads[roads["Road"].astype(str).str.contains(rf"\b{name}\b", case=False)]
    if roads.empty:
        st.info("No road records for this selection.")
    else:
        bar_chart(roads[["Good", "Fair", "Poor", "Bad"]].sum(), "Road condition (km)",
                  ["#16a34a", "#84cc16", "#f59e0b", "#b91c1c"], "{:.1f} km")
        bar_chart(roads[["Concrete", "Gravel", "Earth"]].sum(), "Road surface (km)", number="{:.1f} km")
        st.dataframe(roads[["Municipality", "Road", "Km", "Good", "Fair", "Poor", "Bad", "Level"]],
                     hide_index=True, width="stretch")

with model_tab:
    st.caption("Results use all barangays. Each one is predicted by a model that did not train on it "
               "(5-fold cross-validation).")
    st.dataframe(results.style.format("{:.1%}"), width="stretch")
    bar_chart((results["Accuracy"] * 100).sort_values(ascending=False), "Accuracy of each model", number="{:.1f}%")
    bar_chart(importance.sort_values(ascending=False).head(8), "Most informative indicators", number="{:.2f}")
    chosen = st.selectbox("Check the mistakes of one model", list(predictions))
    matrix = confusion_matrix(data["Priority"], predictions[chosen], labels=PRIORITIES)
    st.write("Rows are the actual priority. Columns are the model's prediction.")
    st.dataframe(pd.DataFrame(matrix, index=[f"Actual {p}" for p in PRIORITIES],
                              columns=[f"Predicted {p}" for p in PRIORITIES]), width="stretch")
