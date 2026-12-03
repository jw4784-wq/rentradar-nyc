"""RentRadar NYC - Streamlit demo.

Run:  streamlit run app.py
Needs in the same folder: app_buildings.parquet, rent_seasonality.csv, rentradar_core.py
Optional: a local Ollama server with `qwen2.5:7b` for AI-written reports
(otherwise the app shows the same facts as a template report).
"""
import pandas as pd
import streamlit as st

import rentradar_core as core

st.set_page_config(page_title="RentRadar NYC", page_icon="🏠", layout="wide")

VERDICT_STYLE = {"Recommended": ("✅", "green"),
                 "Consider with caution": ("⚠️", "orange"),
                 "Not recommended": ("⛔", "red")}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_buildings():
    df = pd.read_parquet("app_buildings.parquet")
    for c in ["latitude", "longitude", "units", "building_age", "floors",
              "heat_risk_prob", "heat_risk_pct", "hazard_risk_prob", "hazard_risk_pct",
              "median_fix_days"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["address"] = df["address"].fillna("").str.upper()
    df["borough_name"] = df["borough"].map(core.BOROUGH_NAMES).fillna(df["borough"])
    df["zipcode"] = df["zipcode"].astype(str).str.replace(r"\.0$", "", regex=True)
    units = df["units"].clip(lower=1)
    df["heat_per_unit_2024_25"] = df["heat_2024_25"] / units
    return df


@st.cache_data
def load_seasonality():
    s = pd.read_csv("rent_seasonality.csv")
    s = s[s["area_type"].isin(["borough", "city"])]
    return {a: dict(zip(g["month"], g["index"])) for a, g in s.groupby("area")}


df = load_buildings()
seasonality = load_seasonality()

# ----------------------------------------------------------------------------
# Sidebar: renter priorities
# ----------------------------------------------------------------------------
st.sidebar.title("🏠 RentRadar NYC")
st.sidebar.caption("Flag problem buildings before you sign.")
st.sidebar.subheader("What matters to you?")
level = {"Not important": 0, "Somewhat": 1, "Important": 2, "Very important": 3}
prefs = {
    "heat": level[st.sidebar.select_slider("Reliable heat & hot water", list(level), "Very important")],
    "hazard": level[st.sidebar.select_slider("No hazardous conditions (Class C)", list(level), "Very important")],
    "landlord": level[st.sidebar.select_slider("Responsive landlord", list(level), "Important")],
}
use_llm = st.sidebar.toggle("Write report with local AI (Ollama)", value=True)
st.sidebar.divider()
st.sidebar.caption("Recommendations use only building records and the priorities you choose — "
                   "never information about residents or neighborhood demographics.")

tab_search, tab_map, tab_about = st.tabs(["🔎 Check a building", "🗺️ Risk map", "ℹ️ How it works"])

# ----------------------------------------------------------------------------
# Tab 1: check a building
# ----------------------------------------------------------------------------
with tab_search:
    st.header("Check a building")
    c1, c2 = st.columns([3, 1])
    query = c1.text_input("Street address", placeholder="e.g. 530 EAST 169 STREET").strip().upper()
    boro = c2.selectbox("Borough", ["Any"] + list(core.BOROUGH_NAMES.values()))

    if query:
        hits = df[df["address"].str.contains(query, regex=False)]
        if boro != "Any":
            hits = hits[hits["borough_name"] == boro]
        if hits.empty:
            st.warning("No match among NYC buildings with 3+ apartments. Try fewer words, e.g. '169 STREET'.")
        else:
            hits = hits.sort_values("address").head(50)
            labels = (hits["address"] + ", " + hits["borough_name"] + " " + hits["zipcode"]).tolist()
            choice = st.selectbox(f"{len(hits)} match(es)", labels)
            b = hits.iloc[labels.index(choice)].to_dict()

            verdict, reasons = core.recommend(b, prefs)
            icon, color = VERDICT_STYLE[verdict]
            st.subheader(f"{icon} :{color}[{verdict}]")
            if reasons:
                st.caption("Because " + "; ".join(reasons) + ".")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Heat risk, winter 2025–26", core.risk_level(b["heat_risk_pct"]),
                      core.pct_short(b['heat_risk_pct']), delta_color="off")
            m2.metric("Hazard (Class C) risk", core.risk_level(b["hazard_risk_pct"]),
                      core.pct_short(b['hazard_risk_pct']), delta_color="off")
            m3.metric("Open Class C violations", int(b["open_class_c"]))
            m4.metric("Heat complaints per unit, 2024–25", f"{b['heat_per_unit_2024_25']:.2f}")

            left, right = st.columns([1, 1])
            with left:
                st.markdown("**Heat / hot-water complaints by winter**")
                hist = pd.DataFrame({"Winter": ["2022–23", "2023–24", "2024–25"],
                                     "Complaints": [b["heat_2022_23"], b["heat_2023_24"], b["heat_2024_25"]]})
                if hist["Complaints"].sum() == 0:
                    st.success("No heat or hot-water complaints in the last three winters.")
                else:
                    st.bar_chart(hist, x="Winter", y="Complaints", height=220)
                rt = core.rent_timing_fact(b["borough"], seasonality)
                if rt:
                    st.info("📅 " + rt)
            with right:
                st.markdown("**Building facts**")
                facts = core.build_facts(b)
                if rt:
                    facts.append(rt)
                st.markdown("\n".join(f"- {f}" for f in facts))

            st.divider()
            st.markdown("### 📝 Building report")
            if st.button("Generate report"):
                with st.spinner("Writing the report..."):
                    text = core.llm_report(core.build_prompt(facts, verdict, reasons)) if use_llm else None
                if text:
                    st.write(text)
                    st.caption("Written by a local open-source model (qwen2.5:7b) from the facts above only.")
                else:
                    if use_llm:
                        st.caption("Local AI not available — showing the template report.")
                    st.markdown(core.template_report(facts, verdict, reasons))
    else:
        st.info("Type an address to get a risk forecast, the building's record, and a recommendation.")

# ----------------------------------------------------------------------------
# Tab 2: risk map
# ----------------------------------------------------------------------------
with tab_map:
    st.header("Highest-risk buildings, winter 2025–26")
    c1, c2, c3 = st.columns(3)
    mb = c1.selectbox("Borough ", list(core.BOROUGH_NAMES.values()), index=1)
    measure = c2.radio("Rank by", ["Heat risk", "Hazard risk"], horizontal=True)
    n = c3.slider("Show top", 50, 1000, 200, step=50)
    col = "heat_risk_prob" if measure == "Heat risk" else "hazard_risk_prob"
    sub = (df[(df["borough_name"] == mb)].dropna(subset=["latitude", "longitude", col])
           .sort_values(col, ascending=False).head(n))
    st.map(sub, latitude="latitude", longitude="longitude", size=40, color="#ec4647")
    st.dataframe(sub[["address", "zipcode", "units", "heat_2024_25", "heat_per_unit_2024_25",
                      "open_class_c", col]].rename(columns={col: "risk score"}),
                 hide_index=True, use_container_width=True)
    st.caption("Large complexes rank high partly because more units means more chances of at least one "
               "complaint. Compare 'heat_per_unit_2024_25' to see size-adjusted conditions.")

# ----------------------------------------------------------------------------
# Tab 3: how it works
# ----------------------------------------------------------------------------
with tab_about:
    st.header("How RentRadar works")
    st.markdown("""
**Data (public, NYC Open Data + StreetEasy):** 3.9M 311 housing complaints and 4.5M HPD violations
(2019–2025), HPD housing-court cases, PLUTO building records for 172,630 buildings with 3+ units,
daily weather, and neighborhood asking rents.

**Pipeline:** PySpark cleaning → join every record to a building by its BBL (90%+ match rate)
→ one row per building per housing year → features from the previous 1–3 years only.

**Models:** Spark MLlib gradient-boosted trees, trained on 2020–2023 and tested on the
2024–25 heat season (temporal backtest).

| Target | Baseline AUC | GBT AUC | Top-10% hit rate (GBT) |
|---|---|---|---|
| Heat / hot-water complaint | 0.783 | **0.910** | 80.9% |
| Class C violation | 0.816 | **0.922** | 73.5% |

For buildings with **no** complaint the year before, the baseline cannot rank at all (AUC 0.5);
the model reaches AUC 0.83 and flags new problem buildings at about 5× the base rate.

**Reports:** every number is computed in code; the local LLM only rewrites those facts in plain English.

**Limitations:** complaints depend on tenants reporting; large buildings are more likely to have at least
one complaint; violation repair times are approximate; 2024–25 data runs through May 2025.
""")
