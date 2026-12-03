"""
Deforestation & Biodiversity Analytics 
Run:  streamlit run app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

DATA = Path(__file__).parent / "data"
GREEN, GOLD, CORAL, SKY = "#4fce85", "#e0b455", "#d1704a", "#5ba8c9"

# ISO-3 codes for the 30 countries in the dataset, needed for the world map view
COUNTRY_ISO = {
    "Brazil": "BRA", "Peru": "PER", "Colombia": "COL", "Bolivia": "BOL", "Paraguay": "PRY",
    "Ecuador": "ECU", "Mexico": "MEX", "Guatemala": "GTM", "Honduras": "HND", "Nicaragua": "NIC",
    "DR Congo": "COD", "Cameroon": "CMR", "Gabon": "GAB", "Nigeria": "NGA", "Ghana": "GHA",
    "Ivory Coast": "CIV", "Liberia": "LBR", "Tanzania": "TZA", "Mozambique": "MOZ", "Madagascar": "MDG",
    "Indonesia": "IDN", "Malaysia": "MYS", "Myanmar": "MMR", "Cambodia": "KHM", "Laos": "LAO",
    "Vietnam": "VNM", "India": "IND", "Nepal": "NPL", "Papua New Guinea": "PNG", "Solomon Islands": "SLB",
}

st.set_page_config(page_title="Deforestation & Biodiversity Analytics", page_icon="🌳", layout="wide")

st.markdown("""
<style>
  h1, h2, h3 {font-family: Georgia, 'Times New Roman', serif; letter-spacing:-0.01em;}
  .eyebrow {color:#4fce85; font-size:.8rem; font-weight:600; letter-spacing:.06em; margin-bottom:0;}
  .card {background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.09);
         border-radius:16px; padding:18px 20px; margin-bottom:14px; min-height:120px;}
  .card h4 {margin:0 0 6px 0; font-size:1.02rem;}
  .card p  {margin:0; color:#a3c3ae; font-size:.92rem;}
  .r {color:#4fce85; font-family:Georgia,serif;}
  .caveat {display:inline-block; font-size:.75rem; color:#e0b455; border:1px solid #e0b455;
           border-radius:100px; padding:2px 12px; margin-bottom:10px;}
  .insight {border-left:3px solid #4fce85; padding-left:14px; margin-bottom:18px;}
  .insight p {color:#a3c3ae; margin:2px 0 0 0;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "deforestation_biodiversity_data.csv")
    top10 = pd.read_csv(DATA / "top10_deforestation_countries.csv")
    corr = pd.read_csv(DATA / "correlation_matrix.csv", index_col=0)
    return df, top10, corr


try:
    df, top10, corr = load_data()
except FileNotFoundError:
    st.error("CSV files not found in the `data/` folder. Run `python generate_data.py` first "
             "(or copy your own CSVs into `data/`).")
    st.stop()


def card(title, body, icon=""):
    st.markdown(f'<div class="card"><h4>{icon} {title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def head(eyebrow, title, text=""):
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.header(title)
    if text:
        st.write(text)


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="rgba(160,190,170,.15)")
    fig.update_yaxes(gridcolor="rgba(160,190,170,.15)")
    return fig


years = sorted(df["year"].unique())
period = f"{years[0]}–{years[-1]}"
rate_corr = corr["annual_deforestation_rate"]

# ------------------------------------------------------------------ hero
st.markdown('<p class="eyebrow">TY B.SC. DATA SCIENCE · ENVIRONMENTAL CONSERVATION</p>', unsafe_allow_html=True)
st.title("🌳 Understanding Deforestation Through Data")
st.write(f"Using Data Science to analyze forest loss, biodiversity decline, human activity, climate factors "
         f"and environmental risk across {df.country.nunique()} countries, {period}.")
h1, h2, h3 = st.columns(3)
h1.metric("Records analyzed", f"{len(df):,}")
h2.metric("Countries covered", df.country.nunique())
h3.metric("Years of data", period)

tabs = st.tabs(["Overview", "Data Analysis", "Visualizations", "Countries", "World Map",
                "Forecast", "Anomalies", "Insights", "Methodology", "Conclusion"])

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    head("PROJECT OVERVIEW", "Why this analysis matters",
         "Deforestation is one of the major environmental challenges affecting forests, biodiversity, climate, "
         "and ecosystems. This project uses Data Science techniques to analyze patterns in deforestation and "
         "understand relationships between forest loss and factors such as agricultural expansion, mining, road "
         "development, population density, climate, biodiversity, and CO₂ emissions.")
    c = st.columns(4)
    with c[0]: card("Forest Loss", "Tracking annual forest area change and deforestation rate across regions and time.", "🌳")
    with c[1]: card("Biodiversity", "Measuring how a biodiversity index and species-at-risk counts shift alongside land-use change.", "🦋")
    with c[2]: card("Climate Factors", "Examining precipitation and temperature anomaly patterns as environmental context.", "🌡")
    with c[3]: card("Data Science", "Applying EDA, correlation analysis, forecasting and anomaly detection to surface data-backed patterns.", "📊")

# ------------------------------------------------------------------ 2. data analysis
with tabs[1]:
    head("DATASET OVERVIEW", "What the data contains",
         f"The core dataset spans {df.country.nunique()} countries across {df.region.nunique()} regions, tracked yearly, "
         f"with {df.shape[1]} variables covering land use, socio-economics, climate, and biodiversity indicators.")
    k = st.columns(4)
    k[0].metric("Total records", f"{len(df):,}")
    k[1].metric("Variables", df.shape[1])
    k[2].metric("Study period", period)
    k[3].metric("Countries / regions", f"{df.country.nunique()} / {df.region.nunique()}")

    st.subheader("Sample records")
    f1, f2 = st.columns([1, 2])
    regions = f1.multiselect("Region", sorted(df.region.unique()))
    yr = f2.slider("Year range", int(years[0]), int(years[-1]), (int(years[0]), int(years[-1])))
    view = df[df.year.between(*yr)]
    if regions:
        view = view[view.region.isin(regions)]
    cols = ["country", "region", "year", "forest_area_pct", "annual_deforestation_rate",
            "biodiversity_index", "species_at_risk_count", "co2_emissions_landuse_mt"]
    n = st.number_input("Rows to show", 10, max(10, len(view)), 10, step=20)
    st.dataframe(view[cols].head(int(n)), use_container_width=True, hide_index=True)
    st.download_button("Download filtered data (CSV)", view.to_csv(index=False), "filtered_data.csv", "text/csv")

    st.subheader("Key performance indicators")
    st.caption("All figures are calculated live from the CSV data.")
    k = st.columns(5)
    k[0].metric("Avg. forest area", f"{df.forest_area_pct.mean():.2f}%")
    k[1].metric("Avg. deforestation rate", f"{df.annual_deforestation_rate.mean():.3f}%")
    k[2].metric("Avg. biodiversity index", f"{df.biodiversity_index.mean():.1f}")
    k[3].metric("Avg. species at risk", f"{df.species_at_risk_count.mean():.0f}")
    k[4].metric("Avg. land-use CO₂", f"{df.co2_emissions_landuse_mt.mean():.1f} Mt")

# ------------------------------------------------------------------ 3. visualizations
with tabs[2]:
    head("DATA VISUALIZATION", "Interactive charts built from the dataset",
         "Every chart reads directly from the three CSV files and renders with Plotly.")

    # trend (dual axis)
    yearly = df.groupby("year")[["forest_area_pct", "annual_deforestation_rate"]].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=yearly.year, y=yearly.forest_area_pct, name="Avg. Forest Area %",
                             line=dict(color=GREEN, shape="spline")), secondary_y=False)
    fig.add_trace(go.Scatter(x=yearly.year, y=yearly.annual_deforestation_rate, name="Avg. Deforestation Rate %",
                             line=dict(color=CORAL, shape="spline")), secondary_y=True)
    fig.update_yaxes(title_text="Forest Area (%)", secondary_y=False)
    fig.update_yaxes(title_text="Deforestation Rate (%)", secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Year")
    fig.update_layout(title="Forest Area and Deforestation Over Time", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(style(fig, 420), use_container_width=True)

    a, b = st.columns(2)
    with a:
        fig = px.bar(top10, x="country", y="annual_deforestation_rate", color_discrete_sequence=[CORAL],
                     title="Top 10 Countries by Deforestation Rate",
                     labels={"annual_deforestation_rate": "Deforestation Rate (%)", "country": "Country"})
        st.plotly_chart(style(fig), use_container_width=True)
    with b:
        fig = px.scatter(df, x="annual_deforestation_rate", y="biodiversity_index", color_discrete_sequence=[GREEN],
                         opacity=.55, hover_data=["country", "year"],
                         title="Deforestation Rate vs Biodiversity Index",
                         labels={"annual_deforestation_rate": "Annual Deforestation Rate (%)",
                                 "biodiversity_index": "Biodiversity Index"})
        st.plotly_chart(style(fig), use_container_width=True)

    a, b = st.columns(2)
    with a:
        fig = px.scatter(df, x="annual_deforestation_rate", y="co2_emissions_landuse_mt",
                         color_discrete_sequence=[GOLD], opacity=.6, hover_data=["country", "year"],
                         title="Deforestation Rate vs CO₂ Emissions",
                         labels={"annual_deforestation_rate": "Annual Deforestation Rate (%)",
                                 "co2_emissions_landuse_mt": "CO₂ Emissions (Mt)"})
        st.plotly_chart(style(fig), use_container_width=True)
    with b:
        acts = {"Agricultural Expansion": "agricultural_expansion_pct",
                "Mining Activity": "mining_activity_index", "Road Density": "road_density_index"}
        fig = px.bar(x=list(acts), y=[rate_corr[v] for v in acts.values()],
                     color=list(acts), color_discrete_sequence=[GREEN, GOLD, SKY],
                     title="Deforestation vs Major Human Activities",
                     labels={"x": "", "y": "Correlation coefficient (r)"})
        fig.update_layout(showlegend=False)
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style(fig), use_container_width=True)

    # species at risk vs deforestation (top 10)
    species = (df[df.country.isin(top10.country)].groupby("country")["species_at_risk_count"].mean()
               .reindex(top10.country).values)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=top10.country, y=top10.annual_deforestation_rate, name="Deforestation Rate %",
                         marker_color=CORAL), secondary_y=False)
    fig.add_trace(go.Bar(x=top10.country, y=species, name="Avg. Species at Risk",
                         marker_color=GREEN), secondary_y=True)
    fig.update_yaxes(title_text="Deforestation Rate (%)", secondary_y=False)
    fig.update_yaxes(title_text="Species at Risk (count)", secondary_y=True, showgrid=False)
    fig.update_layout(title="Deforestation and Species at Risk (top 10 countries)", barmode="group",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(style(fig, 420), use_container_width=True)

    # correlation heatmap
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale=[CORAL, "#1b2f24", GREEN],
                    title="Correlation Matrix (green = positive, coral = negative)")
    fig.update_traces(textfont_size=9)
    st.plotly_chart(style(fig, 640), use_container_width=True)

# ------------------------------------------------------------------ 4. countries
with tabs[3]:
    head("COUNTRIES WITH HIGHER DEFORESTATION RATES", "Ranking from the dataset",
         "Countries with higher observed deforestation rates in this dataset — not a judgment of policy or intent.")
    a, b = st.columns(2)
    with a:
        fig = px.bar(top10.iloc[::-1], x="annual_deforestation_rate", y="country", orientation="h",
                     color_discrete_sequence=[GREEN], title="Ranked by average annual deforestation rate",
                     labels={"annual_deforestation_rate": "Deforestation Rate (%)", "country": ""})
        st.plotly_chart(style(fig, 440), use_container_width=True)
    with b:
        rank = top10.copy()
        rank.insert(0, "Rank", range(1, len(rank) + 1))
        rank["annual_deforestation_rate"] = rank["annual_deforestation_rate"].map(lambda v: f"{v:.3f}%")
        rank.columns = ["Rank", "Country", "Annual Deforestation Rate"]
        st.dataframe(rank, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 5. world map
with tabs[4]:
    head("GEOGRAPHIC VIEW", "Where the change is happening",
         "Each of the 30 countries is shaded by the metric you choose below. Press play or drag the year "
         "slider under the map to watch the pattern spread or shift over time.")
    metric_map = {
        "Annual Deforestation Rate (%)": "annual_deforestation_rate",
        "Forest Area (%)": "forest_area_pct",
        "Biodiversity Index": "biodiversity_index",
        "CO₂ Emissions, land-use (Mt)": "co2_emissions_landuse_mt",
    }
    metric_label = st.selectbox("Metric to map", list(metric_map))
    metric_col = metric_map[metric_label]

    map_df = df.copy()
    map_df["iso3"] = map_df["country"].map(COUNTRY_ISO)
    missing = sorted(map_df.loc[map_df.iso3.isna(), "country"].unique())
    map_df = map_df.dropna(subset=["iso3"])

    # green = healthy for forest/biodiversity, coral = healthy(low) for rate/CO2 -> flip scale direction
    scale = [CORAL, "#e8d27a", GREEN] if metric_col in ("forest_area_pct", "biodiversity_index") else [GREEN, "#e8d27a", CORAL]

    fig = px.choropleth(map_df, locations="iso3", color=metric_col, hover_name="country",
                        animation_frame="year", color_continuous_scale=scale,
                        range_color=(map_df[metric_col].min(), map_df[metric_col].max()),
                        projection="natural earth", title=f"{metric_label} by country, {period}")
    fig.update_geos(showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)",
                    landcolor="rgba(255,255,255,.05)", showocean=False)
    st.plotly_chart(style(fig, 560), use_container_width=True)
    st.caption("Only the 30 countries in this dataset are shaded; all other countries are left blank on the map.")
    if missing:
        st.caption(f"No ISO-3 code mapped for: {', '.join(missing)} — add it to COUNTRY_ISO in app.py.")

# ------------------------------------------------------------------ 6. forecast
with tabs[5]:
    head("FORECASTING", "Simple trend projections",
         "A straight-line (linear) trend is fitted to each country's own history and extended forward. "
         "This is a simple statistical projection meant to illustrate where current trends point — it is "
         "not a validated predictive model, and real forest dynamics are not linear.")

    fc1, fc2, fc3 = st.columns([2, 1, 1])
    country_list = sorted(df.country.unique())
    default_idx = country_list.index("Brazil") if "Brazil" in country_list else 0
    country_pick = fc1.selectbox("Country", country_list, index=default_idx)
    metric_names = {"forest_area_pct": "Forest Area (%)", "biodiversity_index": "Biodiversity Index",
                    "annual_deforestation_rate": "Deforestation Rate (%)"}
    metric_pick = fc2.selectbox("Metric", list(metric_names), format_func=lambda c: metric_names[c])
    horizon = fc3.slider("Years ahead", 3, 15, 10)

    hist = df[df.country == country_pick].sort_values("year")
    x = hist["year"].to_numpy(dtype=float)
    y = hist[metric_pick].to_numpy(dtype=float)
    coef = np.polyfit(x, y, 1)
    trend = np.poly1d(coef)
    resid_std = float(np.std(y - trend(x)))

    future_years = np.arange(x.max() + 1, x.max() + horizon + 1)
    future_pred = trend(future_years)
    band = 1.96 * resid_std

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, name="Historical", mode="lines+markers", line=dict(color=SKY)))
    fig.add_trace(go.Scatter(x=future_years, y=future_pred, name="Projected trend",
                             line=dict(color=GOLD, dash="dash")))
    fig.add_trace(go.Scatter(
        x=np.concatenate([future_years, future_years[::-1]]),
        y=np.concatenate([future_pred + band, (future_pred - band)[::-1]]),
        fill="toself", fillcolor="rgba(224,180,85,.15)", line=dict(color="rgba(0,0,0,0)"),
        name="Approx. 95% band", hoverinfo="skip"))
    fig.update_layout(title=f"{country_pick}: {metric_names[metric_pick]} — linear projection to {int(future_years[-1])}",
                      xaxis_title="Year", yaxis_title=metric_names[metric_pick],
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(style(fig, 440), use_container_width=True)

    slope = coef[0]
    direction = "rising" if slope > 0 else "falling"
    st.caption(f"Linear fit: {metric_names[metric_pick].lower()} is {direction} by about {abs(slope):.3f} per year "
              f"across {country_pick}'s history in this dataset. Band width reflects the model's own fit error, "
              f"not real-world uncertainty — treat this as a trend line, not a forecast guarantee.")

# ------------------------------------------------------------------ 7. anomalies
with tabs[6]:
    head("ANOMALY DETECTION", "Country-years that break from their own pattern",
         "For each country, this flags years where a metric sits unusually far from that country's own average "
         "history — measured with a z-score (how many standard deviations from that country's mean).")

    an_col1, an_col2 = st.columns(2)
    an_metric_map = {"Annual Deforestation Rate": "annual_deforestation_rate",
                     "CO₂ Emissions, land-use": "co2_emissions_landuse_mt",
                     "Forest Loss (km²)": "forest_loss_km2"}
    an_label = an_col1.selectbox("Metric to check", list(an_metric_map))
    an_col = an_metric_map[an_label]
    threshold = an_col2.slider("Z-score threshold", 1.5, 3.5, 2.0, step=0.25)

    tmp = df[["country", "region", "year", an_col]].copy()
    grp = tmp.groupby("country")[an_col]
    tmp["z"] = (tmp[an_col] - grp.transform("mean")) / grp.transform("std")
    flagged = tmp.reindex(tmp.z.abs().sort_values(ascending=False).index)
    flagged = flagged[flagged.z.abs() >= threshold]

    st.metric("Anomalies found", len(flagged))
    if len(flagged):
        show = flagged.copy()
        show["Direction"] = show["z"].apply(lambda v: "Spike ↑" if v > 0 else "Drop ↓")
        show[an_col] = show[an_col].round(3)
        show["z"] = show["z"].round(2)
        show = show.rename(columns={"country": "Country", "region": "Region", "year": "Year",
                                    an_col: an_label, "z": "Z-score"})
        st.dataframe(show[["Country", "Region", "Year", an_label, "Z-score", "Direction"]],
                    hide_index=True, use_container_width=True)

        flag_countries = sorted(flagged.country.unique())
        flagged_country = st.selectbox("Plot a flagged country", flag_countries)
        cd = df[df.country == flagged_country].sort_values("year")
        fy = flagged[flagged.country == flagged_country]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cd.year, y=cd[an_col], mode="lines+markers", name=an_label,
                                 line=dict(color=SKY)))
        fig.add_trace(go.Scatter(x=fy.year, y=fy[an_col], mode="markers", name="Flagged year",
                                 marker=dict(color=CORAL, size=13, symbol="x")))
        fig.update_layout(title=f"{flagged_country}: {an_label} with flagged years", xaxis_title="Year",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(style(fig, 380), use_container_width=True)
    else:
        st.info("No years cross this threshold. Try lowering the z-score threshold.")

# ------------------------------------------------------------------ 8. insights
def describe(label, r):
    strength = "strong" if abs(r) >= .7 else "moderate" if abs(r) >= .4 else "weak"
    direction = "positive" if r > 0 else "negative"
    tail = ("higher deforestation rates tend to occur alongside higher values of this variable."
            if r > 0 else "higher deforestation rates tend to occur alongside lower values of this variable.")
    return f"a {strength} {direction} association with {label.lower()} — {tail}"


with tabs[7]:
    head("CORRELATION ANALYSIS", "What the relationships in the data suggest")
    st.markdown('<span class="caveat">Correlation shows association, not causation</span>', unsafe_allow_html=True)
    items = [("CO₂ Emissions", "co2_emissions_landuse_mt"), ("Species at Risk", "species_at_risk_count"),
             ("Biodiversity Index", "biodiversity_index"), ("Mining Activity", "mining_activity_index"),
             ("Road Density", "road_density_index"), ("Agricultural Expansion", "agricultural_expansion_pct"),
             ("Forest Area %", "forest_area_pct")]
    cols = st.columns(2)
    for i, (label, key) in enumerate(items):
        r = rate_corr[key]
        with cols[i % 2]:
            card(f'{label} <span class="r">r = {r:.3f}</span>',
                 f"Deforestation rate shows {describe(label, r)}")

    st.divider()
    head("ENVIRONMENTAL FACTORS", "The variables behind the analysis",
         "A short primer on each driver tracked in the dataset.")
    factors = [("🌾 Agricultural Expansion", "Land converted to cropland or pasture — a well-documented driver of tropical forest clearing."),
               ("⛏ Mining Activity", "Extraction that clears forest directly and opens access roads for further clearing."),
               ("🛣 Road Development", "New roads improve access to remote forest, historically preceding waves of land clearing."),
               ("👥 Population Density", "Denser populations raise demand for land, fuelwood, and infrastructure."),
               ("🌡 Climate / Temperature", "Precipitation and temperature anomalies shape forest resilience and fire risk."),
               ("🛡 Protected Areas", "Legally protected land is one of the few levers associated with slower biodiversity decline."),
               ("🌳 Forest Area", "The headline measure of forest cover as a percentage of total land area."),
               ("🦋 Biodiversity Index", "A composite score (baseline 100) tracking relative biodiversity health over time."),
               ("💨 CO₂ Emissions", "Emissions released specifically from land-use change, distinct from industrial sources.")]
    cols = st.columns(3)
    for i, (t, d) in enumerate(factors):
        with cols[i % 3]:
            card(t, d)

    st.divider()
    head("KEY INSIGHTS", "Patterns observed in this dataset")
    insights = [
        ("Deforestation and land-use CO₂ emissions", "co2_emissions_landuse_mt"),
        ("Deforestation and biodiversity index", "biodiversity_index"),
        ("Deforestation and species at risk", "species_at_risk_count"),
        ("Mining activity", "mining_activity_index"),
        ("Road density", "road_density_index"),
        ("Agricultural expansion", "agricultural_expansion_pct"),
    ]
    for title, key in insights:
        r = rate_corr[key]
        st.markdown(f'<div class="insight"><b>{title}</b> — r = {r:.2f}'
                    f'<p>{"Positive" if r > 0 else "Negative"} association '
                    f'({"strong" if abs(r) >= .7 else "moderate" if abs(r) >= .4 else "weak"}).</p></div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ 9. methodology
with tabs[8]:
    head("DATA SCIENCE METHODOLOGY", "How this project was built")
    steps = [("Data Collection", "Country-year records assembled across land use, climate, and biodiversity indicators."),
             ("Data Cleaning", "Checked for missing values, inconsistent units, and out-of-range figures."),
             ("Exploratory Data Analysis", f"Summary statistics and distribution checks across all {df.shape[1]} variables."),
             ("Statistical Analysis", "Averages, trends over time, and country/region comparisons."),
             ("Correlation Analysis", "Pairwise correlation coefficients between deforestation and its candidate drivers."),
             ("Geographic Analysis", "An interactive choropleth map to see how each metric is distributed and evolves by country."),
             ("Anomaly Detection", "Z-scores computed per country flag years that break unusually far from that country's own trend."),
             ("Trend Forecasting", "Linear trend fits extended forward per country as an illustrative projection."),
             ("Data Visualization", "Line, bar, scatter, map, and heatmap charts built with Plotly."),
             ("Interpretation", "Translating coefficients, trends, and flags into plain-language findings."),
             ("Environmental Insights", "Framing findings in terms relevant to conservation planning.")]
    for i, (t, d) in enumerate(steps, 1):
        st.markdown(f"**{i}. {t}**  \n{d}")

# ------------------------------------------------------------------ 10. conclusion
with tabs[9]:
    head("FROM DATA TO CONSERVATION", "Data-informed approaches to conservation")
    ideas = [("🛰 Forest Monitoring", "Remote sensing enables near-real-time tracking of canopy loss."),
             ("⏱ Early Detection", "Statistical models can flag unusual clearing patterns before they scale up."),
             ("🦜 Biodiversity Monitoring", "Ongoing species surveys keep the biodiversity index grounded in field data."),
             ("🗺 Protected-Area Planning", "Data can help prioritize where new protections would have the most impact."),
             ("🌾 Sustainable Agriculture", "Land-use planning can reduce the need for new agricultural clearing."),
             ("📈 Predictive Analytics", "Models trained on historical patterns can support proactive planning.")]
    cols = st.columns(3)
    for i, (t, d) in enumerate(ideas):
        with cols[i % 3]:
            card(t, d)

st.divider()
st.markdown("<div style='text-align:center; color:#6f9080;'>Deforestation &amp; Biodiversity Analytics · "
            "Data Science Project | Environmental Conservation<br>Shakti Kumaran (TYDS2627052)</div>",
            unsafe_allow_html=True)