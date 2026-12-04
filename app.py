"""Local, offline-first dashboard for the IVI Water Trends analysis library."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

# A browser dashboard must not create Tk/Qt GUI objects on worker threads.
matplotlib.use("Agg")

import pandas as pd
import plotly.express as px
import streamlit as st

import dashboard_backend as backend
import core_stack_reports as core_reports
from core_stack_ui import render_reports
from terrain_3d_ui import render_terrain
from ui_definitions import explain, result_definitions
from analysis_summaries import statistical_summary, overview_summary

from ivi_water import DataProcessor, ExportUtils, WaterTrendsVisualizer
from ivi_water.export_utils import sanitize_dataframe
from ivi_water.visualizer import SEASON_COLORS, SEASON_ORDER

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="IVI · Water Trends", layout="wide")
st.markdown("""<style>
.block-container {max-width:1400px; padding-top:2.2rem;}
h1,h2,h3 {letter-spacing:-.035em;}
[data-testid="stMetric"] {background:white; border:1px solid #dce7ec; border-radius:16px; padding:20px;}
[data-testid="stMetricLabel"] {color:#526d7a;}
[data-testid="stMetricValue"] {color:#087f8c;}
.page-header {background:transparent;color:#173340;padding:0 0 14px;border-bottom:1px solid #dce7ec;margin-bottom:18px;}
.page-header h1 {color:#264957;margin:0;font-size:1.35rem;font-weight:600;}
.page-header p {color:#526d7a;margin:4px 0 0;font-size:.9rem;max-width:850px;}

[data-baseweb="tab-list"] {gap:16px;}
</style>""", unsafe_allow_html=True)
st.markdown('''<header class="page-header"><h1>Surface water analysis</h1>
<p>Seasonal observations, watershed hydrology and intervention comparisons.</p></header>''', unsafe_allow_html=True)


def documentation():
    st.subheader("Documentation")
    st.write("This dashboard connects local CSV data to the repository’s Python analysis and Plotly charts. All processing takes place on the machine running the app.")
    with st.expander("1 · Start here", expanded=True):
        st.markdown("""1. Choose **Sample data** to inspect the demonstration dataset, or **CoRE Stack reports** for the saved Khed and Mawal observations without credentials.
2. Choose **Upload CSV** for your own water observations and optional NRM data.
3. Select locations, seasons and a year range in the sidebar.
4. Explore the charts, inspect the table, then download the filtered results.

NRM means **natural resource management**, such as farm ponds and check dams. The bundled example contains two locations across 2020–2022; it is demonstration data, not a verified field assessment. The Live API tab supports authenticated requests; choose Fetched API data afterward to analyze the results.""")
    with st.expander("2 · CSV format and validation", expanded=True):
        st.markdown("""**Water CSV** requires `location_id`, `year`, `season`, `water_area_ha`.
Optional columns include `water_body_count` and `data_quality`.

- `location_id`: a location identifier, such as `V001`.
- `year`: a whole calendar year.
- `season`: `perennial`, `winter`, `monsoon`, or `summer`.
- `water_area_ha`: nonnegative surface-water area in hectares (1 ha = 10,000 m²).

**Optional NRM CSV** requires `location_id`, `year`, `pond_presence` (0 or 1). It must have at most one row per location and year. Additional fields such as crop yield can be retained in the data table. Matching uses location and year; unmatched water observations remain available but are excluded from pond comparisons.

Uploads are limited to 20 MB each. The app rejects missing values in required fields, invalid years, unknown seasons, negative/nonfinite areas, duplicate water observations and duplicate NRM keys. It does not silently discard these records.""")
        st.code("location_id,year,season,water_area_ha,water_body_count\nV001,2022,monsoon,85.6,14", language="csv")
    with st.expander("3 · What the numbers and charts mean", expanded=True):
        st.markdown("""- **Mean observed area** averages the selected rows. It is not a unique land-area total.
- **Seasonal profile** averages area across selected locations for each year and season. Seasons are separate observations, not additive areas.
- **Location comparison** averages the selected seasons for each location and year.
- **Heatmap** uses the same location/year means; blank cells mean no observation.
- **Pond comparison** averages matched observations by year and pond presence. Missing NRM matches are excluded.

Sidebar filters apply to Overview, Analysis, Chart studio and Data & downloads. The CoRE Stack report tab has its own watershed, dataset and year controls. Uneven coverage can affect means: check the data table and observation counts before comparing groups. Perennial water and seasonal water may overlap, so their areas should not be added together. A pond comparison shows association, not a causal intervention effect; rainfall, baseline conditions and other differences can explain changes.""")
        st.markdown("""**CoRE Stack comparative analysis:** The report tab compares Khed and Mawal using native water-persistence classes. Persistent-water share = Kharif-Rabi-Zaid area / watershed area × 100. The period comparison uses the first and last three shared reported years in the chosen range; shorter ranges use equal, nonoverlapping windows. Change = (recent mean / baseline mean − 1) × 100. The indexed chart sets each watershed’s baseline mean to 100. The persistence ratio divides the Kharif-Rabi-Zaid extent by Kharif extent; it is not a volume or efficiency measurement.

The annual water-balance comparison uses shared explicit hydrology periods independently of the water-chart year slider. Original year conventions are not assumed to match. Percent changes with a zero baseline are undefined. These calculations describe differences and do not establish why a change occurred.""")
    with st.expander("4 · Python modules and functions"):
        st.write("The full feature map below lists every public class operation and its app destination. DataProcessor handles loading, matching, trends and summaries. WaterTrendsVisualizer builds charts and the illustrative 3D scene. ExportUtils produces tables and reports. CoREStackClient handles authenticated API requests and caching.")
        st.write("The dashboard_backend module connects these library calls to the UI and returns generated files from temporary directories. The overview adds separate season lines and location comparison lines, while Chart studio exposes the original visualizations.")
    with st.expander("5 · Running and exporting"):
        st.code("./run-dashboard.sh", language="bash")
        st.write("The launcher creates a virtual environment, installs the smaller frontend dependency list, and starts Streamlit at http://localhost:8501. The first run needs internet access to install packages. Later analysis with local data needs no API connection. Stop the server with Ctrl+C.")
        st.write("CSV and Excel downloads contain the filtered table, including matched NRM columns when supplied. Chart HTML preserves interactive charts offline. The PDF is the library’s statistical summary of the filtered data, not a causal impact assessment. Reports are generated only when requested. Original-library HTML exports use a Plotly CDN and need internet when opened; Overview and Studio HTML downloads bundle Plotly for offline viewing.")


def read_data(upload, sample):
    if upload is not None and upload.size > 20 * 1024 * 1024:
        raise ValueError("Each CSV must be no larger than 20 MB.")
    payload = upload.getvalue() if upload is not None else (ROOT / "data/sample" / sample).read_bytes()
    return backend.load_csv(payload)


def validate_water(df):
    required = ["location_id", "year", "season", "water_area_ha"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError("Water CSV is missing: " + ", ".join(sorted(missing)))
    if df.empty or df[required].isna().any().any():
        raise ValueError("Water data must contain rows and no missing required values.")
    df = df.copy()
    df["location_id"] = df.location_id.str.strip()
    df["season"] = df.season.astype(str).str.strip().str.lower()
    df["year"] = pd.to_numeric(df.year, errors="raise")
    df["water_area_ha"] = pd.to_numeric(df.water_area_ha, errors="raise")
    if not df.year.between(1900, 2100).all() or (df.year % 1 != 0).any():
        raise ValueError("Years must be whole numbers between 1900 and 2100.")
    if not df.season.isin(SEASON_ORDER).all():
        raise ValueError("Seasons must be perennial, winter, monsoon or summer.")
    if not df.water_area_ha.between(0, float("inf"), inclusive="left").all():
        raise ValueError("Water areas must be finite, nonnegative numbers.")
    if df.location_id.eq("").any() or df.duplicated(["location_id", "year", "season"]).any():
        raise ValueError("Location IDs cannot be blank; each location/year/season must be unique.")
    df["year"] = df.year.astype(int)
    return df


with st.sidebar:
    st.title("IVI Water Trends")
    st.caption("Surface water and watershed assessment")
    source = st.radio("Data source", ["Sample data", "CoRE Stack reports", "Upload CSV", "Fetched API data"])
    explain("Data source", source)
    water_upload = nrm_upload = None
    if source == "Upload CSV":
        water_upload = st.file_uploader("Water observations", type="csv")
        nrm_upload = st.file_uploader("NRM interventions (optional)", type="csv")
    elif source == "Sample data":
        st.caption("Bundled example · 2 locations · 2020–2022")
    elif source == "CoRE Stack reports":
        st.caption("Khed and Mawal · Published report data · 2017–2025")
    st.divider()

explore, analysis_tab, studio, report_tab, terrain_tab, data_tab, api_tab, docs = st.tabs(["Overview", "Analysis", "Chart studio", "CoRE Stack reports", "3D terrain", "Data & downloads", "Live API", "Documentation"])
with report_tab:
    render_reports()
with terrain_tab:
    render_terrain()
with docs:
    documentation()

with api_tab:
    st.subheader("CoRE Stack connection")
    st.caption("Requests run only when you press a button. Credentials stay in this browser session. Endpoint compatibility requires a real account to verify.")
    with st.form("api_connection"):
        api_url = st.text_input("API base URL", value="https://api.corestack.org/v1")
        api_key = st.text_input("API key", type="password")
        connect = st.form_submit_button("Connect")
    if connect:
        try:
            st.session_state.api_client = backend.CoREStackClient(api_key=api_key, base_url=api_url)
            st.success("Client configured. No remote request has been sent yet.")
        except Exception as exc:
            st.error(f"Could not configure client: {exc}")
    client = st.session_state.get("api_client")
    if client:
        action = st.selectbox("API operation", ["Spatial units", "Fetch observations", "Trends summary", "Elevation", "Cache information", "Clear cache"])
        explain("API operation", action)
        ids = st.text_input("Location IDs (comma-separated)", "V001,V002")
        c1, c2 = st.columns(2)
        api_start = c1.number_input("API start year", 1900, 2100, 2020)
        api_end = c2.number_input("API end year", 1900, 2100, 2022)
        unit = st.selectbox("Spatial unit type", ["village", "micro-watershed", "tehsil"])
        explain("Spatial unit type", unit)
        state = st.text_input("State filter (optional)")
        if st.button("Run API operation"):
            try:
                locations_api = [x.strip() for x in ids.split(",") if x.strip()]
                if action in ["Fetch observations", "Trends summary"] and api_start > api_end:
                    raise ValueError("Start year cannot exceed end year.")
                if action == "Spatial units":
                    result = client.get_spatial_units(unit, state or None)
                elif action == "Fetch observations":
                    result = DataProcessor().load_water_data_from_api(client, locations_api, api_start, api_end)
                    st.session_state.live_water = validate_water(result)
                elif action == "Trends summary":
                    result = client.get_water_trends_summary(locations_api, api_start, api_end)
                elif action == "Elevation":
                    if len(locations_api) != 1:
                        raise ValueError("Provide exactly one location ID for elevation.")
                    result = client.get_elevation_data(locations_api[0])
                elif action == "Cache information":
                    result = client.get_cache_info()
                else:
                    client.clear_cache()
                    result = {"status": "Cache cleared"}
                st.session_state.api_result = result
            except Exception as exc:
                st.error(f"API operation failed: {exc}")
        if "api_result" in st.session_state:
            result = st.session_state.api_result
            if isinstance(result, pd.DataFrame):
                st.dataframe(result, hide_index=True)
            else:
                st.json(result)
    else:
        st.info("Configure your API URL and key above to enable requests.")

# Documentation stays available even when an upload is incomplete or invalid.
try:
    if source == "Upload CSV" and water_upload is None:
        with explore:
            st.info("Upload a water CSV in the sidebar to begin. See Documentation for the format.")
        st.stop()
    if source == "CoRE Stack reports":
        water = validate_water(core_reports.water_dataframe(st.session_state.core_reports))
    elif source == "Fetched API data":
        if "live_water" not in st.session_state:
            with explore:
                st.info("Fetch observations in the Live API tab, then select this source.")
            st.stop()
        water = validate_water(st.session_state.live_water)
    else:
        water = validate_water(read_data(water_upload, "sample_water_data.csv"))
    nrm = None
    if source == "Sample data" or nrm_upload is not None:
        nrm = read_data(nrm_upload, "sample_nrm_data.csv")
        required = ["location_id", "year", "pond_presence"]
        if not set(required).issubset(nrm.columns) or nrm.empty:
            raise ValueError("NRM CSV needs location_id, year and pond_presence, with at least one row.")
        if nrm[required].isna().any().any():
            raise ValueError("NRM required fields cannot be empty.")
        nrm["location_id"] = nrm.location_id.str.strip()
        nrm["year"] = pd.to_numeric(nrm.year, errors="raise")
        nrm["pond_presence"] = pd.to_numeric(nrm.pond_presence, errors="raise")
        if (nrm.year % 1 != 0).any() or not nrm.year.between(1900, 2100).all():
            raise ValueError("NRM years must be whole numbers between 1900 and 2100.")
        if not nrm.pond_presence.isin([0, 1]).all() or nrm.location_id.eq("").any():
            raise ValueError("NRM pond_presence must be 0 or 1 and location IDs cannot be blank.")
        if nrm.duplicated(["location_id", "year"]).any():
            raise ValueError("NRM CSV must have one row per location/year.")
        overlap = (set(nrm.columns) & set(water.columns)) - {"location_id", "year"}
        if overlap:
            raise ValueError("NRM columns overlap water columns: " + ", ".join(sorted(overlap)))
        nrm["year"] = nrm.year.astype(int)
        nrm = backend.load_csv(nrm.to_csv(index=False).encode(), nrm=True)
except (ValueError, TypeError, pd.errors.ParserError, UnicodeError) as exc:
    with explore:
        st.error(f"Please check your CSV: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Data filters")
    locations = st.multiselect("Locations", sorted(water.location_id.unique()), default=sorted(water.location_id.unique()))
    seasons = st.multiselect("Seasons", [s for s in SEASON_ORDER if s in water.season.unique()], default=[s for s in SEASON_ORDER if s in water.season.unique()])
    years = sorted(water.year.unique())
    year_range = st.select_slider("Year range", options=years, value=(years[0], years[-1])) if len(years) > 1 else (years[0], years[0])
    st.caption("Filters apply to Overview, Analysis, Chart studio and Data & downloads. The report tab has separate controls.")

selected = water[water.location_id.isin(locations) & water.season.isin(seasons) & water.year.between(*year_range)]
if selected.empty:
    with explore:
        st.info("No observations match. Select at least one location and season, or widen the year range.")
    st.stop()
processor = DataProcessor(str(ROOT / "data"))
filtered = processor.merge_datasets(selected, nrm) if nrm is not None else selected
viz = WaterTrendsVisualizer(height=430)
figures = {}
view_signature = int(pd.util.hash_pandas_object(filtered, index=True).sum())


def chart(fig, key):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#173340", margin=dict(l=20,r=20,t=55,b=25))
    fig.update_xaxes(tickformat="d", dtick=1)
    st.plotly_chart(fig, width="stretch", key=key)
    figures[key] = fig


with explore:
    st.caption({"Sample data":"Sample dataset", "CoRE Stack reports":"Published CoRE Stack report data", "Upload CSV":"Uploaded observations", "Fetched API data":"API observations"}[source])
    if source == "CoRE Stack reports":
        st.info("Report classes are preserved in source_class. For library compatibility only: monsoon = Kharif, winter = Kharif-Rabi, summer = Kharif-Rabi-Zaid. These are overlapping persistence classes, not additive seasonal areas. Use the report tab for original labels and hydrology periods. No water-body counts or pond interventions are inferred.")
    a,b,c,d = st.columns(4)
    a.metric("Locations", f"{selected.location_id.nunique():,}")
    b.metric("Observations", f"{len(selected):,}")
    c.metric("Mean observed area", f"{selected.water_area_ha.mean():,.2f} ha")
    d.metric("Years covered", f"{selected.year.min()}–{selected.year.max()}")
    st.text(overview_summary(selected, backend.analysis(selected, "Water trends")))
    seasonal, comparison, intervention = st.tabs(["Seasonal patterns", "Compare locations", "Pond comparison"])
    with seasonal:
        st.subheader("Seasonal water area")
        st.caption("Mean observed area across selected locations. Seasons are shown separately because their areas may overlap.")
        seasonal_data = selected.groupby(["year", "season"], observed=True).water_area_ha.mean().reset_index()
        chart(px.line(seasonal_data, x="year", y="water_area_ha", color="season", markers=True,
                      color_discrete_map=SEASON_COLORS, category_orders={"season":SEASON_ORDER},
                      labels={"water_area_ha":"Mean water area (ha)", "year":"Year", "season":"Season"}), "seasonal")
    with comparison:
        st.subheader("Water area by location")
        annual = selected.groupby(["location_id", "year"], observed=True).water_area_ha.mean().reset_index()
        chart(px.line(annual, x="year", y="water_area_ha", color="location_id", markers=True,
                      labels={"water_area_ha":"Mean water area (ha)", "year":"Year", "location_id":"Location"}), "locations")
        chart(viz.create_trend_heatmap(selected, title="Mean observed water area (ha)"), "heatmap")
    with intervention:
        st.subheader("Observations with and without ponds")
        st.caption("Descriptive comparison only. These observations do not establish a causal intervention effect.")
        matched = filtered.dropna(subset=["pond_presence"]) if nrm is not None else pd.DataFrame()
        if matched.empty:
            st.info("Add an NRM CSV with matching location/year records to compare pond presence.")
        else:
            st.write(f"{len(matched):,} of {len(filtered):,} filtered observations have matching NRM data.")
            if matched.pond_presence.nunique() < 2:
                st.info("Only one pond-presence group is available in this selection.")
            chart(viz.create_comparison_line_plot(matched), "ponds")
            st.dataframe(matched.groupby("pond_presence").agg(observations=("water_area_ha","size"), locations=("location_id","nunique"), mean_area_ha=("water_area_ha","mean")), width="stretch")

with data_tab:
    st.subheader("Filtered observations")
    st.caption("Filtered water records, with NRM fields where matched. Preview and downloads use the same selection.")
    st.dataframe(filtered, hide_index=True, width="stretch")
    safe = sanitize_dataframe(filtered)
    c1,c2,c3 = st.columns(3)
    c1.download_button("Filtered CSV", safe.to_csv(index=False).encode("utf-8"), "water-trends.csv", "text/csv", width="stretch")
    excel = BytesIO()
    safe.to_excel(excel, index=False, engine="openpyxl")
    c2.download_button("Excel workbook", excel.getvalue(), "water-trends.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    if c3.button("Prepare PDF summary", width="stretch"):
        try:
            with TemporaryDirectory() as tmp:
                path = ExportUtils(output_dir=tmp).generate_summary_report(filtered, filename="water-summary")
                st.download_button("Download PDF summary", Path(path).read_bytes(), "water-summary.pdf", "application/pdf")
        except Exception as exc:
            st.error(f"Could not generate the summary: {exc}")
    st.divider()
    st.subheader("Chart export")
    choice = st.selectbox("Chart to download", list(figures))
    explain("Chart to download", choice)
    st.download_button("Interactive chart (HTML)", figures[choice].to_html(include_plotlyjs=True).encode("utf-8"), f"{choice}.html", "text/html")
    with st.expander("Download CSV templates"):
        for name in ("sample_water_data.csv", "sample_nrm_data.csv"):
            st.download_button(name, (ROOT / "data/sample" / name).read_bytes(), name, "text/csv")

with analysis_tab:
    st.subheader("Statistical analysis")
    st.caption("Calculations use the current filters. A trend slope requires at least two distinct years per location and season. Blank slopes indicate that a trend could not be estimated.")
    calculation = st.selectbox("Calculation", ["Water trends", "Seasonal summary", "Intervention statistics"])
    explain("Calculation", calculation)
    unavailable = backend.calculation_unavailable(filtered, calculation)
    if unavailable:
        st.info(unavailable)
    elif calculation == "Intervention statistics" and filtered.pond_presence.dropna().nunique() < 2:
        st.info("Only one pond-presence group is available. Group statistics can be shown, but a with/without comparison cannot be calculated.")
    if st.button("Calculate", disabled=bool(unavailable)):
        try:
            result = backend.analysis(filtered, calculation)
            st.text(statistical_summary(result, calculation))
            st.dataframe(result, width="stretch")
            st.markdown("**Result parameter definitions**")
            st.dataframe(pd.DataFrame(result_definitions(result.columns)), hide_index=True, width="stretch")
            st.download_button("Analysis CSV", sanitize_dataframe(result).to_csv(index=False).encode(), "analysis.csv", "text/csv")
        except Exception as exc:
            st.error(f"Cannot calculate this selection: {exc}")

with studio:
    st.subheader("Additional visualizations")
    kind = st.selectbox("Visualization", ["Seasonal stacked area", "Water body distribution", "Seasonal box plot", "Impact scatter", "Multi-location dashboard", "Illustrative 3D"])
    explain("Visualization", kind)
    impact_metrics = [c for c in filtered.select_dtypes(include="number").columns if c not in ["year", "pond_presence"]]
    impact_col = st.selectbox("Impact metric", impact_metrics, index=impact_metrics.index("crop_yield_ton_per_ha") if "crop_yield_ton_per_ha" in impact_metrics else 0)
    explain("Impact metric", impact_col)
    location_3d = st.selectbox("3D location", sorted(selected.location_id.unique()))
    explain("3D location", location_3d)
    if kind == "Seasonal stacked area":
        st.info("This is the original library chart. Seasonal areas may overlap; stacking does not represent unique water-covered land.")
    if kind == "Illustrative 3D":
        st.info("The existing library draws spheres at random positions, sized by water area. This is an illustrative scene, not terrain or a geographic reconstruction. Elevation responses are available in Live API but the renderer does not currently use them.")
        st.caption("Optional dependencies: requirements-frontend-extras.txt. The output is a standalone interactive HTML scene.")
    required_chart_columns = {"Water body distribution":{"water_body_count"}, "Multi-location dashboard":{"water_body_count"}, "Impact scatter":{"pond_presence", impact_col}}
    missing_chart_columns = required_chart_columns.get(kind, set()) - set(filtered.columns)
    if missing_chart_columns:
        st.info("This visualization needs fields not provided by the selected dataset: " + ", ".join(sorted(missing_chart_columns)) + ". Counts and intervention fields are not inferred from the reports.")
    if st.button("Create visualization", disabled=bool(missing_chart_columns)):
        try:
            if kind == "Illustrative 3D":
                content = backend.illustrative_3d(selected, location_3d)
                import streamlit.components.v1 as components
                components.html(content.decode(), height=550, scrolling=True)
                st.download_button("3D scene HTML", content, "illustrative-3d.html", "text/html")
            else:
                fig = backend.library_chart(filtered.copy(), kind, impact_col)
                st.plotly_chart(fig, width="stretch")
                st.session_state.studio_figure = fig
                st.session_state.studio_signature = view_signature
                st.download_button("Studio chart HTML", fig.to_html(include_plotlyjs=True).encode(), "studio-chart.html", "text/html")
        except Exception as exc:
            st.error(f"Cannot create this visualization: {exc}")

with data_tab:
    st.divider()
    st.subheader("Additional exports")
    operation = st.selectbox("Export operation", ["Data table", "Processed data", "PDF summary", "Short summary", "Detailed report ZIP", "Chart file", "Chart bundle ZIP"])
    explain("Export operation", operation)
    if operation in ["Data table", "Processed data"]:
        formats = ["csv", "excel", "parquet"] + (["json"] if operation == "Data table" else [])
    elif operation in ["Chart file", "Chart bundle ZIP"]:
        formats = ["html", "png", "svg", "pdf"]
    else:
        formats = ["automatic"]
    export_format = st.selectbox("Export format", formats)
    explain("Export format", export_format)
    export_figs = dict(figures)
    if "studio_figure" in st.session_state and st.session_state.get("studio_signature") == view_signature:
        export_figs["Current studio chart"] = st.session_state.studio_figure
    export_chart = st.selectbox("Chart for single-file export", list(export_figs))
    explain("Chart for single-file export", export_chart)
    st.caption("Static PNG/SVG/PDF charts require Kaleido and a Chrome/Chromium installation. HTML requires no extra renderer. ZIP reports include their linked files; extract before opening the index.")
    if st.button("Prepare library export"):
        try:
            chosen = list(figures.values()) if operation == "Chart bundle ZIP" else [export_figs[export_chart]]
            name, content = backend.export_file(filtered, operation, export_format, chosen)
            st.download_button("Download prepared export", content, name)
        except Exception as exc:
            st.error(f"Export failed: {exc}")

with docs:
    st.subheader("Full library feature map")
    st.caption("Every public class operation has an app destination below. Constructors, private helpers and convenience aliases are not separate features. Optional renderers need their dependencies; live requests need your credentials.")
    rows = [{"Library": cls, "Operation": method, "Available in": destination}
            for cls, methods in backend.FEATURES.items() for method, destination in methods.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("""**Additional workflows:** Analysis exposes trend slopes, seasonal summaries and intervention aggregates. Chart studio exposes the remaining original library charts. The export center provides JSON/Parquet, short text summaries, complete report ZIPs, static chart exports and chart bundles.

**Convenience aliases:** `load_sample_data` is represented by Sample data. `quick_seasonal_plot` and `quick_intervention_comparison` call the same visualizer operations exposed above. `quick_export` and `quick_summary` delegate to export operations. The module-level API functions delegate to the API client. Filename, terminal, credential-redaction and HTML-security helpers support these operations internally; they are not user-facing actions.

**Optional installation:** `./run-dashboard.sh --with-extras`. Kaleido static exports also need Chrome/Chromium. Restart Streamlit after installing 3D dependencies. The first 3D render can be slower because VTK initializes its graphics backend.

**Live API workflow:** Configure a base URL and key, fetch observations, then select Fetched API data in the sidebar. You can also discover spatial units, request trend summaries and elevation data, inspect the client cache, and clear it. No key is stored in `.env` by this app. Cache and fetched records persist only in your current Streamlit session.
""")
