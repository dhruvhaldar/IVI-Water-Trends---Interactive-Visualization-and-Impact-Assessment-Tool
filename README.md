# IVI Water Trends

The original project title is **Interactive Visualization and Impact Assessment
Tool**. "IVI" appears to be the project's shorthand for *Interactive Visualization
and Impact*; the initial README and package metadata provide that expanded title
but do not document a separate formal acronym definition.

A local Streamlit frontend and Python analysis library for seasonal surface-water
observations, CoRE Stack watershed reports, and descriptive NRM intervention
comparisons. The app includes Khed and Mawal report data, comparative findings,
and a real DEM-based terrain viewer.

## Run the frontend

From the repository folder:

```bash
./run-dashboard.sh
```

Open [http://localhost:8501](http://localhost:8501). Stop the server with **Ctrl+C**.

The launcher creates `.venv`, installs `requirements-frontend.txt`, and starts
Streamlit. It uses `uv` when available, otherwise Python with `venv` and `pip`.
Python **3.12** is recommended; `uv` creates a Python 3.12 environment automatically.
The first installation needs internet access. No package installation with
`pip install -e .` is needed to run the frontend from this checkout.

For a fresh checkout:

```bash
git clone https://github.com/dhruvhaldar/IVI-Water-Trends---Interactive-Visualization-and-Impact-Assessment-Tool.git
cd IVI-Water-Trends---Interactive-Visualization-and-Impact-Assessment-Tool
./run-dashboard.sh
```

### Optional VTK and static chart exports

```bash
./run-dashboard.sh --with-extras
```

This also installs PyVista/VTK/Trame and Kaleido from
`requirements-frontend-extras.txt`. VTK terrain mesh export uses PyVista.
Static PNG/SVG/PDF **chart** exports require an installed Chrome/Chromium browser.
The standard terrain view, interactive HTML exports, GeoTIFF downloads, data
exports and PDF statistical summaries work with the normal frontend installation.

### Start without checking dependencies again

After a successful installation:

```bash
.venv/bin/python -m streamlit run app.py
```

For another port:

```bash
./run-dashboard.sh --server.port 8502
```

Open [http://localhost:8502](http://localhost:8502) for that command. The default
configuration binds the app to `127.0.0.1` for local access.

### Manual installation

Linux/macOS, using Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-frontend.txt
.venv/bin/python -m streamlit run app.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The Bash launcher is for Linux/macOS; the Windows commands are the manual
alternative. Python and its virtual-environment support must be available.

## Using the app

Choose a **Data source** in the sidebar:

- **Sample data:** bundled demonstration observations; no API key needed.
- **CoRE Stack reports:** 54 published water-area observations for Khed
  (`18_108086`) and Mawal (`18_70700`), Pune, Maharashtra, with source year labels
  2017-2025. No API key needed.
- **Upload CSV:** water observations and an optional NRM intervention file,
  up to 20 MB each.
- **Fetched API data:** observations retrieved in the Live API tab during the
  current session.

The location, season and year filters apply to **Overview**, **Analysis**,
**Chart studio** and **Data & downloads**. **CoRE Stack reports** and **3D terrain**
have their own controls. Dropdown explanations change with the selected option.

| Tab | Purpose |
|---|---|
| Overview | Filtered metrics, seasonal patterns, location comparisons, heatmap and pond-presence comparisons when NRM data are available. |
| Analysis | Water trends, seasonal statistics and intervention-group statistics, with definitions for every result column. |
| Chart studio | Original library charts and a clearly labeled legacy illustrative 3D demonstration. |
| CoRE Stack reports | Computed comparative findings, native water classes, annual/fortnightly hydrology, cropping, drought, village works, actual boundaries and provenance. |
| 3D terrain | Real watershed-clipped DEM terrain for Khed and Mawal; only Phase 0 and Phase 1 are implemented. |
| Data & downloads | Filtered CSV/Excel, PDF summaries, chart HTML, JSON/Parquet, short summaries, report ZIPs and chart exports. |
| Live API | A session-specific authenticated client for spatial units, observations, remote summaries, elevation and cache controls. |
| Documentation | Data formats, formulas, interpretation, library functions and the public-method feature map. |

### End-to-end workflow

The four sidebar sources feed the same water-analysis workflow. The report and
terrain tabs have separate controls and remain available regardless of the
selected sidebar source.

```mermaid
flowchart TD
    Start([Start: run-dashboard.sh and open localhost:8501]) --> Source{Choose sidebar data source}

    Source --> Sample["Sample data<br/>Inputs: bundled water and NRM CSVs"]
    Source --> Core["CoRE Stack reports<br/>Inputs: saved Khed and Mawal reports<br/>Optional public refresh: state, district, block, UID"]
    Source --> Upload["Upload CSV<br/>Inputs: water observations CSV<br/>Optional NRM intervention CSV"]
    Source --> API["Fetched API data<br/>Live API inputs: base URL, API key,<br/>location IDs, start and end years"]
    API --> Fetch["Connect and run Fetch observations<br/>Keep returned observations in this session<br/>Select Fetched API data in sidebar"]
    Core --> Adapt["Extract native water-area classes<br/>Map to library seasons; retain source labels"]
    Sample --> Validate
    Upload --> Validate
    Fetch --> Validate
    Adapt --> Validate
    Validate{"Validate required columns, values,<br/>seasons and unique observation keys"}
    Validate -->|Invalid or missing input| Fix["Show explanation<br/>Correct CSV or fetch observations"]
    Fix --> Source
    Validate -->|Valid| Filters["Inputs: locations, seasons, year range<br/>Apply filters to water observations"]
    Filters --> Compute["Choose calculation and chart parameters<br/>Calculate trends and seasonal statistics<br/>Match optional NRM by location and year"]
    Compute --> Results["Outputs: metrics, tables and charts<br/>Intervention comparisons require pond data<br/>Trend slopes require multiple years"]
    Results --> Downloads["Outputs: filtered data, statistical PDF,<br/>chart HTML and other supported exports"]

    Start --> Reports["CoRE Stack reports tab - independent controls<br/>Inputs: watershed, report section, comparison years"]
    Core -.-> Reports
    Reports --> ReportProcess["Read report tables and boundaries<br/>Normalize water extent by watershed area<br/>Compare early and recent windows<br/>Align labelled hydrology periods"]
    ReportProcess --> ReportOut["Outputs: plain-language findings,<br/>comparison charts, calculation tables,<br/>report data and source downloads"]

    Start --> Terrain["3D terrain tab - independent controls<br/>Inputs: Khed or Mawal saved DEM and boundary,<br/>vertical scale, palette, lighting, color limits,<br/>optional elevation thresholds and cell rule"]
    Terrain --> TerrainProcess["Mask DEM to watershed and remove nodata<br/>Project coordinates to metres; build triangles<br/>Optionally filter cells by source elevation<br/>Apply display colors and vertical scale"]
    TerrainProcess --> TerrainOut["Outputs: interactive 3D terrain, HTML scene,<br/>original GeoTIFF, metadata,<br/>optional physical VTP mesh"]

    Downloads --> End([Inspect findings and export results])
    ReportOut --> End
    TerrainOut --> End
```

**CSV parameters:** water data require `location_id`, `year`, `season` and
`water_area_ha`; optional NRM data require `location_id`, `year` and
`pond_presence`. Validation rules and examples are below. The sample path includes
NRM data; the published report path does not supply pond-presence observations.
The authenticated API path requires a compatible service and valid credentials;
it is separate from the public report refresh. Other Live API operations display
spatial units, remote summaries, elevation or cache information directly in that
tab rather than becoming water observations.

**Terrain parameters:** threshold limits use original elevations in metres.
Between/above/below methods, triangle-selection rules and inversion control which
cells remain. Color limits change colors; vertical scale changes display relief.
HTML follows the displayed scene, VTP preserves physical coordinates and source
elevations, and the GeoTIFF remains the original bounded DEM. Elevation filtering
does not calculate flooding. Report classes overlap and must not be added together
as unique water area.

### Comparative findings

In **CoRE Stack reports**, select **Comparative findings** to compare the two
watersheds using:

- Persistent water as a percentage of watershed area.
- Equal, nonoverlapping early and recent time windows, with an adjustable year range.
- Relative changes indexed to each watershed's baseline mean of 100.
- Ratios between the longest-persistence class and Kharif extent.
- Paired modelled water-balance curves on matching, explicit hydrology periods.

The app generates plain-language findings, calculation tables and downloadable
findings. These calculations add comparisons beyond viewing the reports
individually; they do not establish the causes of the differences.

The saved report and DEM snapshots support local analysis without a live service.
Public report refreshes and map background tiles need internet access. A refresh
updates the current session, not the versioned snapshots.

### Real 3D terrain: Phases 0 and 1

Select **3D terrain** to rotate and zoom the real DEM, inspect elevation colors
and hover values, and adjust vertical exaggeration. The default **1x** preserves
physical proportions. Display exaggeration does not alter source elevations or
physical VTK mesh exports.

Optional **elevation thresholding** filters whole terrain triangles by original
height: between limits, at/below an upper limit, or at/above a lower limit. Choose
all vertices, any vertex, or elevation-interval intersection, and optionally invert
the selection. Thresholding changes the displayed/exported mesh; color-range limits
only recolor it. Empty selections are explained, and the original GeoTIFF remains
available. Thresholding by elevation is not an inundation or flood simulation.

Available downloads are an interactive HTML scene, the bounded DEM GeoTIFF,
source metadata and an optional VTK `.vtp` terrain mesh. Source checks, projection,
clipping limits and the unresolved Mawal DEM/report maximum-elevation difference
are documented in the app.

Waterbody overlays, temporal 3D scenes and simulations are **later phases and are
not implemented**. The old random-sphere demonstration in Chart studio is not
geographic terrain. See [the phased 3D plan](docs/3d-phases.md).

## Input CSV formats

Water CSV, required columns:

```csv
location_id,year,season,water_area_ha
V001,2020,monsoon,78.9
V001,2020,winter,32.1
```

Supported season labels are `perennial`, `winter`, `monsoon` and `summer`.
Optional columns include `water_body_count` and `data_quality`. Each
location/year/season combination must be unique. Required fields cannot be blank;
years must be whole numbers from 1900 to 2100 and water areas must be finite and
nonnegative. Areas are in hectares: **1 ha = 10,000 m²**.

Optional NRM CSV:

```csv
location_id,year,pond_presence,crop_yield_ton_per_ha
V001,2020,1,2.8
V002,2020,0,1.9
```

`location_id`, `year` and `pond_presence` are required for the dashboard's NRM
upload. Pond presence is 0 or 1; each location/year key must be unique. Matching
uses location and year. Unmatched records are excluded from intervention
statistics. If pond presence is unavailable, the app explains the requirement
before calculation; water trends and seasonal summaries remain available.

## Interpretation and data limits

- The CoRE Stack water classes are `Kharif`, `Kharif-Rabi` and
  `Kharif-Rabi-Zaid`. They overlap and must not be summed as unique water area.
  For library compatibility, their `season` labels map to `monsoon`, `winter`
  and `summer`; the native `source_class` and original year label are preserved.
- Water-area observations describe extent, not storage volume, water level,
  waterbody location or measured groundwater recovery.
- Annual modelled balance is precipitation minus evapotranspiration and runoff.
  The source does not include lateral flows; the values are not measured well levels.
- Report snapshots do not provide water-body counts, pond IDs or construction
  dates. Village work totals cannot supply those fields or establish intervention effects.
- Source water-year labels are not silently calendar-joined to the separately
  labeled annual hydrology periods. Missing values are not treated as observed zeros.
- Trend slopes require at least two distinct years per group. Undefined slopes
  are shown as missing. Coverage uses the inclusive year range; output definitions
  identify the library's conventions for other parameters.

See [the source inventory and integration notes](docs/core-stack-data.md) for
report URLs, PDF page references, extraction methods, units and known limitations.

## API and command-line use

The public report adapter is separate from the older authenticated
`CoREStackClient`. The **Live API** tab requires a valid API URL and key;
compatibility with that service requires account-specific verification. Credentials
entered there are not written to `.env` by the app.

For command-line help after installing the frontend requirements:

```bash
.venv/bin/python -m ivi_water.cli --help
```

For the broader CLI/notebook development environment, use `requirements.txt`
and `pip install -e .` in your chosen virtual environment. That installation
includes optional and developer packages beyond the minimal frontend requirements.
The `.env.example` file documents environment-variable configuration for library
and CLI workflows.

## Repository structure

```text
app.py                       Streamlit application
run-dashboard.sh             Frontend launcher
requirements-frontend.txt     Normal frontend dependencies
requirements-frontend-extras.txt  Optional rendering dependencies
.streamlit/config.toml       Local server and theme configuration
dashboard_backend.py         Library operations and generated downloads
core_stack_reports.py        Public report/WFS adapter and snapshot loading
core_stack_analysis.py       Comparative findings and normalized calculations
core_stack_ui.py             Report-specific views
terrain_3d.py                DEM loading, projected mesh and VTK export
terrain_3d_ui.py             Phase 0 checks and Phase 1 terrain controls
ui_definitions.py            Selection and calculation parameter definitions
ivi_water/                   API, data processing, visualization, export and CLI library
data/sample/                 Demonstration CSV files
data/core_stack/             Public report/DEM snapshots and provenance
docs/                        Integration notes and phased 3D plan
tests/                       Library, adapter, calculation, terrain and UI tests
```

The frontend is maintained on `main`. An earlier basic Streamlit frontend also
exists on `origin/dev`; it was inspected without merging that branch.

## Tests

Install pytest in the project environment if it is not already available:

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests/ -q
```

Tests use saved fixtures rather than live API calls. The VTK export test requires
PyVista and is skipped if the optional dependency is unavailable. Test plotting
uses a headless Matplotlib backend.

## License

The project code is licensed under the [MIT License](LICENSE). CoRE Stack source
links and retrieval provenance accompany the bundled public data snapshots.
