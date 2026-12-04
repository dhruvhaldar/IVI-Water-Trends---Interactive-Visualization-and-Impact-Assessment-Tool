# IVI Water Trends

Analyze seasonal surface-water observations, compare CoRE Stack watershed
reports, and explore 3D terrain for Khed and Mawal. The Streamlit app supports
CSV uploads, statistical summaries, descriptive comparisons of NRM intervention
groups, and data and terrain exports. A Python library provides the underlying
analysis functions.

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

### Night mode

Open the app’s top-right menu, choose **Dark** (or **Settings → Appearance → Dark** on older versions).
Choose **Light** to switch back. Both appearances include matching page, sidebar,
widget and table colors. Plots use a palette readable on both backgrounds;
heatmaps use Cividis. Night-mode terrain uses lighter blue/yellow/red shades,
with original elevation values and color limits preserved. After changing
appearance, a widget interaction or page refresh updates the terrain scene styling.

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

![End-to-end workflow: four water sources feed validation, filtering, statistics and exports; independent report and terrain paths produce findings and exports for spreadsheet tools, browsers, QGIS and ParaView.](docs/diagrams/workflow.svg)

[Open the full-size diagram](docs/diagrams/workflow.svg) ·
[Editable Graphviz source](docs/diagrams/workflow.dot)

#### Inputs, processing and outputs

| Path | Input parameters | Processing | Outputs |
|---|---|---|---|
| Sample data | Bundled water and NRM CSVs | Load and validate demonstration records | Water observations and intervention data for analysis |
| CoRE reports | Saved Khed and Mawal reports; public refresh uses state, district, block and UID | Extract water-area classes; map library seasons and retain source labels | Published water observations for analysis |
| Upload CSV | Water CSV; optional NRM CSV | Validate columns, values, seasons and unique keys | Your observations and optional intervention data for analysis |
| Live API fetch | API base URL, key, location IDs, start and end years | Connect, fetch observations and retain them in the session; select **Fetched API data** | Returned water observations for analysis |
| Shared analysis | Locations, seasons, year range, calculation and chart options | Filter records; calculate trends and seasonal statistics; match optional NRM by location and year | Metrics, tables, charts, filtered data, statistical PDF and chart exports |
| Report explorer | Watershed, report section and comparison years | Normalize water extent by basin area; compare early/recent windows; align hydrology periods | Plain-language findings, charts, calculation tables and source downloads |
| 3D terrain | Watershed DEM and boundary; vertical scale, palette, lighting, color limits; optional threshold limits, rule and inversion | Remove nodata, clip to boundary, project to metres, build triangles, optionally filter cells and style view | Interactive terrain, HTML, original GeoTIFF, metadata and optional physical VTP mesh |

Invalid or missing inputs produce an explanation before analysis. Trend slopes
require multiple years; intervention comparisons require pond-presence data.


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

Overview includes a plain-language summary that follows the active filters.
After **Calculate**, Analysis describes the observed trends, seasonal means or
pond-group differences, including insufficient-data and interpretation limits.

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

### How the 3D terrain is made

The terrain is built from **georeferenced elevation data**, not reconstructed
from the PDF pictures or water-area tables. The supplied CoRE Stack reports
identify the watersheds and provide elevation summaries for comparison. Their
saved boundary geometry and the public CoRE Stack DEM service supply the spatial
inputs used below.

#### Direct terrain source links

These are the additional CoRE Stack datasets used to build the terrain. The DEM
was downloaded from the public elevation service; it was not extracted from the
PDF image. The boundary requests select the exact watershed by UID.

| Watershed | Report supplied as context | Elevation grid used | Watershed boundary used |
|---|---|---|---|
| Khed (`18_108086`) | [Published report](https://geoserver.core-stack.org/api/v1/generate_mws_report/?state=maharashtra&district=pune&block=khed&uid=18_108086) | [Download DEM GeoTIFF](https://geoserver.core-stack.org:8443/geoserver/dem/ows?service=WCS&version=1.0.0&request=GetCoverage&coverage=dem%3Apune_khed_dem_raster&CRS=EPSG%3A4326&BBOX=73.78557771%2C18.91188463%2C73.83253011%2C18.94913849&WIDTH=192&HEIGHT=192&FORMAT=GeoTIFF) | [Download boundary GeoJSON](https://geoserver.core-stack.org:8443/geoserver/mws_layers/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=mws_layers%3AdeltaG_well_depth_pune_khed&outputFormat=application%2Fjson&CQL_FILTER=uid%3D%2718_108086%27) |
| Mawal (`18_70700`) | [Published report](https://geoserver.core-stack.org/api/v1/generate_mws_report/?state=maharashtra&district=pune&block=mawal&uid=18_70700) | [Download DEM GeoTIFF](https://geoserver.core-stack.org:8443/geoserver/dem/ows?service=WCS&version=1.0.0&request=GetCoverage&coverage=dem%3Apune_mawal_dem_raster&CRS=EPSG%3A4326&BBOX=73.60232205%2C18.82915044%2C73.64523003%2C18.88203346&WIDTH=192&HEIGHT=192&FORMAT=GeoTIFF) | [Download boundary GeoJSON](https://geoserver.core-stack.org:8443/geoserver/mws_layers/ows?service=WFS&version=1.0.0&request=GetFeature&typeName=mws_layers%3AdeltaG_well_depth_pune_mawal&outputFormat=application%2Fjson&CQL_FILTER=uid%3D%2718_70700%27) |

Service discovery: [DEM WCS capabilities](https://geoserver.core-stack.org:8443/geoserver/dem/ows?service=WCS&version=1.0.0&request=GetCapabilities).
The DEM layers are `dem:pune_khed_dem_raster` and
`dem:pune_mawal_dem_raster`. The download links reproduce the bounded 192 × 192
requests recorded with the saved snapshots; live links require service availability.

For the exact files used locally, see [Khed DEM provenance](data/core_stack/khed_terrain.json),
[Mawal DEM provenance](data/core_stack/mawal_terrain.json), and the report/boundary
provenance inside [Khed](data/core_stack/khed.json) and
[Mawal](data/core_stack/mawal.json). Those records retain retrieval times and hashes
so a later live response can be distinguished from the original snapshot.

![Terrain pipeline: watershed boundary and WCS elevation data become a validated, clipped, projected triangle mesh, then a thresholded interactive scene or physical VTP export.](docs/diagrams/terrain-pipeline.svg)

[Open the full-size terrain diagram](docs/diagrams/terrain-pipeline.svg) ·
[Editable Graphviz source](docs/diagrams/terrain-pipeline.dot)

| Step | What happens |
|---|---|
| 1. Identify the watershed | Use the saved Khed (`18_108086`) or Mawal (`18_70700`) boundary in longitude/latitude, EPSG:4326. |
| 2. Obtain the DEM | Request a bounding-box subset from CoRE Stack's WCS layers `dem:pune_khed_dem_raster` or `dem:pune_mawal_dem_raster`, as a 192 × 192 GeoTIFF. Save it with its source URL, retrieval time and SHA-256 hash. The normal viewer loads these saved files locally. |
| 3. Check and mask | Verify the file hash and watershed UID. Rasterio checks the georeferenced single-band grid and removes missing/nonfinite elevations and pixels whose centres lie outside the watershed, including polygon holes. |
| 4. Convert coordinates | PyProj converts pixel-centre longitude/latitude to EPSG:32643, UTM zone 43N, so horizontal distances use metres. Subtract a stored origin from east/north coordinates for local X/Y; keep source elevation as Z. |
| 5. Build the surface | NumPy splits each complete four-corner grid cell into two triangles. Cells with invalid corners are omitted, and unused vertices are removed; gaps are not filled with invented elevations. |
| 6. Optionally threshold | Select whole triangles by their original elevations using the chosen limits, all/any-vertex or interval rule, and inversion. This changes the mesh selection before display scaling. |
| 7. Render | Plotly Mesh3d/WebGL displays the selected mesh in Streamlit. Palette, lighting and color limits affect appearance. Optional vertical exaggeration changes displayed relief; hover values and colors continue to use source elevations. |
| 8. Export | HTML saves the displayed scene. Optional PyVista/VTK export saves the selected mesh with physical, unexaggerated coordinates and `elevation_m`; add the stored UTM origin to local X/Y to recover projected coordinates. GeoTIFF download retains the original bounded raster. |

**Limits:** the requested grid is not proof of native DEM resolution. Boundary
clipping is approximate at pixel centres, and source vertical datum and survey
accuracy have not been independently established. Mawal's sampled maximum differs
from its report summary by about 5.14 m; both values remain visible. Water-area
records do not supply waterbody geometry, depth or stage, so the app does not
infer water surfaces, storage volume or flooding from this terrain.

Implementation: [terrain_3d.py](terrain_3d.py). Source checks and phase limits:
[3D implementation notes](docs/3d-phases.md).

### How GeoTIFF and VTP exports are produced

These are two representations of the terrain, with different export paths:

| Export | How it is produced | What it preserves | Suitable tool |
|---|---|---|---|
| `khed-dem.tif` / `mawal-dem.tif` | CoRE Stack's WCS returns a GeoTIFF for the requested bounding box and grid. The app saves those bytes and downloads the same raster; it does not convert the displayed mesh back to TIFF. | Original bounded elevation grid, georeferencing and nodata values. It is not the watershed-clipped or thresholded mesh. | **QGIS** for georeferenced raster inspection and mapping. |
| `khed-terrain.vtp` / `mawal-terrain.vtp` | The app converts the processed mesh into PyVista `PolyData`, then saves VTK XML PolyData. Each triangle's connectivity is encoded as `[3, vertex_a, vertex_b, vertex_c]`. | Selected physical points and triangles, original `elevation_m`, `origin_utm_m`, `horizontal_crs`, and threshold metadata when active. It excludes display exaggeration, palette and lighting. | **ParaView** for 3D inspection, scalar coloring and further mesh filtering. |

#### Saved files versus files generated on demand

The GeoServer Layer Preview lists the same raster layers used here, but its
**WMS GeoTIFF** preview is a map-rendering request. The app's source acquisition
used **WCS GetCoverage** to request numerical elevation coverage as GeoTIFF,
using the exact links above. The terrain was not generated from a preview image.

- **TIFF is an existing input:** `data/core_stack/khed_dem.tif` and
  `data/core_stack/mawal_dem.tif` were downloaded during data preparation and
  committed with provenance. Normal app runs read these local files; clicking
  **Download DEM subset (GeoTIFF)** serves the saved bytes, without a new service
  request or conversion from the mesh. Thresholds and display settings do not
  change this download.
- **VTP is generated on demand:** no prebuilt VTP is used by the terrain viewer.
  **Prepare VTK terrain mesh** converts the current physical mesh, including any
  active threshold selection, into a new VTP download. It is not an HTML-to-VTP
  conversion or a screenshot export.
- **HTML is generated from the current view:** the app serializes the Plotly
  scene, bundling Plotly JavaScript, colors, lighting and display exaggeration.
  This is separate from both the source TIFF and the physical VTP.

#### VTP generation, step by step

**Source of the mesh points:** the numerical elevation band in the saved
[Khed DEM](data/core_stack/khed_dem.tif) or
[Mawal DEM](data/core_stack/mawal_dem.tif), originally downloaded from the CoRE
Stack WCS links above. Each retained mesh point corresponds to a valid DEM
**pixel centre**; it is not extracted from the PDF, a rendered map image or a
water-area table. The boundary only determines which pixels are retained.

| Point component | Source and conversion |
|---|---|
| X | Pixel-centre longitude/latitude from the GeoTIFF's affine georeferencing, projected to UTM easting in metres, minus the stored easting origin. |
| Y | The same pixel centre projected to UTM northing in metres, minus the stored northing origin. |
| Z | The numerical elevation at that pixel in the GeoTIFF's first band, retained in source metres without display exaggeration. |

Rasterio reads the elevation values and georeferencing; PyProj converts the
horizontal coordinates; NumPy assembles the point array and triangle connections.
Only vertices used by complete valid cells remain. Thresholding can remove more
vertices/cells, but does not invent new point positions or interpolate new heights.
The server's requested output grid may itself be resampled; these are DEM grid
samples, not independently surveyed points. `read_mesh()` builds these points,
and `vtk_bytes()` writes them to VTP.

1. Read the saved DEM, mask invalid/outside pixels, project the pixel centres to
   metre coordinates and construct triangles as described above.
2. Apply any active elevation threshold and remap the retained vertices and
   triangle indices. Keep original source Z values; do not apply display
   exaggeration.
3. Pass the point array (`X`, `Y`, `Z`) and flattened face connectivity
   (`3, a, b, c` for each triangle) into `pyvista.PolyData(points, faces)`.
4. Attach `elevation_m` as point data, plus `origin_utm_m` and `horizontal_crs`
   as field data. When thresholding is active, include `threshold_json` with its
   limits, rule, inversion and retained/source triangle counts.
5. Call `surface.save(...)` to write VTK XML PolyData (`.vtp`) in a temporary
   directory. Read those file bytes into the app, then remove the temporary
   directory. The bytes are supplied to **Download physical terrain VTP** so
   the browser can save its own copy. No permanent generated VTP is stored in
   the repository by this operation.

The implementation is `vtk_bytes()` in [terrain_3d.py](terrain_3d.py), called
by the terrain tab when preparation is requested. TIFF, VTP and HTML are separate
downloads; preparing VTP does not create a new TIFF.

**GeoTIFF in QGIS:** choose **Download DEM subset (GeoTIFF)** in the terrain tab,
then add the `.tif` as a raster layer in QGIS. Inspect its CRS, nodata and elevation
values, or choose a single-band pseudocolor style. The file remains a rectangular
bounding-box subset, so elevations outside the watershed can still be present.
QGIS supports GeoTIFF as a raster input; see its
[data-loading documentation](https://docs.qgis.org/4.4/en/docs/user_manual/managing_data_source/opening_data.html).

**VTP in ParaView:** launch the app with `./run-dashboard.sh --with-extras`,
select the watershed and optional threshold, click **Prepare VTK terrain mesh**,
then **Download physical terrain VTP**. Open the `.vtp` in ParaView and click
**Apply**. Choose `elevation_m` for scalar coloring and rescale the color range if
needed. ParaView's
[XML PolyData reader](https://www.paraview.org/paraview-docs/v5.13.0/python/paraview.simple.XMLPolyDataReader.html)
supports `.vtp` files. The file is already a terrain surface, so elevation warping
is not needed to create its relief.

VTP X/Y values are local metre coordinates. To align the surface with other
geographic datasets, add `origin_utm_m` to X/Y and interpret them in the stored
`horizontal_crs` (EPSG:32643). These field-data entries record the reference;
they do not automatically place the mesh on a GIS map. Z is the original source
elevation, with vertical datum still unverified. A thresholded VTP contains only
the retained cells; disable thresholding before export for the full clipped mesh.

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

## Terms glossary

### Water and watershed terms

| Term | Meaning in this app |
|---|---|
| CoRE Stack | The source platform for the bundled watershed reports, boundaries and elevation data. The public report adapter and authenticated API client are separate integrations. |
| Watershed / micro-watershed (MWS) | A drainage area contributing runoff to a common outlet. The app uses the boundary supplied by the source. |
| UID / location ID | Identifier used to select and group a watershed or location, such as `18_108086`. It is not a village name. |
| Surface-water extent | Area covered by water in an observation; it does not describe water depth or stored volume. |
| Hectare (ha) | Area unit: 1 ha = 10,000 square metres. Water-area fields use hectares. |
| Kharif, Rabi and Zaid | Source seasonal labels broadly associated with monsoon, winter and summer cropping periods. Exact dates depend on the source. |
| Water-persistence class | A source category describing seasonal persistence of water: Kharif, Kharif-Rabi or Kharif-Rabi-Zaid. These classes overlap and must not be summed as unique water area. |
| NRM | Natural resource management, including interventions such as farm ponds and check dams. |
| Pond presence | Supplied binary indicator: `1` means present and `0` means absent. A missing record is not treated as absence. |
| Precipitation | Water arriving as rainfall or other precipitation, reported here as a depth in millimetres. |
| Evapotranspiration (ET) | Water transferred to the atmosphere through evaporation and plant transpiration. |
| Runoff | Water flowing over or through the landscape toward drainage channels; the report expresses this as a depth in millimetres. |
| Modelled water balance | In these reports, precipitation minus evapotranspiration and runoff. It excludes lateral flows and is not a measured groundwater level. |
| Hydrology period | Explicit interval attached to a hydrological value, such as `2017_2018` or a fortnight. It is kept distinct from water-area year labels. |

### Analysis terms

| Term | Meaning in this app |
|---|---|
| Observation | One water-area record for a location, reported year and season. |
| Filter | A selection of locations, seasons or years used to restrict the observations being analyzed. |
| Mean / median | The arithmetic average / middle value of the selected observations. |
| Standard deviation | Measure of how widely observations vary around their mean; the statistical summaries use the sample standard deviation. |
| Coefficient of variation (CV) | Sample standard deviation divided by the mean, with no units. The library represents undefined ratios as zero, so also inspect the mean and record count. |
| Trend slope | Fitted change in water area per year, in ha/year. It requires at least two distinct years and does not explain the cause of change. |
| Data completeness | Number of distinct observed years divided by the inclusive year range. Full coverage does not guarantee measurement accuracy. |
| Normalized water extent | Water area divided by watershed area, expressed as a percentage, allowing comparison between differently sized basins. |
| Baseline / indexed change | A reference period / a series rescaled so its baseline mean is 100. It shows relative change rather than hectares. |
| Relative change (%) | Difference from a reference value divided by that reference, multiplied by 100. A zero reference makes this undefined. |
| Percentage point | Difference between two percentages: a change from 10% to 15% is 5 percentage points, or a 50% relative increase. |
| Intervention comparison | Descriptive comparison of matched pond-present and pond-absent records. A group difference alone does not establish a causal effect. |
| Missing value / nodata | An unavailable observation or raster value. It is excluded where appropriate rather than assumed to be zero. |

### Terrain, data and export terms

| Term | Meaning in this app |
|---|---|
| DEM | Digital elevation model: a grid of terrain elevations used to construct the 3D surface. |
| Raster / pixel | A grid-based dataset / one grid cell. A finer requested grid does not necessarily provide more source detail. |
| CRS / projection | Coordinate reference system / conversion to another coordinate system. Terrain coordinates are projected to metres for physical horizontal distances. |
| Mesh / vertex / triangle | A connected surface / one point on that surface / a three-vertex surface cell. |
| Boundary clipping | Keeping terrain within the watershed outline. This app approximates it using pixel centres and removes incomplete cells. |
| Elevation threshold | Filter retaining whole triangles according to original elevation limits. It does not cut triangles along an interpolated contour or simulate flooding. |
| All vertices / any vertex | Threshold rules requiring every triangle vertex / at least one vertex to satisfy the limits. The latter can retain vertices outside the limits. |
| Interval intersection | Threshold rule keeping a triangle when its minimum-to-maximum elevation interval overlaps the selected interval. |
| Invert | Retain cells rejected by the threshold rule and remove cells that rule would retain. |
| Colormap / color range | Mapping elevations to colors / elevation limits used by that mapping. Changing colors does not filter terrain. |
| Vertical exaggeration | Display multiplier for terrain relief. At 1×, horizontal and vertical scales preserve physical proportions; source elevation values and VTP exports remain unchanged. |
| Plotly / PyVista / VTK | Plotly renders the browser terrain; PyVista provides optional VTK mesh export; VTK is the underlying scientific visualization toolkit and format family. |
| GeoTIFF / VTP | Georeferenced raster file containing the DEM / VTK polygonal surface file containing the physical terrain mesh. |
| API / API key | Programmatic service interface / credential used by the authenticated client. Public report refreshes do not require that key. |
| WFS / WCS | Web Feature Service for vector features such as boundaries / Web Coverage Service for gridded data such as the DEM. |
| CSV / JSON / Parquet | Tabular text / structured records / typed columnar data formats used for inputs or exports. |
| Snapshot / provenance | A saved source response / its traceable origin, including URLs, retrieval timestamps and hashes. |
| Session / cache | Current app connection and its retained state / stored responses reused by the session's API client. These do not replace the versioned snapshots. |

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
