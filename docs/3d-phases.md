# Phased 3D watershed support

Only Phase 0 and Phase 1 are implemented. Later phases below are a plan, not a
claim of functionality or authorization to continue them.

## Phase 0 - feasibility, data checks and architecture (complete)

### Available inputs

- Real Khed and Mawal watershed Polygon/MultiPolygon boundaries in EPSG:4326,
  already stored with the report snapshots.
- CoRE Stack's public WCS 1.0.0 service at
  `https://geoserver.core-stack.org:8443/geoserver/dem/ows`.
  Its GetCapabilities response advertises `dem:pune_khed_dem_raster` and
  `dem:pune_mawal_dem_raster`; DescribeCoverage advertises GeoTIFF and EPSG:4326.
- GetCoverage requests were successfully tested for both watershed bounding boxes.
  Each request is limited to a 192 x 192 grid and the existing 4 MB response cap.
- GeoTIFF snapshots and source metadata are saved in `data/core_stack/`.
  Their checksums are verified before use. The original source URLs and retrieval
  times are retained in the metadata downloads.
- Elevation units are metres according to the report legend. Vertical datum,
  survey accuracy and the source raster's effective native resolution have not
  been independently established. Output-grid spacing is reported explicitly;
  requesting more samples does not create new source detail.

### Choice of rendering approach

The existing app already has Plotly/WebGL and optional PyVista/VTK. Phase 1 uses
one explicitly constructed triangle mesh for both browser display and scientific
export:

- Rasterio reads the GeoTIFF and masks nodata and watershed-exterior pixel centers.
- PyProj transforms coordinates to EPSG:32643 (UTM zone 43N) using longitude-first
  inputs. This gives horizontal metre units that match vertical metre units.
- NumPy constructs triangles only where all four pixel-center corners of a cell
  are valid. Holes and nodata gaps are not filled or bridged.
- Plotly Mesh3d displays those exact points/triangles in the existing Streamlit
  frontend. It supports browser rotation, zoom and elevation hover without a new
  JavaScript build, server-side OpenGL context or extra frontend service.
- PyVista creates VTK PolyData from the same physical points and triangles for
  optional `.vtp` export. The existing `--with-extras` install enables it.

A separate Three.js application is feasible but would duplicate build/deployment
work for this phase. A Trame/vtk.js viewer could replace the presentation layer
later if scientific interaction needs exceed Plotly. No new server is required.
The old random-sphere PyVista example remains explicitly labeled as a legacy,
non-geographic demonstration; the new terrain tab never uses it.

### Source checks and limitations

Khed's clipped sampled range is 601.00 to 795.52002 m, agreeing with the PDF/report
summary to rounding. Mawal's is 613.50 to 1140.64001 m. The report table gives a
maximum of 1135.50 m for Mawal: an unresolved difference of approximately 5.14 m.
Neither value is silently adjusted. The UI shows the comparison and caveat.
Clipping, grid resampling or source versions may differ, but the cause has not
been verified. This is a terrain visualization, not a surveyed engineering model.

Polygon-edge clipping is approximate at the pixel-center grid. Cells with any
invalid corner are removed, so fine boundary details and thin fragments can be
lost. No invented elevations are used to fill gaps. Local XY coordinates subtract
the stored UTM origin for numerical stability; Z retains source elevation.

## Phase 1 - real DEM terrain viewer (complete)

Available in the **3D terrain** tab:

- Select Khed or Mawal, with the actual watershed/DEM identity shown.
- Rotate and zoom the watershed-clipped elevation mesh.
- Read original elevations in hover labels and the color scale.
- Default 1x vertical scaling preserves physical proportions. Optional 1-5x
  exaggeration scales only display relief around the sampled minimum elevation.
  The UI labels exaggerated Z, while hover/color values remain original metres.
- Inspect sampled minimum, maximum, relief and output-grid spacing.
- Export a standalone interactive HTML scene, the original GeoTIFF and provenance.
- Export a physical, unexaggerated VTK `.vtp` mesh using PyVista. It includes
  `elevation_m`, `origin_utm_m` and `horizontal_crs` fields; add the origin to the
  local X/Y points to recover projected coordinates.
- Inspect Phase 0 data checks and the later-phase boundary in the app.

This phase does not place water on terrain. Reported water area in hectares does
not identify waterbody coordinates, depths, stages, bank geometry or bathymetry.
No water surfaces, floods, flow simulations or storage volumes are inferred.

### Phase 1 validation

Tests check saved DEM checksums/identity, bounds and finite elevations, polygon
holes and nodata removal, metre-based projection, triangle connectivity/orientation,
physical VTK export, display-only exaggeration and both watershed UI selections.
A small synthetic planar raster is used only as a test fixture; it is never shown
as a real watershed. Existing regression tests remain required.

## Later phases - not implemented

| Phase | Scope | Data/validation gate |
|---|---|---|
| 2 | Actual waterbody and drainage overlays | Verify feature geometries, IDs, CRS, intersections and source attributes; no random water placement. |
| 3 | Temporal land/water overlays and linked comparisons | Establish year conventions and coverage; use actual time-specific georeferenced observations. |
| 4 | Hydrological/hydraulic scenarios | Obtain model inputs, boundary conditions, resolution requirements and calibration/validation evidence; distinguish simulations from observations. |

## Calculation descriptions and the missing-NRM guard

The same revision adds selection-specific explanations to app dropdowns and a
column-by-column definition table for calculation outputs. Intervention statistics
are disabled before execution when `pond_presence` is absent or has no valid
matched rows. The message explains the required NRM input and available alternatives.
The backend raises a descriptive ValueError rather than a missing-column KeyError.

Trend slopes with insufficient observations or constant year labels are shown as
missing instead of the library's zero placeholder. Seasonal-summary completeness
uses distinct years divided by the inclusive year count (`max - min + 1`), so full
coverage is 1 rather than values above 1. Undefined CV ratios retain the library's
0 convention, which the parameter definitions state explicitly.

### Terrain display controls

The elevation view defaults to a blue-yellow-red map instead of the original
Earth palette. Viridis, Cividis and the original palette are selectable. The
blue-yellow-red map is a contrast alternative, not a claim to reproduce a named
ParaView transfer-function preset. Palette changes do not add DEM resolution.

Relief shading uses directional lighting to emphasize landform; uniform lighting
shows the scalar colors directly. Optional elevation color limits let users focus
contrast within a smaller physical range. Values outside the limits saturate at
the end colors; hover values and the mesh remain unchanged. The full source range
is the default. The HTML download uses the displayed palette, limits, lighting
and vertical scale. VTK export retains physical geometry and original elevation.

### Elevation thresholding

Thresholding selects complete triangles from the existing Phase 1 mesh using
original vertex elevations in metres, before display exaggeration. It does not
slice triangles at the threshold surface, add new vertices, or model flooding.
The between range is inclusive. At/below and at/above modes use the full source
minimum or maximum for the other bound.

Triangle-selection rules follow point-scalar, whole-cell threshold semantics:

- **All vertices:** all three vertices satisfy the limits (the screenshot's
  All Scalars setting).
- **Any vertex:** at least one vertex satisfies the limits; other vertices in
  the retained triangle can lie outside them.
- **Elevation interval intersects:** the triangle's minimum-to-maximum scalar
  interval intersects the requested interval, even without an in-range vertex.
- **Invert:** complement the final triangle-selection decision.

The NumPy implementation is checked against
[PyVista/VTK threshold behavior](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.threshold)
in tests. The normal frontend does not need PyVista installed to filter or view
terrain; optional physical VTP export still uses PyVista.

Unused vertices are removed and connectivity is remapped. Elevations, local UTM
origin, horizontal CRS and the source datum for vertical exaggeration are retained.
The source elevation color range remains fixed unless the user adjusts it separately.
HTML exports contain the filtered scene and threshold metadata; VTP exports contain
only retained physical triangles and a `threshold_json` field. The GeoTIFF is the
unchanged source subset. Downloadable metadata distinguishes source provenance,
threshold settings and display settings.

No-match selections show a message and disable mesh export. Reversed bounds are
rejected. Disable the threshold to restore the complete terrain. Report summary
metrics continue to describe the full source DEM, while the UI separately reports
retained triangle counts and the selected vertex elevation span.

### Night-mode appearance

The native appearance menu supports Light and Dark. Dark terrain uses a slate
background, light axis labels and a brighter low-elevation end of the default
blue-yellow-red palette. Other selected palettes remain available. Appearance
changes affect presentation only; elevation values, scalar limits, threshold
selection and physical VTP coordinates remain unchanged. HTML preserves the
current scene styling. A rerun or page refresh updates Python-generated scene
styling after an appearance change.
