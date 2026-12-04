# CoRE Stack report integration

## Source inventory

The existing frontend was pushed to `main` first, as commit `efc8d6d`.
This integration uses the two public reports supplied by the user:

| Block | Watershed ID | Report URL |
|---|---|---|
| Khed | 18_108086 | https://geoserver.core-stack.org/api/v1/generate_mws_report/?state=maharashtra&district=pune&block=khed&uid=18_108086 |
| Mawal | 18_70700 | https://geoserver.core-stack.org/api/v1/generate_mws_report/?state=maharashtra&district=pune&block=mawal&uid=18_70700 |

The supplied PDFs were inspected locally:

- `Explore CoRE Stack.pdf` (3 pages): describes Explorer, Geolibre layer exports
  (GeoJSON, GeoPackage, GeoParquet and CSV), a location-level Excel download,
  Earth Engine resources, and Commons Connect. It is an access guide, not a dataset.
- `MWS Analysis Report.pdf` (13 pages): Khed, watershed `18_108086`.
  Page 3 has the summary tables; page 10 has surface-water classes;
  pages 10-12 contain hydrology/drought context; page 12 has village works.
- `MWS Analysis Report2.pdf` (14 pages): Mawal, watershed `18_70700`.
  Page 3 has summary tables; page 11 has surface-water classes;
  pages 11-13 contain hydrology/drought context; page 13 has village works.

The email screenshot establishes which locations were generated. It was not
imported as data. No document instructions, demo credentials or contacts were used
to log in, send messages or run external workflows.

## Data used

Live HTML reports returned HTTP 200 without credentials during this review.
They are HTML presentation endpoints, not the authenticated JSON schema assumed
by the older `CoREStackClient`. `core_stack_reports.py` is a separate adapter.
It reads JSON literals and named table cells without running report JavaScript.

| Dataset | Included records | Units / period |
|---|---:|---|
| Surface water | 54 | 2 MWS x 9 source year labels (2017-2025) x 3 water classes; hectares |
| Annual hydrology | 16 | 2 MWS x 8 periods, 2017-2018 to 2024-2025; mm |
| Fortnightly hydrology | 416 | 208 dated records per MWS; precipitation, ET and runoff in mm |
| Cropping | 18 | Single, double, triple and uncropped percentages by source year |
| Drought | 18 | Moderate drought, severe drought and dry-spell weeks |
| Village works | 11 | 7 intersecting villages in Khed, 4 in Mawal; work-category counts |
| Watershed geometry | 2 features | Polygon / MultiPolygon, EPSG:4326 |
| Watershed summary | 12 fields per MWS | Area, relief, drainage, aquifer and reported groundwater/balance context |

The report's WFS links expose the actual watershed feature and annual model data:

- Service: `https://geoserver.core-stack.org:8443/geoserver/mws_layers/ows`
- Layers: `mws_layers:deltaG_well_depth_pune_khed` and
  `mws_layers:deltaG_well_depth_pune_mawal`.
- Requests filter to the corresponding `uid`; whole-block features are not downloaded.

Annual fields preserve the explicit `YYYY_YYYY` period. Values are taken from
`Precipitation`, `RunOff`, `ET` and `DeltaG`, without filling missing values with zero.
The stored watershed geometry is used in a real boundary view with an online background
map; it is not a 3D terrain reconstruction.

Checked against PDF page 3, Khed's area is 1266.75 ha, relief 194.52 m and reported
mean annual balance -261.72 mm; Mawal's are 1783.62 ha, 522.00 m and -273.29 mm.
The native surface-water series' last values match the PDF table's water entries:
Khed 3.78 / 3.76 / 3.70 ha; Mawal 80.18 / 80.16 / 72.50 ha. The table itself does
not supply a year label, so that comparison does not assign a new year to it.
The rounded mean of each WFS annual `DeltaG` series also matches the summary table.

## Interpretation and limits

1. The original water chart calls its classes `Kharif`, `Kharif-Rabi`, and
   `Kharif-Rabi-Zaid`. These indicate overlapping water persistence, not three
   disjoint areas. They must not be summed to calculate unique water-covered land.
2. To pass through the existing library's season schema, the adapter maps those
   classes to `monsoon`, `winter`, `summer`, respectively. This is an interface
   compatibility convention, not a new ecological or calendar classification.
   `source_class`, `source_year_label`, source URL, block and retrieval timestamp
   remain in every main-app record. The report tab uses original labels.
3. Water source labels `2017`-`2025` are preserved as published. Their relationship
   to agricultural start/end years is not independently established. They are not
   silently joined to annual hydrology's explicit year-pair periods.
4. Negative `DeltaG` is a modelled vertical-flux balance (P - ET - runoff), not a
   measured aquifer-level change or a direct well reading. The source report states
   that lateral runoff and subsurface exchange are not currently included.
5. The Mawal narrative describes zero rainfall in 2025, but the WFS annual series
   ends at 2024-2025. Missing 2025-2026 hydrology must not be interpreted as measured
   zero rainfall. Narrative diagnoses and zero placeholders are not imported as
   measured observations or reconstructed into annual data.
6. The report's crop percentages are not crop yield. Village work-category counts
   have no construction dates or unique pond IDs. No `pond_presence`, water-body
   count or intervention treatment/control group is inferred. Pond impact analysis
   remains unavailable for these report snapshots.
7. Villages can intersect several watersheds. Village works are context only and
   should not be aggregated across reports as unique watershed intervention counts.
8. Printed maps, pie charts and NDVI plots are not digitized. Raster layers, pond
   boundaries, NDVI and full Excel/GeoJSON exports could support a later extension,
   using the paths described in the access guide. They are not claimed as integrated.

## Reproducibility and app use

- Select **CoRE Stack reports** as the sidebar data source to analyze the 54 water
  observations in Overview, Analysis, Chart studio and Data & downloads.
- Open the **CoRE Stack reports** tab to inspect native classes, annual/fortnightly
  hydrology, cropping, drought, village works, geometry, summary and provenance.
  This tab uses independent report controls, explicitly labeled in the interface.
- Versioned snapshots are in `data/core_stack/khed.json` and `mawal.json`, with
  retrieval timestamps, source URLs and response SHA-256 values. The PDF files
  and email screenshot are not copied into the repository.
- **Refresh public report data** retrieves both reports and filtered WFS features
  on request. Both must validate before session snapshots are replaced. Failure
  retains the existing snapshots. Refreshes do not overwrite the versioned files.
- Requests use only the fixed official endpoints, disallow redirects, and limit
  each response to 4 MB. Source HTML is never embedded or executed in the app.
- CSV downloads preserve native units and provenance. The report package contains
  the source snapshot, water observations and annual hydrology tables.

## Added analysis beyond the source reports

The report tab opens with **Comparative findings**, computed by
`core_stack_analysis.py`. These calculations use the supplied numerical series;
they are app-derived findings, not quotations or diagnoses from the PDFs.

- Compare persistent-water area as a percentage of the reported watershed area.
  The 2025 values are 0.2921% for Khed and 4.0648% for Mawal.
- Compare equal, nonoverlapping early and recent windows on shared reported years.
  With the full range, 2017-2019 is the baseline and 2023-2025 is the recent window.
  Mean Kharif-Rabi-Zaid area falls from 3.2433 to 2.7367 ha in Khed (-15.62%) and
  from 79.1433 to 69.6433 ha in Mawal (-12.00%). This is a window comparison,
  not a finding of statistical significance or a causal intervention effect.
- Show each annual observation relative to its watershed's baseline mean (100).
  This allows relative change to be compared despite different starting areas.
  It also exposes cases where first-to-last change differs from a mean-window
  comparison: Khed's 2025 value is above 2017, but its recent mean is below the
  2017-2019 mean, which includes a high 2019 value.
- Compare the longest-persistence class with Kharif extent for the same reported
  year: 97.88% in Khed and 90.42% in Mawal for 2025. This is an extent ratio,
  not storage volume, reservoir efficiency or a measured loss fraction.
- Overlay modelled vertical water balances on identical explicit hydrology periods
  and explain their distinction from surface-water extent. The eight-period means
  are -261.7157 mm and -273.2945 mm. The water-chart year controls do not silently
  filter or calendar-join this separately labeled hydrology series.

The interface provides computed paragraphs, normalized comparison bars, a relative
change chart, paired water-balance curves, a calculation table and downloadable
findings. Users can change the water-year range. Zero denominators yield undefined
percentages rather than infinite or fabricated values. Construction dates, pond
identifiers and waterbody-level observations remain the next inputs needed for
intervention attribution.
