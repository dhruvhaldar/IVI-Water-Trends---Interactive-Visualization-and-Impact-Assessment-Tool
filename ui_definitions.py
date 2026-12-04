"""Selection-specific explanations shared by the dashboard controls."""
DEFINITIONS = {
 'Calculation': {
  'Water trends':'Fits water area against year for each location and season. Slope is in hectares per year; it needs at least two distinct years. This describes change, not its cause.',
  'Seasonal summary':'Summarizes each location and season across selected years: mean, median, spread, observation count and year coverage. Sums across years are repeated observations, not unique land area.',
  'Intervention statistics':'Compares observed water-area statistics for pond_presence = 1 and 0, using matched NRM records. Pond presence must be supplied; a difference between groups does not establish a pond effect.',
 },
 'Visualization': {
  'Seasonal stacked area':'Original library chart of water area by season and year. Seasonal/persistence classes may overlap; their stacked sum is not unique water-covered land.',
  'Water body distribution':'Histogram showing how often each reported water-body count occurs. Requires water_body_count; the report snapshots provide area, not counts.',
  'Seasonal box plot':'Shows the median, quartiles and spread of observed area within each season. It summarizes the selected observations, rather than fitting a trend.',
  'Impact scatter':'Plots water area against the selected numeric impact metric and colors observations by pond presence. Requires pond_presence and that numeric metric; it shows association.',
  'Multi-location dashboard':'Original library panel combining area and water-body-count views for the selected locations. Requires water_body_count.',
  'Illustrative 3D':'Legacy demonstration of randomly positioned spheres sized by water area. It is not geographic terrain. Use the 3D terrain tab for the actual DEM.',
 },
 'API operation': {
  'Spatial units':'Lists geographic units returned by the configured authenticated API, using unit type and optional state.',
  'Fetch observations':'Fetches seasonal water observations for the entered location IDs and year range, for later selection as Fetched API data.',
  'Trends summary':'Requests the service’s aggregated trend summary for the entered locations and years; this is a remote response, not the app’s local trend calculation.',
  'Elevation':'Requests the API’s elevation response for exactly one location ID. This is separate from the public WCS DEM used in the terrain tab.',
  'Cache information':'Shows metadata about responses currently cached by this session’s API client. It does not send a new data request.',
  'Clear cache':'Removes cached responses from this session’s API client; it does not delete source data or saved report snapshots.',
 },
 'Spatial unit type': {
  'village':'A village-level geographic unit as defined by the API.',
  'micro-watershed':'A drainage area that contributes runoff to a common outlet, as defined by the source watershed delineation.',
  'tehsil':'An administrative subdivision within a district; also called a taluk in some states.',
 },
 'Report dataset': {
  'Comparative findings':'App-derived comparisons between Khed and Mawal: water extent normalized by watershed area, early/recent means, persistence ratios and paired modelled balances.',
  'Surface water':'Published water-area series in hectares for Kharif, Kharif-Rabi and Kharif-Rabi-Zaid. The classes overlap and should not be added.',
  'Annual hydrology':'Precipitation, evapotranspiration, runoff and modelled vertical water balance in millimetres for explicit year-pair periods.',
  'Fortnightly hydrology':'Reported precipitation, evapotranspiration and runoff totals in millimetres at approximately 14-day intervals.',
  'Cropping':'Published percentages under single, double, triple and no cropping. These area fractions are not crop yields.',
  'Drought':'Moderate/severe drought weeks and dry-spell weeks reported for each year label. These are week counts, not rainfall totals.',
  'Village works':'Village-level work-category counts. The data lack pond identifiers and construction dates, so they cannot establish pond presence or before/after effects.',
  'Watershed boundary':'Actual polygon geometry in EPSG:4326. The map shows the watershed outline, not elevation or flood extent.',
  'Summary and provenance':'Reported basin metrics, source URLs, retrieval timestamps and response hashes used to trace each snapshot.',
 },
 'Export operation': {
  'Data table':'Exports the currently filtered observations through the library table exporter.',
  'Processed data':'Exports the same filtered data through the processor’s CSV, Excel or Parquet output method.',
  'PDF summary':'Produces a statistical summary of the selected observations; it is not an intervention-attribution report.',
  'Short summary':'Produces a text summary of the selected data and descriptive findings.',
  'Detailed report ZIP':'Packages the library summary, Excel data, short text and linked HTML index. Extract the ZIP before opening the index.',
  'Chart file':'Exports the selected single chart. The current chart selection below determines which figure is saved.',
  'Chart bundle ZIP':'Packages the overview charts for the active filters. It does not include unrelated charts from earlier selections.',
 },
 'Export format': {
  'csv':'Comma-separated text, suitable for spreadsheets and scripts. Spreadsheet-formula-like strings are escaped.',
  'excel':'Excel workbook (.xlsx), with formatted data/summary sheets when provided by the library exporter.',
  'parquet':'Typed, compressed columnar data for analytical tools; it is not a human-readable text format.',
  'json':'Structured records that preserve field names and numeric values for other applications.',
  'html':'Interactive browser chart. Original library exports use a Plotly CDN; standalone overview/studio downloads bundle Plotly.',
  'png':'Raster chart image. Requires the optional Kaleido renderer and Chrome/Chromium.',
  'svg':'Vector chart image, useful for resizing in documents. Requires Kaleido and Chrome/Chromium.',
  'pdf':'Static chart PDF. Requires Kaleido and Chrome/Chromium for chart exports.',
  'automatic':'Uses the format defined by the selected report operation, such as PDF, text or ZIP.',
 },
 'Data source': {
  'Sample data':'Bundled demonstration observations for two locations; these are not the real CoRE Stack watershed records.',
  'CoRE Stack reports':'Saved published water-area observations for Khed and Mawal. The source persistence classes and provenance are retained.',
  'Upload CSV':'Your water observations and optional matched NRM CSV. Required columns are validated before use.',
  'Fetched API data':'Observations previously fetched by your authenticated client in the Live API tab for this session.',
 },
 'Chart to download': {
  'seasonal':'Mean observed water area by year and season across selected locations.',
  'locations':'Mean observed water area by location and year across the selected seasons.',
  'heatmap':'Location/year means displayed as color; empty cells indicate missing observations.',
  'ponds':'Observed mean area by pond-presence group and year, using matched NRM records.',
  'Current studio chart':'The studio chart created for the current data selection.',
 },
}

FIELD_DEFINITIONS = {
 'location_id':'Identifier of the location or watershed used to group observations.',
 'season':'Season label used by the library. Report persistence classes retain their original labels in source_class.',
 'year':'Reported year label. The original source’s start/end-year convention may be unconfirmed.',
 'water_area_ha':'Observed water-area extent in hectares (1 ha = 10,000 m²); this is not stored water volume.',
 'water_body_count':'Number of water bodies reported for that observation; repeated years can refer to the same bodies.',
 'crop_yield_ton_per_ha':'Crop production per hectare, in tonnes/ha; it is distinct from cropped-area percentage.',
 'pond_presence':'Supplied binary pond indicator: 1 means pond present, 0 means absent. Missing NRM matches are not inferred as absent.',
 'intervention_type':'Label identifying the pond-presence group in this result, rather than a construction date or causal effect.',
 'trend_slope_ha_per_year':'Fitted change in observed water area per year (ha/year). Positive indicates increasing fitted area; blank indicates an undefined trend.',
 'coefficient_of_variation':'Sample standard deviation / mean area, dimensionless. The library uses 0 when the ratio is undefined; inspect the mean and observation count.',
 'water_area_ha_cv':'Sample standard deviation / mean water area, dimensionless. Undefined ratios are represented as 0 by the library.',
 'trend_quality':'Fit-data flag: minimal_data = two observations; insufficient_data = fewer than two; constant_year = no year variation. good is not a certification of source accuracy.',
 'data_points':'Number of valid area observations in this group.',
 'total_observations':'Number of valid area observations included in this group, equivalent to data_points.',
 'start_year':'Earliest selected reported year in the group.',
 'end_year':'Latest selected reported year in the group.',
 'year_span':'Latest year minus earliest year. Inclusive coverage uses this span plus one.',
 'data_completeness':'Distinct reported years / (latest year − earliest year + 1). A value of 1 means every year in that interval is represented.',
 'data_quality':'Result-group flag based on record count, variability and year coverage; it is not an independent validation of the source measurements.',
 'water_area_increase_pct':'For the pond group: (pond-group mean − no-pond mean) / no-pond mean × 100. The no-pond reference row is 0. This is a group difference, not a causal increase.',
 'location_id_count':'Count of observation rows in the group, not the number of distinct locations.',
 'location_id_nunique':'Number of distinct location identifiers in the group.',
 'water_area_ha_valid_count':'Number of nonnegative, nonmissing water-area observations included in the group.',
}
for prefix, quantity in [('water_area_ha','Water area (ha)'),('water_body_count','Reported water-body count'),('year','Reported year')]:
 for suffix, operation in [('mean','Arithmetic mean'),('std','Sample standard deviation'),('min','Smallest value'),('max','Largest value'),('median','Middle value'),('count','Number of nonmissing observations'),('nunique','Number of distinct values'),('sum','Sum across observations')]:
  FIELD_DEFINITIONS.setdefault(f'{prefix}_{suffix}',f'{operation} of {quantity.lower()} within the group.' + (' Repeated areas or bodies across years are counted again; this is not a unique land area or unique body count.' if suffix=='sum' else ''))
for prefix, operation in [('mean','Arithmetic mean'),('std','Sample standard deviation'),('min','Smallest value'),('max','Largest value'),('median','Middle value')]:
 FIELD_DEFINITIONS[f'{prefix}_water_area_ha']=f'{operation} of water area in hectares within the location/season group.'


def selection_definition(group,value):
    if group in ['Impact metric']:
        return FIELD_DEFINITIONS.get(value,f'Numeric field {value} from the input, used as the scatter plot’s vertical axis. Units must be checked in the supplied data.')
    if group in ['Chart for single-file export']:
        return DEFINITIONS['Chart to download'].get(value,'The current studio chart, created using this data selection.')
    if group in ['3D location','Report watershed']:
        return f'Selects location {value}. Watershed identifiers refer to the published boundary; they are not inferred village names.'
    return DEFINITIONS[group][value]


def explain(group,value):
    import streamlit as st
    st.caption(selection_definition(group,value))


def result_definitions(columns):
    return [{'Parameter':name,'Definition':FIELD_DEFINITIONS.get(name,f'Additional source field: {name}. Check its definition and units in the original data.')} for name in columns]
