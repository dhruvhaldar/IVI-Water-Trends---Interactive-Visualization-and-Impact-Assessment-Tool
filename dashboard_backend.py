"""Explicit dashboard operations over the existing IVI library.

Files are created in per-request temporary directories and returned as bytes.
No credentials are copied into the process environment or persisted to disk.
"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from ivi_water import CoREStackClient, DataProcessor, ExportUtils, WaterTrendsVisualizer

# Public library operations and their app destinations. Convenience functions
# delegate to these same operations; private implementation helpers are excluded.
FEATURES = {
    'DataProcessor': {
        'load_water_data_from_api': 'Live API / Fetch observations',
        'load_csv_safe': 'CSV upload', 'load_nrm_impact_data': 'NRM CSV upload',
        'merge_datasets': 'Automatic NRM matching',
        'calculate_water_trends': 'Analysis / Water trends',
        'aggregate_by_intervention': 'Analysis / Intervention statistics',
        'create_seasonal_summary': 'Analysis / Seasonal summary',
        'export_processed_data': 'Export center / Processed data',
    },
    'WaterTrendsVisualizer': {
        'create_seasonal_stacked_area_chart': 'Chart studio / Seasonal stacked area',
        'create_comparison_line_plot': 'Overview / Pond comparison',
        'create_water_body_distribution': 'Chart studio / Water body distribution',
        'create_trend_heatmap': 'Overview / Compare locations',
        'create_seasonal_box_plot': 'Chart studio / Seasonal box plot',
        'create_intervention_impact_scatter': 'Chart studio / Impact scatter',
        'create_multi_location_dashboard': 'Chart studio / Multi-location dashboard',
        'create_3d_water_visualization': 'Chart studio / Illustrative 3D',
        'save_figure': 'Export center / Chart file',
    },
    'ExportUtils': {
        'export_data_table': 'Export center / Data table',
        'generate_summary_report': 'Export center / PDF summary',
        'generate_short_summary': 'Export center / Short summary',
        'generate_detailed_report': 'Export center / Detailed report ZIP',
        'create_visualization_exports': 'Export center / Chart bundle ZIP',
    },
    'CoREStackClient': {
        'get_spatial_units': 'Live API / Spatial units',
        'get_seasonal_water_data': 'Live API / Fetch observations',
        'get_water_trends_summary': 'Live API / Trends summary',
        'get_elevation_data': 'Live API / Elevation',
        'get_cache_info': 'Live API / Cache information',
        'clear_cache': 'Live API / Clear cache',
    },
}


def load_csv(payload, nrm=False):
    """Use the library's safe local-file loaders for uploaded CSV bytes."""
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError('Each CSV must be no larger than 20 MB.')
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'upload.csv'
        path.write_bytes(payload)
        processor = DataProcessor(tmp)
        # Preserve IDs such as 001 before the NRM cleaner is invoked.
        raw = processor.load_csv_safe(path, dtype={'location_id': 'string'})
        if nrm:
            # Loader uses pandas defaults; supply a string prefix internally to
            # preserve purely numeric location IDs, then restore them afterward.
            raw['location_id'] = 'id:' + raw.location_id.astype('string')
            raw.to_csv(path, index=False)
            result = processor.load_nrm_impact_data(str(path))
            result['location_id'] = result.location_id.str.removeprefix('id:')
            return result
        return raw


def calculation_unavailable(df, name):
    if name not in ['Water trends','Seasonal summary','Intervention statistics']:
        return 'Choose a supported calculation.'
    if name == 'Intervention statistics':
        if 'pond_presence' not in df.columns:
            return 'Intervention statistics require an NRM dataset with pond_presence (1 = present, 0 = absent) matched by location and year. The CoRE Stack reports do not supply this field. Choose Water trends or Seasonal summary, or upload water and NRM CSV files.'
        if not df.pond_presence.isin([0,1]).any():
            return 'No valid pond_presence records match this selection. Supply matching location/year NRM data or choose another calculation.'
    return None


def analysis(df, name):
    reason = calculation_unavailable(df,name)
    if reason:
        raise ValueError(reason)
    processor = DataProcessor()
    if name == 'Water trends':
        result = processor.calculate_water_trends(df)
        result.loc[result.trend_quality.isin(['insufficient_data','constant_year']), 'trend_slope_ha_per_year'] = float('nan')
        return result
    if name == 'Seasonal summary':
        return processor.create_seasonal_summary(df)
    matched = df[df.pond_presence.isin([0,1])]
    return processor.aggregate_by_intervention(matched)


def library_chart(df, name, impact_col='crop_yield_ton_per_ha'):
    viz = WaterTrendsVisualizer(height=480)
    if name == 'Seasonal stacked area':
        return viz.create_seasonal_stacked_area_chart(df)
    if name == 'Water body distribution':
        return viz.create_water_body_distribution(df)
    if name == 'Seasonal box plot':
        return viz.create_seasonal_box_plot(df)
    if name == 'Impact scatter':
        return viz.create_intervention_impact_scatter(df.dropna(subset=['pond_presence', impact_col]).copy(), impact_col=impact_col)
    return viz.create_multi_location_dashboard(df, df.location_id.unique().tolist())


def zip_directory(folder):
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(Path(folder).rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    return buffer.getvalue()


def export_file(df, operation, format='csv', figures=None):
    with TemporaryDirectory() as tmp:
        export = ExportUtils(tmp)
        if operation == 'Data table':
            path = Path(export.export_data_table(df, 'water-data', format))
        elif operation == 'Processed data':
            processor = DataProcessor(tmp)
            processor.export_processed_data(df, 'processed', format)
            ext = {'csv':'csv','excel':'xlsx','parquet':'parquet'}[format]
            path = Path(tmp) / 'processed' / f'processed.{ext}'
        elif operation == 'PDF summary':
            path = Path(export.generate_summary_report(df, filename='summary'))
        elif operation == 'Short summary':
            path = Path(export.generate_short_summary(df, filename='short-summary'))
        elif operation == 'Detailed report ZIP':
            export.generate_detailed_report(df, filename='report')
            return 'detailed-report.zip', zip_directory(tmp)
        elif operation == 'Chart bundle ZIP':
            paths = export.create_visualization_exports(figures, 'chart', [format])
            if len(paths) != len(figures):
                raise RuntimeError('Not all charts could be exported. Static images require Kaleido and Chrome.')
            return 'charts.zip', zip_directory(tmp)
        else:
            WaterTrendsVisualizer().save_figure(figures[0], 'chart', format, output_dir=tmp)
            path = Path(tmp) / f'chart.{format}'
        return path.name, path.read_bytes()


def illustrative_3d(df, location):
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ValueError('Install requirements-frontend-extras.txt for the optional 3D renderer.') from exc
    pv.OFF_SCREEN = True
    plotter = WaterTrendsVisualizer().create_3d_water_visualization(df, location_id=location)
    if plotter is None:
        raise ValueError('Restart the dashboard after installing the optional 3D dependencies.')
    try:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'illustrative-3d.html'
            if hasattr(plotter, "trame"):
                plotter.trame.export_html(path)
            else:
                plotter.export_html(path)
            return path.read_bytes()
    finally:
        plotter.close()
