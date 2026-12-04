"""Check feature reachability, calculations and real generated artifacts."""
import inspect
from io import BytesIO
from zipfile import ZipFile
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import dashboard_backend as backend
from ivi_water import DataProcessor, WaterTrendsVisualizer, ExportUtils, CoREStackClient
from test_dashboard import ROOT


@pytest.fixture
def merged():
    water = backend.load_csv((ROOT / 'data/sample/sample_water_data.csv').read_bytes())
    nrm = backend.load_csv((ROOT / 'data/sample/sample_nrm_data.csv').read_bytes(), nrm=True)
    return DataProcessor().merge_datasets(water, nrm)


@pytest.mark.parametrize('cls', [DataProcessor, WaterTrendsVisualizer, ExportUtils, CoREStackClient])
def test_all_public_operations_have_app_destinations(cls):
    public = {name for name, fn in inspect.getmembers(cls, inspect.isfunction) if not name.startswith('_')}
    assert public == set(backend.FEATURES[cls.__name__])


@pytest.mark.parametrize('name', ['Water trends', 'Seasonal summary', 'Intervention statistics'])
def test_analysis_is_meaningful(merged, name):
    result = backend.analysis(merged, name)
    assert not result.empty
    if name == 'Water trends':
        assert (result.trend_slope_ha_per_year > 0).all()


@pytest.mark.parametrize('name', ['Seasonal stacked area', 'Water body distribution', 'Seasonal box plot', 'Impact scatter', 'Multi-location dashboard'])
def test_library_charts_have_traces(merged, name):
    assert len(backend.library_chart(merged, name).data) > 0


@pytest.mark.parametrize('operation,fmt', [('Data table','csv'),('Data table','excel'),('Data table','json'),('Data table','parquet'),('Processed data','csv'),('Processed data','excel'),('Processed data','parquet'),('PDF summary','automatic'),('Short summary','automatic'),('Detailed report ZIP','automatic'),('Chart file','html'),('Chart bundle ZIP','html')])
def test_export_artifacts(merged, operation, fmt):
    fig = backend.library_chart(merged, 'Seasonal box plot')
    name, payload = backend.export_file(merged, operation, fmt, [fig])
    assert payload
    if name.endswith('.zip'):
        with ZipFile(BytesIO(payload)) as archive:
            assert archive.namelist()
            if operation == 'Detailed report ZIP':
                assert any(p.endswith('.xlsx') for p in archive.namelist())
                assert any(p.endswith('.pdf') for p in archive.namelist())
    elif fmt == 'csv':
        assert len(pd.read_csv(BytesIO(payload))) == len(merged)
    elif name.endswith('.pdf'):
        assert payload.startswith(b'%PDF')


def test_nrm_numeric_ids_preserved():
    payload = b'location_id,year,pond_presence\n001,2020,1\n002,2020,0\n'
    assert backend.load_csv(payload,nrm=True).location_id.tolist() == ['001','002']


def test_live_api_ui_uses_client_without_environment_credentials():
    with patch.object(backend.CoREStackClient, '_validate_base_url'), patch.object(backend.CoREStackClient, 'get_spatial_units', return_value=[{'id':'V001'}]) as fetch:
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        next(t for t in app.text_input if t.label == 'API key').set_value('test-session-key')
        next(b for b in app.button if b.label == 'Connect').click().run()
        next(b for b in app.button if b.label == 'Run API operation').click().run()
        assert not app.exception and not app.error
        fetch.assert_called_once_with('village', None)


@pytest.mark.parametrize('action,method', [('Fetch observations','get_seasonal_water_data'),('Trends summary','get_water_trends_summary'),('Elevation','get_elevation_data'),('Cache information','get_cache_info'),('Clear cache','clear_cache')])
def test_remaining_api_actions(action, method):
    response = {'timeseries':[{'year':2020,'seasons':{'winter':{'area_ha':10,'count':2,'quality':'good'}}}]}
    with patch.object(backend.CoREStackClient,'_validate_base_url'), patch.object(backend.CoREStackClient, method, return_value=response) as request:
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        next(t for t in app.text_input if t.label == 'API key').set_value('test-session-key')
        next(b for b in app.button if b.label == 'Connect').click().run()
        next(s for s in app.selectbox if s.label == 'API operation').set_value(action)
        next(t for t in app.text_input if t.label.startswith('Location IDs')).set_value('V001')
        next(b for b in app.button if b.label == 'Run API operation').click().run()
        assert not app.exception and not app.error
        request.assert_called_once()
        if action == 'Fetch observations':
            app.radio[0].set_value('Fetched API data').run()
            assert not app.exception
            assert [m.value for m in app.metric][:2] == ['1','1']
