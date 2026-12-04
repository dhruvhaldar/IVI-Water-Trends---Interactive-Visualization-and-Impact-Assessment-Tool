"""Source-grounded adapter and app checks, with no network requests."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import core_stack_reports as core
from ivi_water import ExportUtils

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / 'tests/fixtures/core_stack_khed.html').read_text()


def test_exact_report_values_and_native_classes():
    parsed = core.parse_report(HTML, 'khed')
    assert parsed['summary']['watershed_area_ha']['value'] == 1266.75
    assert parsed['arrays']['kharifData'] == [3.01,2.82,4.98,3.94,4.7,3.0,1.55,3.01,3.78]
    data = core.water_dataframe(core.load_snapshots())
    assert len(data) == 54
    assert data.location_id.nunique() == 2
    assert set(data.source_class) == {'Kharif','Kharif-Rabi','Kharif-Rabi-Zaid'}
    assert not {'pond_presence','water_body_count','crop_yield_ton_per_ha'} & set(data.columns)
    latest = data[(data.location_id=='18_70700') & (data.year==2025)]
    assert dict(zip(latest.source_class,latest.water_area_ha)) == {'Kharif':80.18,'Kharif-Rabi':80.16,'Kharif-Rabi-Zaid':72.5}


def test_wfs_balance_periods_and_summary_agree():
    for report in core.load_snapshots().values():
        data = core.table(report,'Annual hydrology')
        assert len(data) == 8
        assert data.period.iloc[-1] == '2024-2025'
        residual = data.precipitation_mm - data.evapotranspiration_mm - data.runoff_mm
        assert (residual-data.modelled_water_balance_mm).abs().max() < 1e-9
        assert round(data.modelled_water_balance_mm.mean(),2) == report['summary']['reported_mean_annual_water_balance_mm']['value']
        assert len(core.table(report,'Fortnightly hydrology')) == 208
        assert 'dry_spell_weeks' in core.table(report,'Drought')


@pytest.mark.parametrize('old,new', [("[3.01, 2.82, 4.98, 3.94, 4.7, 3.0, 1.55, 3.01, 3.78]","[3.01]"),('const waterYears','const missingYears'),('1266.75','not-a-number')])
def test_source_schema_drift_rejected(old,new):
    with pytest.raises(ValueError):
        core.parse_report(HTML.replace(old,new),'khed')


def test_wrong_boundary_rejected():
    report = core.parse_report(HTML,'khed')
    other = core.load_snapshots()['mawal']['boundary']
    with pytest.raises(ValueError,match='requested watershed'):
        core.attach_boundary(report,{'features':[other]})


def test_report_scripts_are_not_executed(tmp_path):
    sentinel = tmp_path/'executed'
    malicious = f"<script>require('fs').writeFileSync('{sentinel}','bad');</script>"
    assert core.parse_report(HTML+malicious,'khed')['arrays']['waterYears'][0] == '2017'
    assert not sentinel.exists()


def test_report_data_quality_is_unclassified(tmp_path):
    data = core.water_dataframe(core.load_snapshots())
    text = Path(ExportUtils(str(tmp_path)).generate_short_summary(data)).read_text()
    assert 'not independently classified' in text
    assert 'Low data quality' not in text
    assert 'Kharif' in text
    assert '💧' not in text and '🌊' not in text


def test_report_ui_and_independent_dataset_views():
    with patch.object(core, 'fetch_report', side_effect=AssertionError('No automatic network fetch')):
        app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
        app.radio[0].set_value('CoRE Stack reports').run()
        assert not app.exception and not app.error
        assert next(m for m in app.metric if m.label=='Observations').value == '54'
        for dataset in ['Annual hydrology','Fortnightly hydrology','Cropping','Drought','Village works','Watershed boundary','Summary and provenance']:
            next(s for s in app.selectbox if s.label=='Report dataset').set_value(dataset).run()
            assert not app.exception and not app.error, dataset
        next(s for s in app.selectbox if s.label=='Report watershed').set_value('mawal').run()
        assert next(m for m in app.metric if m.label=='Watershed area').value == '1,783.62 ha'
        assert not any('Every season' in h.value or '💧' in h.value for h in app.title)


def test_failed_refresh_keeps_prior_snapshots():
    app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    before = deepcopy(app.session_state['core_reports'])
    with patch.object(core,'fetch_report',side_effect=ValueError('Source unavailable')):
        next(b for b in app.button if b.label=='Refresh public report data').click().run()
    assert app.session_state['core_reports'] == before
    assert any('existing snapshots retained' in e.value for e in app.error)
