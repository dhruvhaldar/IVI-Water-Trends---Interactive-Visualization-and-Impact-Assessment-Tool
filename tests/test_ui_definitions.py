from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

import core_stack_reports as reports
import dashboard_backend as backend
from ivi_water import DataProcessor
from ui_definitions import DEFINITIONS, FIELD_DEFINITIONS, result_definitions

ROOT=Path(__file__).resolve().parents[1]


def test_missing_pond_data_is_explained_and_button_disabled():
    data=reports.water_dataframe(reports.load_snapshots())
    with pytest.raises(ValueError,match='require an NRM dataset'):
        backend.analysis(data,'Intervention statistics')
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
    app.radio[0].set_value('CoRE Stack reports').run(timeout=40)
    next(s for s in app.selectbox if s.label=='Calculation').set_value('Intervention statistics').run(timeout=40)
    assert not app.exception and not app.error
    assert next(b for b in app.button if b.label=='Calculate').disabled
    assert any('reports do not supply this field' in i.value for i in app.info)
    assert DEFINITIONS['Calculation']['Intervention statistics'] in [c.value for c in app.caption]
    next(s for s in app.selectbox if s.label=='Calculation').set_value('Water trends').run(timeout=40)
    assert not next(b for b in app.button if b.label=='Calculate').disabled
    assert DEFINITIONS['Calculation']['Water trends'] in [c.value for c in app.caption]


def test_every_calculation_column_defined_and_completeness_inclusive():
    water=backend.load_csv((ROOT/'data/sample/sample_water_data.csv').read_bytes())
    nrm=backend.load_csv((ROOT/'data/sample/sample_nrm_data.csv').read_bytes(),nrm=True)
    data=DataProcessor().merge_datasets(water,nrm)
    for name in DEFINITIONS['Calculation']:
        result=backend.analysis(data,name)
        assert set(result.columns)<=set(FIELD_DEFINITIONS)
        assert len(result_definitions(result.columns))==len(result.columns)
        if name=='Seasonal summary':
            assert result.data_completeness.eq(1).all()
    single=backend.analysis(water[water.year==2020],'Water trends')
    assert single.trend_slope_ha_per_year.isna().all()


def test_definition_updates_with_chart_selection():
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
    next(s for s in app.selectbox if s.label=='Visualization').set_value('Seasonal box plot').run(timeout=40)
    assert DEFINITIONS['Visualization']['Seasonal box plot'] in [c.value for c in app.caption]
    assert not app.exception
