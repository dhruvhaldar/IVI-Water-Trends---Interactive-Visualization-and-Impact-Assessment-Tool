"""Dashboard integration checks without needing a browser or API credentials."""
import ast
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def validator():
    tree = ast.parse((ROOT / 'app.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_water')
    scope = {'pd': pd, 'SEASON_ORDER': ['perennial', 'winter', 'monsoon', 'summer']}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'app.py', 'exec'), scope)
    return scope['validate_water']


def test_dashboard_sample_filters_and_pdf():
    app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
    assert not app.exception
    assert [m.value for m in app.metric][:2] == ['2', '18']
    next(b for b in app.button if b.label == "Prepare PDF summary").click().run(timeout=30)
    assert not app.exception and not app.error
    next(s for s in app.multiselect if s.label == "Locations").set_value(['V001']).run()
    assert [m.value for m in app.metric][:2] == ['1', '9']
    next(s for s in app.multiselect if s.label == "Locations").set_value([]).run()
    assert not app.exception
    assert 'No observations match' in app.info[0].value


def test_documentation_available_without_upload():
    app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
    app.radio[0].set_value('Upload CSV').run()
    assert not app.exception
    assert {e.label for e in app.expander} >= {"1 · Start here", "2 · CSV format and validation", "3 · What the numbers and charts mean", "4 · Python modules and functions", "5 · Running and exporting"}
    assert 'Upload a water CSV' in app.info[0].value


@pytest.mark.parametrize('field,value', [('year', 2020.5), ('season', 'unknown'),
                                         ('water_area_ha', -1), ('water_area_ha', float('inf')),
                                         ('location_id', '')])
def test_invalid_water_rejected(field, value):
    frame = pd.DataFrame({'location_id': ['V001'], 'year': [2020], 'season': ['winter'], 'water_area_ha': [10.0]})
    frame[field] = value
    with pytest.raises(ValueError):
        validator()(frame)


def test_sample_validation_and_duplicates():
    frame = pd.read_csv(ROOT / 'data/sample/sample_water_data.csv', dtype={'location_id':'string'})
    assert len(validator()(frame)) == 18
    with pytest.raises(ValueError, match='unique'):
        validator()(pd.concat([frame, frame.iloc[:1]]))
