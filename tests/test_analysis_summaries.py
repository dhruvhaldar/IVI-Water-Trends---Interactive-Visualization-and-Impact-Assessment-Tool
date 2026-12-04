import pandas as pd
from analysis_summaries import statistical_summary, overview_summary
from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_mixed_trends_and_insufficient_years():
    result = pd.DataFrame({'location_id':['A','B','C','D'], 'season':['winter']*4,
                          'trend_slope_ha_per_year':[2.,-3.,0.,float('nan')]})
    text = statistical_summary(result, 'Water trends')
    assert '1 show increasing' in text and '1 decreasing' in text and '1 approximately flat' in text
    assert '-3.00 ha/year for B' in text and '1 additional groups' in text
    assert 'No trend can be estimated' in statistical_summary(result.iloc[3:], 'Water trends')


def test_pond_zero_baseline_and_single_group():
    result = pd.DataFrame({'pond_presence':[0,1], 'water_area_ha_mean':[0.,10.]})
    text = statistical_summary(result, 'Intervention statistics')
    assert '10.00 ha higher' in text and 'does not establish a pond effect' in text
    assert 'comparison cannot be made' in statistical_summary(result.iloc[:1], 'Intervention statistics')


def test_overview_and_each_calculation_render_summary():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert any('The selection contains 18 observations' in t.value for t in app.text)
    for calculation, expected in [('Water trends','estimable location/season'),
                                  ('Seasonal summary','highest mean observed area'),
                                  ('Intervention statistics','Mean observed area is')]:
        next(s for s in app.selectbox if s.label == 'Calculation').set_value(calculation).run()
        next(b for b in app.button if b.label == 'Calculate').click().run()
        assert not app.exception and not app.error
        assert any(expected in t.value for t in app.text)
