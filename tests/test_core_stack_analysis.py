"""Verify analytical conclusions against the independently checked source values."""
from copy import deepcopy
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import core_stack_analysis as analysis
import core_stack_reports as sources

ROOT = Path(__file__).resolve().parents[1]


def test_default_period_comparison_and_area_normalization():
    result = analysis.compare_reports(sources.load_snapshots())
    data = result['comparison'].set_index('watershed')
    assert result['baseline_labels'] == [2017,2018,2019]
    assert result['recent_labels'] == [2023,2024,2025]
    assert data.loc['Khed','latest_long_persistence_share_pct'] == pytest.approx(3.7/1266.75*100)
    assert data.loc['Mawal','latest_long_persistence_share_pct'] == pytest.approx(72.5/1783.62*100)
    assert data.loc['Khed','recent_change_pct'] == pytest.approx(-15.62178828)
    assert data.loc['Mawal','recent_change_pct'] == pytest.approx(-12.00353788)
    # This distinction matters: latest-year direction and window means differ.
    assert data.loc['Khed','first_to_latest_change_pct'] > 0
    assert data.loc['Khed','recent_change_pct'] < 0
    for _,group in result['normalized'].groupby('watershed'):
        assert group[group.source_year_label.isin(['2017','2018','2019'])].relative_to_baseline_pct.mean() == pytest.approx(100)


@pytest.mark.parametrize('start,end', [(2017,2018),(2018,2020),(2020,2025)])
def test_shorter_ranges_use_nonoverlapping_windows(start,end):
    result = analysis.compare_reports(sources.load_snapshots(),start,end)
    assert not set(result['baseline_labels']) & set(result['recent_labels'])
    assert len(result['baseline_labels']) == len(result['recent_labels'])
    assert result['year_labels'][0] == start
    # Annual hydrology is independently period-labeled, not filtered by this slider.
    assert len(result['hydrology_periods']) == 8


def test_single_year_is_not_a_change_comparison():
    with pytest.raises(ValueError,match='at least two'):
        analysis.compare_reports(sources.load_snapshots(),2025,2025)


def test_zero_baselines_and_zero_kharif_do_not_create_infinity():
    reports = deepcopy(sources.load_snapshots())
    reports['khed']['arrays']['zaidData'][:3] = [0,0,0]
    reports['khed']['arrays']['kharifData'][-1] = 0
    result = analysis.compare_reports(reports)
    row = result['comparison'].set_index('watershed').loc['Khed']
    import pandas as pd
    assert pd.isna(row.recent_change_pct)
    assert pd.isna(row.latest_long_to_kharif_pct)
    assert all('inf%' not in text for _,text in analysis.findings(result))
    assert 'baseline area is zero' in analysis.findings(result)[1][1]


def test_only_shared_hydrology_periods_compared():
    reports = deepcopy(sources.load_snapshots())
    reports['mawal']['annual_hydrology'] = reports['mawal']['annual_hydrology'][1:]
    result = analysis.compare_reports(reports)
    assert len(result['hydrology_periods']) == 7
    assert len(result['hydrology']) == 14


def test_findings_visible_in_app_and_recalculate():
    app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    assert not app.exception and not app.error
    assert next(s for s in app.selectbox if s.label=='Report dataset').value == 'Comparative findings'
    text = '\n'.join(m.value for m in app.markdown)
    assert '15.6% lower' in text and '12.0% lower' in text
    assert '0.29%' in text and '4.06%' in text
    next(s for s in app.select_slider if s.label=='Comparison years').set_range(2020,2025).run()
    assert not app.exception and not app.error
    text = '\n'.join(m.value for m in app.markdown)
    assert '2020–2022' in text
