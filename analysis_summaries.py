"""Plain-language descriptions of filtered observations and computed results."""
import numpy as np
import pandas as pd


def trend_summary(result):
    slopes = pd.to_numeric(result.trend_slope_ha_per_year, errors='coerce')
    valid = result[np.isfinite(slopes)].copy()
    missing = len(result) - len(valid)
    if valid.empty:
        return 'No trend can be estimated: each location/season needs at least two distinct years with valid observations.'
    slopes = valid.trend_slope_ha_per_year.astype(float)
    flat = np.isclose(slopes, 0, atol=1e-9, rtol=0)
    up, down = int(((slopes > 0) & ~flat).sum()), int(((slopes < 0) & ~flat).sum())
    text = f'Across {len(valid)} estimable location/season groups, {up} show increasing fitted water area, {down} decreasing, and {int(flat.sum())} approximately flat.'
    if (~flat).any():
        strongest = valid.loc[slopes.abs().idxmax()]
        text += f' The largest absolute slope is {strongest.trend_slope_ha_per_year:+.2f} ha/year for {strongest.location_id} ({strongest.season}).'
    if missing:
        text += f' {missing} additional groups have insufficient year coverage for a slope.'
    return text + ' These are descriptive fits, not forecasts or tests of statistical significance.'


def intervention_summary(result):
    groups = result.set_index('pond_presence')
    if not {0, 1}.issubset(groups.index):
        return 'Only one pond-presence group is represented; a with/without comparison cannot be made.'
    absent, present = float(groups.loc[0, 'water_area_ha_mean']), float(groups.loc[1, 'water_area_ha_mean'])
    difference = present - absent
    relation = 'higher' if difference > 0 else 'lower' if difference < 0 else 'equal'
    text = f'Mean observed area is {present:,.2f} ha with ponds and {absent:,.2f} ha without ponds'
    if relation == 'equal':
        text += '; the group means are equal.'
    else:
        text += f' ({abs(difference):,.2f} ha {relation} in the pond-present group).'
    text += ' This comparison uses matched observations and can reflect differences in locations, seasons or years; it does not establish a pond effect.'
    return text


def statistical_summary(result, calculation):
    if result.empty:
        return 'No valid results are available for this selection.'
    if calculation == 'Water trends':
        return trend_summary(result)
    if calculation == 'Intervention statistics':
        return intervention_summary(result)
    highest = result.loc[result.water_area_ha_mean.idxmax()]
    return (f'Across {len(result)} location/season groups, the highest mean observed area is '
            f'{highest.water_area_ha_mean:,.2f} ha at {highest.location_id} ({highest.season}). '
            'This summarizes the selected observations; it does not by itself indicate an increasing or decreasing trend. '
            'Areas across overlapping seasonal classes should not be added together.')


def overview_summary(observations, trends):
    scope = (f'The selection contains {len(observations):,} observations from '
             f'{observations.location_id.nunique()} locations over '
             f'{int(observations.year.min())}–{int(observations.year.max())}, with a mean observed area of '
             f'{observations.water_area_ha.mean():,.2f} ha per observation. ')
    return scope + trend_summary(trends)
