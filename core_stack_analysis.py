"""Transparent comparisons beyond the individual published watershed reports."""
import math

import numpy as np
import pandas as pd

import core_stack_reports as sources


def common_years(reports):
    groups = [set(int(y) for y in r['arrays']['waterYears']) for r in reports.values()]
    return sorted(set.intersection(*groups)) if groups else []


def compare_reports(reports, start=None, end=None):
    """Compare the same labels and nonoverlapping early/recent windows.

    Area normalization uses the report's rounded basin area in hectares. Class
    ratios describe extent, not storage volume or a measured survival rate.
    Annual hydrology retains its own explicit periods; no calendar join is made.
    """
    years = [y for y in common_years(reports) if (start is None or y >= start) and (end is None or y <= end)]
    if len(years) < 2:
        raise ValueError('Select at least two shared reported years for comparison.')
    width = min(3, len(years)//2)
    baseline, recent = years[:width], years[-width:]
    records, normalized = [], []
    hydrology = []
    for block, report in reports.items():
        array = report['arrays']
        indexed = {int(year):(float(k),float(z)) for year,k,z in zip(array['waterYears'],array['kharifData'],array['zaidData'],strict=True)}
        area = float(report['summary']['watershed_area_ha']['value'])
        if not math.isfinite(area) or area <= 0:
            raise ValueError('Watershed area must be positive and finite for normalization.')
        early_mean = float(np.mean([indexed[y][1] for y in baseline]))
        recent_mean = float(np.mean([indexed[y][1] for y in recent]))
        latest_k, latest_z = indexed[years[-1]]
        change = (recent_mean/early_mean - 1)*100 if early_mean > 0 else None
        records.append({'watershed':block.title(), 'location_id':report['location']['uid'], 'watershed_area_ha':area,
            'latest_source_label':years[-1], 'latest_long_persistence_ha':latest_z,
            'latest_long_persistence_share_pct':latest_z/area*100,
            'latest_long_to_kharif_pct':latest_z/latest_k*100 if latest_k > 0 else None,
            'baseline_start':baseline[0],'baseline_end':baseline[-1],'recent_start':recent[0],'recent_end':recent[-1],
            'baseline_mean_ha':early_mean,'recent_mean_ha':recent_mean,'recent_change_pct':change,
            'first_to_latest_change_pct':(latest_z/indexed[years[0]][1]-1)*100 if indexed[years[0]][1]>0 else None,
            'slope_ha_per_source_year':float(np.polyfit(np.array(years)-years[0],[indexed[y][1] for y in years],1)[0])})
        for year in years:
            normalized.append({'watershed':block.title(),'source_year_label':str(year),
                'long_persistence_share_pct':indexed[year][1]/area*100,
                'relative_to_baseline_pct':indexed[year][1]/early_mean*100 if early_mean>0 else None})
        for row in report['annual_hydrology']:
            hydrology.append({'watershed':block.title(), **row})
    hydrology_periods = sorted(set.intersection(*[set(row['period'] for row in report['annual_hydrology']) for report in reports.values()]))
    if not hydrology_periods:
        raise ValueError('No shared annual hydrology periods are available.')
    hydrology = [row for row in hydrology if row['period'] in hydrology_periods]
    return {'hydrology_periods':hydrology_periods, 'comparison':pd.DataFrame(records),'normalized':pd.DataFrame(normalized),
            'hydrology':pd.DataFrame(hydrology),'baseline_labels':baseline,'recent_labels':recent,'year_labels':years}


def findings(analysis):
    frame = analysis['comparison']
    latest = analysis['year_labels'][-1]
    shares = '; '.join(f"{r.watershed}: {r.latest_long_persistence_share_pct:.2f}% ({r.latest_long_persistence_ha:,.2f} ha)" for r in frame.itertuples())
    b, r = analysis['baseline_labels'], analysis['recent_labels']
    baseline = str(b[0]) if len(b)==1 else f'{b[0]}–{b[-1]}'
    recent = str(r[0]) if len(r)==1 else f'{r[0]}–{r[-1]}'
    changes = []
    for row in frame.itertuples():
        change = row.recent_change_pct
        if pd.isna(change):
            changes.append(f'{row.watershed}: percentage change is undefined because baseline area is zero')
        else:
            direction = 'lower' if change<0 else 'higher' if change>0 else 'unchanged'
            changes.append(f'{row.watershed}: {abs(change):.1f}% {direction}')
    h = analysis['hydrology']
    means = h.groupby('watershed').modelled_water_balance_mm.mean()
    balances = '; '.join(f'{name}: {value:+,.1f} mm' for name,value in means.items())
    all_negative = bool((means<0).all())
    persistence = '; '.join(f'{r.watershed}: {r.latest_long_to_kharif_pct:.1f}%' if pd.notna(r.latest_long_to_kharif_pct) else f'{r.watershed}: undefined (zero Kharif area)' for r in frame.itertuples())
    return [
        ('Water area relative to watershed size',f'For reported year {latest}, the Kharif-Rabi-Zaid class (water mapped across all three seasons) covers {shares}. This compares the same water-persistence class as a share of each watershed, rather than comparing hectares alone.'),
        ('Recent conditions compared with the earlier period',f'Mean persistent water area in {recent}, compared with {baseline}, is {"; ".join(changes)}. These are averages of {len(b)} reported years in each window. A lower recent average is not proof of a persistent trend or of an intervention effect.'),
        ('Persistence within the reported water extent', f'For reported year {latest}, the longest-persistence class as a share of Kharif extent is {persistence}. This compares the reported area classes; it does not measure stored water volume or reservoir efficiency.'),
        ('Surface water and groundwater are different indicators',f'Across {len(analysis["hydrology_periods"])} shared annual hydrology periods, mean modelled water balance is {balances}. '+('Both balances are negative. ' if all_negative else '')+'Surface-water extent alone does not establish groundwater recovery. This balance is precipitation minus evapotranspiration and runoff; it excludes lateral flows and is not a measured well-level change.')
    ]


def render_findings(reports):
    import plotly.express as px
    import streamlit as st
    from chart_appearance import plotly_chart
    from ivi_water.export_utils import sanitize_dataframe

    st.markdown('#### Comparative analysis')
    st.write('This analysis compares Khed and Mawal after adjusting water area for watershed size, and calculates changes between an early and a recent period. Persistent water refers to the report’s Kharif-Rabi-Zaid class.')
    years = common_years(reports)
    if len(years)<2:
        st.info('At least two shared source year labels are needed for comparison.')
        return
    start,end = st.select_slider('Comparison years',options=years,value=(years[0],years[-1]))
    try:
        result = compare_reports(reports,start,end)
    except ValueError as exc:
        st.info(str(exc))
        return
    for title, paragraph in findings(result):
        with st.container(border=True):
            st.markdown(f'**{title}**')
            st.write(paragraph)
    comparison = result['comparison']
    colors = {'Khed':'#24607d','Mawal':'#9a6317'}
    baseline_range = str(result['baseline_labels'][0]) if len(result['baseline_labels'])==1 else f"{result['baseline_labels'][0]}–{result['baseline_labels'][-1]}"
    recent_range = str(result['recent_labels'][0]) if len(result['recent_labels'])==1 else f"{result['recent_labels'][0]}–{result['recent_labels'][-1]}"
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('**Persistent water as a share of watershed area**')
        fig = px.bar(comparison,x='watershed',y='latest_long_persistence_share_pct',text_auto='.2f',color='watershed',color_discrete_map=colors,
                     labels={'watershed':'Watershed','latest_long_persistence_share_pct':'Watershed area (%)'})
        fig.update_yaxes(rangemode='tozero')
        fig.update_layout(showlegend=False)
        plotly_chart(fig,width='stretch')
        st.caption(f"Reported year {result['year_labels'][-1]}. Uses each report’s basin area as the denominator.")
    with c2:
        st.markdown('**Change in mean persistent water area**')
        fig = px.bar(comparison,x='watershed',y='recent_change_pct',text_auto='.1f',color='watershed',color_discrete_map=colors,
                     labels={'watershed':'Watershed','recent_change_pct':'Recent mean vs baseline mean (%)'})
        fig.add_hline(y=0,line_color='#536571')
        fig.update_layout(showlegend=False)
        plotly_chart(fig,width='stretch')
        st.caption(f"Baseline: {baseline_range}; recent: {recent_range}. Windows do not overlap.")
    st.markdown('**Year-to-year changes relative to each watershed’s baseline**')
    plotly_chart(px.line(result['normalized'],x='source_year_label',y='relative_to_baseline_pct',color='watershed',markers=True,color_discrete_map=colors,
                          labels={'source_year_label':'Reported year','relative_to_baseline_pct':'Baseline mean = 100','watershed':'Watershed'}).add_hline(y=100,line_dash='dash'),width='stretch')
    st.caption('A value of 100 equals that watershed’s baseline mean; 90 means 10% below it. This makes relative changes comparable despite different watershed sizes. Individual years can move in the opposite direction from a multi-year average. A zero baseline produces no percentage or index, rather than infinity.')
    st.markdown('**Modelled water balance on matching hydrology periods**')
    h = result['hydrology']
    plotly_chart(px.line(h,x='period',y='modelled_water_balance_mm',color='watershed',markers=True,color_discrete_map=colors,
                          labels={'period':'Explicit hydrology period','modelled_water_balance_mm':'Modelled vertical balance (mm)','watershed':'Watershed'}).add_hline(y=0,line_color='#536571'),width='stretch')
    st.caption(f"Hydrology uses its separate shared period series ({result['hydrology_periods'][0]} to {result['hydrology_periods'][-1]}); it is not filtered or joined using the water chart’s single-year labels, whose start/end-year convention is unconfirmed.")
    st.markdown('**What to investigate next**')
    st.write('Use waterbody-level boundaries and intervention dates to check where changes occurred and whether they precede or follow specific works. Rainfall and upstream/downstream conditions are possible explanations to test, not causes established by these comparisons. The current village work totals cannot supply that attribution.')
    st.caption('Calculation table. Area shares and changes in area have different denominators; each column identifies its units.')
    st.dataframe(comparison.rename(columns={
        'watershed':'Watershed','location_id':'Watershed ID','watershed_area_ha':'Watershed area (ha)',
        'latest_source_label':'Latest reported year','latest_long_persistence_ha':'Latest persistent water (ha)',
        'latest_long_persistence_share_pct':'Latest share of watershed (%)','latest_long_to_kharif_pct':'Latest persistent / Kharif extent (%)',
        'baseline_start':'Baseline start','baseline_end':'Baseline end','recent_start':'Recent start','recent_end':'Recent end',
        'baseline_mean_ha':'Baseline mean (ha)','recent_mean_ha':'Recent mean (ha)','recent_change_pct':'Change in period means (%)',
        'first_to_latest_change_pct':'First-to-latest change (%)','slope_ha_per_source_year':'Fitted slope (ha / reported year)'}),hide_index=True,width='stretch')
    st.download_button('Download comparative findings CSV',sanitize_dataframe(comparison).to_csv(index=False).encode(),'watershed-comparison.csv','text/csv')
    text = '\n\n'.join(f'{title}\n{paragraph}' for title,paragraph in findings(result))
    text += '\n\nSources and snapshot dates:\n' + '\n'.join(f"{name.title()}: {report['provenance']['report_url']} (retrieved {report['provenance']['retrieved_at']})" for name, report in reports.items())
    st.download_button('Download findings text',text.encode(),'watershed-findings.txt','text/plain')
