"""Report-specific views preserve native units and period labels."""
from io import BytesIO
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st
from chart_appearance import plotly_chart

import core_stack_reports as reports
from core_stack_analysis import render_findings
from ui_definitions import explain
from ivi_water.export_utils import sanitize_dataframe


def render_reports():
    if 'core_reports' not in st.session_state:
        st.session_state.core_reports = reports.load_snapshots()
    st.subheader('CoRE Stack watershed reports')
    st.write('Published data for Khed and Mawal, Pune district, Maharashtra. Saved snapshots load without an API key or network connection.')
    if st.button('Refresh public report data'):
        try:
            with st.spinner('Retrieving the two reports and watershed features...'):
                updated = {block:reports.fetch_report(block) for block in reports.SOURCES}
            st.session_state.core_reports = updated
            st.success('Both reports refreshed for this session.')
        except Exception as exc:
            st.error(f'Refresh failed; existing snapshots retained. {exc}')
    collection = st.session_state.core_reports
    group = st.selectbox('Report dataset', ['Comparative findings','Surface water','Annual hydrology','Fortnightly hydrology','Cropping','Drought','Village works','Watershed boundary','Summary and provenance'])
    explain('Report dataset',group)
    if group == 'Comparative findings':
        c1,c2 = st.columns(2)
        for column, (name, snapshot) in zip([c1,c2], collection.items()):
            column.link_button(f"{name.title()} source report",snapshot['provenance']['report_url'])
            retrieved = datetime.fromisoformat(snapshot['provenance']['retrieved_at']).astimezone(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M IST')
            column.caption(f"Snapshot: {retrieved}")
        render_findings(collection)
        return
    block = st.selectbox('Report watershed', list(collection), format_func=lambda x: f"{x.title()} — {collection[x]['location']['uid']}")
    explain('Report watershed',collection[block]['location']['uid'])
    report = collection[block]
    p = report['provenance']
    retrieved = datetime.fromisoformat(p['retrieved_at']).astimezone(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M IST')
    st.caption(f"Snapshot retrieved: {retrieved}. Report controls below are independent of the sidebar filters.")
    st.link_button('Open original report', p['report_url'])
    summary = report['summary']
    c1,c2,c3 = st.columns(3)
    c1.metric('Watershed area', f"{summary['watershed_area_ha']['value']:,.2f} ha")
    c2.metric('Relief', f"{summary['relief_m']['value']:,.2f} m")
    c3.metric('Reported mean water balance', f"{summary['reported_mean_annual_water_balance_mm']['value']:,.2f} mm")
    st.caption('Water balance is a modelled vertical-flux residual, not a measured aquifer-level change. The annual layer spans 2017–2018 through 2024–2025.')
    if group == 'Surface water':
        frame = reports.water_dataframe({block:report})
        frame = frame[['location_id','source_year_label','source_class','water_area_ha']]
        years = frame.source_year_label.unique().tolist()
        selected_years = st.multiselect('Report year labels', years, default=years)
        frame = frame[frame.source_year_label.isin(selected_years)]
        st.info('The source chart labels are Kharif, Kharif-Rabi and Kharif-Rabi-Zaid. They describe overlapping water-persistence classes; do not add them together. Year labels are preserved as published.')
        fig = px.line(frame,x='source_year_label',y='water_area_ha',color='source_class',markers=True,
                      labels={'source_year_label':'Source year label','water_area_ha':'Water area (ha)','source_class':'Source class'})
        plotly_chart(fig,width='stretch')
        st.caption('Select CoRE Stack reports in the sidebar to use the same 54 observations in the main analysis. The original class and source URL remain in downloads.')
    elif group == 'Watershed boundary':
        feature = report['boundary']
        coordinates = []
        def points(value):
            if isinstance(value,list) and len(value)>=2 and all(isinstance(x,(int,float)) for x in value[:2]):
                coordinates.append(value[:2])
            else:
                for item in value:
                    points(item)
        points(feature['geometry']['coordinates'])
        view = pdk.ViewState(longitude=sum(x[0] for x in coordinates)/len(coordinates),latitude=sum(x[1] for x in coordinates)/len(coordinates),zoom=11)
        layer = pdk.Layer('GeoJsonLayer', data={'type':'FeatureCollection','features':[feature]}, filled=True, stroked=True,
                          get_fill_color=[36,96,125,65], get_line_color=[36,96,125,255], line_width_min_pixels=2)
        st.pydeck_chart(pdk.Deck(layers=[layer],initial_view_state=view,map_style=None))
        st.caption('Actual watershed geometry in EPSG:4326. Background map tiles require internet; saved report values do not. This is a boundary map, not a terrain elevation model.')
        st.download_button('Download watershed GeoJSON',json.dumps({'type':'FeatureCollection','features':[feature]}),f'{block}-watershed.geojson','application/geo+json')
        return
    elif group == 'Summary and provenance':
        frame = pd.DataFrame([{'metric':k,**value} for k,value in summary.items()])
        st.write('The PDF summary table and live HTML table agree for these values. Source narrative interpretations are not treated as additional measured data.')
        st.json(p)
    else:
        frame = reports.table(report, group)
        if group == 'Annual hydrology':
            measures = st.multiselect('Hydrology metrics',frame.columns[1:].tolist(),default=frame.columns[1:].tolist())
            plotly_chart(px.line(frame,x='period',y=measures,markers=True,labels={'period':'Source period','value':'Depth (mm)','variable':'Metric'}),width='stretch')
            st.caption('Modelled balance = precipitation − evapotranspiration − runoff. Lateral inflows and subsurface exchange are not included. Missing 2025–2026 observations are not replaced with zero.')
        elif group == 'Fortnightly hydrology':
            plotly_chart(px.line(frame,x='date',y=frame.columns[1:].tolist(),labels={'date':'Fortnight label','value':'Depth (mm)','variable':'Metric'}),width='stretch')
        elif group == 'Cropping':
            plotly_chart(px.bar(frame,x='source_year_label',y=frame.columns[1:].tolist(),labels={'source_year_label':'Source year label','value':'Reported area (%)','variable':'Cropping class'}),width='stretch')
            st.caption('Percentages are the report’s single/double/triple/uncropped series. They are not crop yield in tonnes per hectare.')
        elif group == 'Drought':
            plotly_chart(px.bar(frame,x='source_year_label',y=frame.columns[1:].tolist(),barmode='group',labels={'source_year_label':'Source year label','value':'Weeks','variable':'Indicator'}),width='stretch')
            st.caption('Drought and dry-spell weeks are retained as published. The report’s 2025 zero-rainfall narrative is not evidence of an observed zero: the annual hydrology layer has no 2025–2026 record.')
        elif group == 'Village works':
            st.caption('Village-level work-category counts have no construction dates or farm-pond identifiers. They cannot be converted into pond_presence or an intervention before/after assessment. Villages can intersect multiple watersheds; do not sum populations or counts across reports as unique totals.')
    st.dataframe(frame,hide_index=True,width='stretch')
    st.download_button('Download report table CSV',sanitize_dataframe(frame).to_csv(index=False).encode(),f'{block}-{group.lower().replace(" ","-")}.csv','text/csv')
    buffer = BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as archive:
        archive.writestr('snapshot.json',json.dumps(report,indent=2))
        archive.writestr('water-observations.csv',reports.water_dataframe({block:report}).to_csv(index=False))
        archive.writestr('annual-hydrology.csv',reports.table(report,'Annual hydrology').to_csv(index=False))
    st.download_button('Download report data package',buffer.getvalue(),f'{block}-report-data.zip','application/zip')
