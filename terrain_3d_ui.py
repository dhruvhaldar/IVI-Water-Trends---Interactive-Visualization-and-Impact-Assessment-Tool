"""Phase 0 readiness and Phase 1 DEM terrain viewer."""
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import inspect

import pandas as pd
import streamlit as st

import core_stack_reports as reports
import terrain_3d as terrain


def render_terrain():
    st.subheader('3D watershed terrain')
    st.caption('Libraries: Plotly/WebGL for the interactive view; Rasterio and PyProj for DEM processing and projection; PyVista/VTK for optional mesh export.')
    st.write('Phase 1 shows the published elevation raster clipped to the watershed boundary. Rotate to inspect the landform, scroll to zoom, and hover to read elevation. Phase 0 source checks and the later-phase plan are documented below.')
    collection=st.session_state.get('core_reports') or reports.load_snapshots()
    block=st.selectbox('Terrain watershed',list(collection),format_func=lambda x:f"{x.title()} — {collection[x]['location']['uid']}")
    if block is None:
        return
    st.caption(f"{block.title()}: uses watershed {collection[block]['location']['uid']} and its published block DEM. Terrain is not generated from summary statistics.")
    try:
        mesh,payload,metadata=terrain.load_terrain(block,collection[block])
    except (ValueError,OSError) as exc:
        st.error(f'Terrain could not be loaded: {exc}')
        return
    scale=st.slider('Vertical exaggeration',1.0,5.0,1.0,0.5)
    st.caption('1× preserves physical horizontal and vertical proportions. Higher values magnify relief for viewing; elevation colors, hover values and VTK exports retain the original metres.')
    palette=st.selectbox('Elevation color map',list(terrain.PALETTES),key='terrain_palette')
    st.caption(terrain.PALETTE_DESCRIPTIONS[palette])
    shading=st.selectbox('Terrain lighting',['Relief shading','Uniform lighting'],key='terrain_lighting')
    st.caption('Relief shading adds directional light to make ridges and valleys easier to distinguish. Uniform lighting shows only the elevation color map, without directional shadows.' if shading=='Relief shading' else 'Uniform lighting removes directional shading so the surface colors match the elevation scale directly.')
    minimum,maximum=float(mesh['points'][:,2].min()),float(mesh['points'][:,2].max())
    color_range=None
    if maximum>minimum and st.checkbox('Adjust elevation color range',key='terrain_custom_range'):
        color_range=st.slider('Elevation color limits (m)',minimum,maximum,(minimum,maximum))
        st.caption('Narrow the range to distinguish small elevation differences. Values outside the limits use the end colors; original elevations, geometry and exports to VTK are unchanged.')
        if color_range[0]==color_range[1]:
            st.info('Choose two different elevation limits.')
            color_range=None
    view_mesh=mesh
    if st.toggle('Enable elevation threshold',key='terrain_threshold_enabled'):
        st.caption('Filters complete terrain triangles using original elevation_m values, before vertical exaggeration. This changes the displayed and exported mesh; elevation color limits only change the colors.')
        method=st.selectbox('Elevation threshold method',['Between','At or below','At or above'],key='terrain_threshold_method')
        descriptions={'Between':'Keep elevations between the lower and upper limits, including both endpoints.',
                      'At or below':'Keep elevations less than or equal to the upper limit.',
                      'At or above':'Keep elevations greater than or equal to the lower limit.'}
        st.caption(descriptions[method])
        lower=st.number_input('Lower elevation threshold (m)',min_value=minimum,max_value=maximum,value=minimum,format='%.3f',key=f'{block}_threshold_lower') if method!='At or below' else minimum
        upper=st.number_input('Upper elevation threshold (m)',min_value=minimum,max_value=maximum,value=maximum,format='%.3f',key=f'{block}_threshold_upper') if method!='At or above' else maximum
        rule=st.selectbox('Threshold triangle selection',list(terrain.THRESHOLD_RULES),key='terrain_threshold_rule')
        if rule is None:
            return
        st.caption(terrain.THRESHOLD_RULES[rule])
        invert=st.toggle('Invert elevation threshold',key='terrain_threshold_invert')
        st.caption('Invert retains the triangles rejected by this rule and removes those it would keep. Cells are selected whole; the surface is not cut at an interpolated contour.')
        if lower>upper:
            st.info('The lower threshold must not exceed the upper threshold. Correct the limits to view or export the selection.')
            return
        view_mesh=terrain.threshold_mesh(mesh,lower,upper,rule,invert)
        retained=len(view_mesh['triangles'])
        st.caption(f"Retained {retained:,} of {len(mesh['triangles']):,} terrain triangles ({retained/len(mesh['triangles'])*100:.1f}%). This is a triangle-count fraction, not a measured water or flood area.")
    # Keep the source color range while thresholding, so colors remain comparable.
    displayed=terrain.figure(view_mesh,scale,palette,color_range if color_range is not None else ((minimum,maximum) if minimum<maximum else None),shading,dark=st.context.theme.type=='dark') if len(view_mesh['triangles']) else None
    # Older supported Streamlit versions do not expose the alt keyword.
    accessible={'alt':f'{block.title()} watershed terrain colored by source elevation, from {minimum:.1f} to {maximum:.1f} metres. '+(f"Elevation threshold retains {len(view_mesh['triangles'])} of {len(mesh['triangles'])} source triangles." if 'threshold' in view_mesh else 'The full source terrain is shown.')} if 'alt' in inspect.signature(st.plotly_chart).parameters else {}
    if displayed is not None:
        displayed.update_layout(meta={'watershed_id':collection[block]['location']['uid'],'threshold':view_mesh.get('threshold'),'vertical_exaggeration':scale})
        st.plotly_chart(displayed,width='stretch',key='real-terrain',**accessible)
    else:
        st.info('No complete terrain triangles match this threshold. Widen the limits, change the triangle-selection rule, invert the threshold, or disable thresholding.')
    if 'threshold' in view_mesh and len(view_mesh['points']):
        st.caption(f"Selected vertices span {view_mesh['points'][:,2].min():,.3f}–{view_mesh['points'][:,2].max():,.3f} m; whole-cell rules can retain boundary vertices outside the limits. Summary metrics below describe the full source terrain.")
    a,b,c=st.columns(3)
    a.metric('Sampled minimum elevation',f'{minimum:,.1f} m')
    b.metric('Sampled maximum elevation',f'{maximum:,.1f} m')
    c.metric('Sampled relief',f'{maximum-minimum:,.1f} m')
    spacing=metadata['mesh_spacing_m']
    st.caption(f"Mesh spacing is approximately {spacing[0]:.0f} m east-west × {spacing[1]:.0f} m north-south on the requested grid. Pixel-center clipping approximates the boundary and removes incomplete or nodata cells; a denser request would not create new source detail.")
    st.write('This phase includes terrain only. Surface-water areas in the reports do not specify waterbody locations, depths or water levels, so no water surfaces, flood extents or simulated flows are placed on the mesh.')
    if displayed is not None:
        st.download_button('Download interactive terrain HTML',displayed.to_html(include_plotlyjs=True).encode(),f'{block}-terrain.html','text/html')
    st.download_button('Download DEM subset (GeoTIFF)',payload,f'{block}-dem.tif','image/tiff')
    export_metadata={**metadata, 'threshold':view_mesh.get('threshold'), 'display':{'palette':palette,'lighting':shading,'vertical_exaggeration':scale,'color_range_m':color_range or [minimum,maximum]}}
    st.caption('The GeoTIFF download remains the original DEM subset. HTML and VTP downloads use the thresholded selection; VTP coordinates and elevations remain physical and unexaggerated.')
    st.download_button('Download terrain source metadata',json.dumps(export_metadata,indent=2),f'{block}-terrain-source.json','application/json')
    if st.button('Prepare VTK terrain mesh',disabled=displayed is None):
        try:
            st.download_button('Download physical terrain VTP',terrain.vtk_bytes(view_mesh),f'{block}-terrain.vtp','application/xml')
        except ValueError as exc:
            st.info(str(exc))
    with st.expander('Phase 0: source checks and interpretation'):
        stamp=datetime.fromisoformat(metadata['retrieved_at']).astimezone(ZoneInfo('Asia/Kolkata')).strftime('%d %b %Y, %H:%M IST')
        st.write(f"DEM coverage: {metadata['coverage']}. Retrieved {stamp}. Source elevation is in metres according to the report legend. The vertical datum and survey accuracy have not been independently established.")
        st.link_button('Open DEM request',metadata['source_url'])
        summary=collection[block]['summary']
        st.dataframe(pd.DataFrame([
            {'Check':'Minimum elevation (m)','Report summary':summary['minimum_elevation_m']['value'],'Clipped DEM':minimum},
            {'Check':'Maximum elevation (m)','Report summary':summary['maximum_elevation_m']['value'],'Clipped DEM':maximum},
        ]),hide_index=True)
        if abs(maximum-summary['maximum_elevation_m']['value'])>1:
            st.info(f"The sampled DEM maximum differs from the report summary by {maximum-summary['maximum_elevation_m']['value']:+.2f} m. Both source values are retained; the reason for the difference is unverified. This is a visualization, not a surveyed engineering surface.")
        st.write('Coordinates are projected from EPSG:4326 to UTM zone 43N (EPSG:32643) so both horizontal axes use metres. Local east/north coordinates subtract the documented UTM origin for rendering stability. Elevation is not shifted. The VTP file stores the origin and CRS so absolute projected coordinates can be recovered.')
    with st.expander('3D implementation phases'):
        st.markdown('''- **Phase 0 — complete:** verify DEM service, watershed identity, CRS, nodata handling, units, response size and source provenance; document the rendering choice and data gaps.
- **Phase 1 — complete:** bounded, real DEM terrain; watershed clipping; rotation, zoom, elevation colors and explicit vertical exaggeration; HTML, GeoTIFF and physical VTK mesh exports.
- **Phase 2 — not implemented:** georeferenced waterbody and drainage overlays, after verifying their feature geometry and attributes.
- **Phase 3 — not implemented:** temporal water/land-cover overlays with validated year conventions.
- **Phase 4 — not implemented:** calibrated hydrological or hydraulic scenarios, requiring additional model inputs and validation.''')
