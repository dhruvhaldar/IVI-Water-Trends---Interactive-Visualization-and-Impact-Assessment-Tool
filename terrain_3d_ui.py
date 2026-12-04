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
    displayed=terrain.figure(mesh,scale,palette,color_range,shading)
    # Older supported Streamlit versions do not expose the alt keyword.
    accessible={'alt':f'{block.title()} watershed terrain colored by source elevation, from {minimum:.1f} to {maximum:.1f} metres. Colors and lighting affect display only.'} if 'alt' in inspect.signature(st.plotly_chart).parameters else {}
    st.plotly_chart(displayed,width='stretch',key='real-terrain',**accessible)
    a,b,c=st.columns(3)
    a.metric('Sampled minimum elevation',f'{minimum:,.1f} m')
    b.metric('Sampled maximum elevation',f'{maximum:,.1f} m')
    c.metric('Sampled relief',f'{maximum-minimum:,.1f} m')
    spacing=metadata['mesh_spacing_m']
    st.caption(f"Mesh spacing is approximately {spacing[0]:.0f} m east-west × {spacing[1]:.0f} m north-south on the requested grid. Pixel-center clipping approximates the boundary and removes incomplete or nodata cells; a denser request would not create new source detail.")
    st.write('This phase includes terrain only. Surface-water areas in the reports do not specify waterbody locations, depths or water levels, so no water surfaces, flood extents or simulated flows are placed on the mesh.')
    st.download_button('Download interactive terrain HTML',displayed.to_html(include_plotlyjs=True).encode(),f'{block}-terrain.html','text/html')
    st.download_button('Download DEM subset (GeoTIFF)',payload,f'{block}-dem.tif','image/tiff')
    st.download_button('Download terrain source metadata',json.dumps(metadata,indent=2),f'{block}-terrain-source.json','application/json')
    if st.button('Prepare VTK terrain mesh'):
        try:
            st.download_button('Download physical terrain VTP',terrain.vtk_bytes(mesh),f'{block}-terrain.vtp','application/xml')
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
