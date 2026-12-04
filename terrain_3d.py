"""Phase 1: source DEM -> masked, projected terrain mesh. No synthetic terrain."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import plotly.graph_objects as go
import pyproj
import rasterio
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile

import core_stack_reports as reports

WCS_ENDPOINT = 'https://geoserver.core-stack.org:8443/geoserver/dem/ows'
GRID_SIZE = 192
PALETTES = {
    'Blue–yellow–red': 'RdYlBu_r',
    'Viridis': 'Viridis',
    'Cividis': 'Cividis',
    'Earth (original)': 'Earth',
}
PALETTE_DESCRIPTIONS = {
    'Blue–yellow–red':'Low elevations are blue, middle elevations pale yellow, and high elevations red within the selected elevation range.',
    'Viridis':'Dark purple through green to yellow as elevation increases. A sequential palette with a consistent lightness progression.',
    'Cividis':'Dark blue through gray to yellow as elevation increases. A sequential option designed to remain readable with common color-vision deficiencies.',
    'Earth (original)':'The previous brown–cream–teal palette, retained for comparison with earlier views.',
}


def geometry_points(geometry):
    def flatten(value):
        if len(value) >= 2 and all(isinstance(v,(int,float)) for v in value[:2]):
            yield value[:2]
        else:
            for child in value:
                yield from flatten(child)
    return np.asarray(list(flatten(geometry['coordinates'])),dtype=float)


def coverage_parameters(block, report):
    if block not in reports.SOURCES or report['location']['uid'] != reports.SOURCES[block]['uid']:
        raise ValueError('Only the two configured report watersheds are supported.')
    coords = geometry_points(report['boundary']['geometry'])
    minimum, maximum = coords.min(axis=0)-0.0003, coords.max(axis=0)+0.0003
    return {'service':'WCS','version':'1.0.0','request':'GetCoverage',
            'coverage':f'dem:pune_{block}_dem_raster','CRS':'EPSG:4326',
            'BBOX':','.join(str(v) for v in [*minimum,*maximum]),
            'WIDTH':GRID_SIZE,'HEIGHT':GRID_SIZE,'FORMAT':'GeoTIFF'}


def read_mesh(payload, geometry):
    """Preserve elevation values; remove nodata/outside pixels and incomplete cells."""
    with MemoryFile(payload) as memory:
        with memory.open() as dataset:
            if dataset.crs is None or dataset.width > 256 or dataset.height > 256 or dataset.count != 1:
                raise ValueError('Expected a georeferenced, single-band DEM no larger than 256 × 256.')
            if dataset.crs.to_epsg() != 4326:
                raise ValueError('Expected the requested EPSG:4326 DEM.')
            elevation = dataset.read(1,masked=True)
            inside = geometry_mask([geometry],out_shape=elevation.shape,transform=dataset.transform,invert=True)
            valid = inside & ~np.ma.getmaskarray(elevation) & np.isfinite(elevation.data)
            if np.count_nonzero(valid)<4:
                raise ValueError('DEM has too few valid pixels inside the watershed.')
            if ((elevation.data[valid]<-500) | (elevation.data[valid]>9000)).any():
                raise ValueError('DEM elevations are outside plausible metre-based limits.')
            rows,cols = np.indices(elevation.shape)
            # Pixel centers, not pixel corners; request CRS has longitude first.
            lon = dataset.transform.c+(cols+0.5)*dataset.transform.a+(rows+0.5)*dataset.transform.b
            lat = dataset.transform.f+(cols+0.5)*dataset.transform.d+(rows+0.5)*dataset.transform.e
    transform = pyproj.Transformer.from_crs('EPSG:4326','EPSG:32643',always_xy=True)
    east,north = transform.transform(lon,lat)
    origin = [float(east[valid].mean()),float(north[valid].mean())]
    indices = np.full(valid.shape,-1,dtype=int)
    indices[valid] = np.arange(valid.sum())
    # Require every corner of a quad to be valid: avoid bridging nodata and holes.
    quad = valid[:-1,:-1] & valid[1:,:-1] & valid[:-1,1:] & valid[1:,1:]
    rr,cc = np.nonzero(quad)
    a,b,c,d = indices[rr,cc],indices[rr,cc+1],indices[rr+1,cc],indices[rr+1,cc+1]
    triangles = np.vstack([np.column_stack([a,c,b]),np.column_stack([b,c,d])])
    if not len(triangles):
        raise ValueError('No complete terrain cells remain after clipping.')
    # Remove unused vertices at the clipped boundary.
    used = np.unique(triangles)
    remap = np.full(int(valid.sum()),-1,dtype=int);remap[used]=np.arange(len(used))
    points = np.column_stack([east[valid]-origin[0],north[valid]-origin[1],elevation.data[valid]])[used]
    return {'points':points,'triangles':remap[triangles],'origin_utm_m':origin,'horizontal_crs':'EPSG:32643',
            'grid_shape':list(valid.shape), 'valid_pixel_count':int(valid.sum()),
            'mesh_spacing_m':[float(np.median(np.abs(np.diff(east,axis=1)))),float(np.median(np.abs(np.diff(north,axis=0))))]}


def fetch_terrain(block, report):
    params = coverage_parameters(block,report)
    payload = reports.fetch_bytes(WCS_ENDPOINT,params)
    mesh = read_mesh(payload,report['boundary']['geometry'])
    metadata = {'block':block,'uid':report['location']['uid'],'source_url':WCS_ENDPOINT+'?'+urlencode(params),
                'retrieved_at':datetime.now(timezone.utc).isoformat(),'sha256':sha256(payload).hexdigest(),
                'coverage':params['coverage'],'request_grid':[GRID_SIZE,GRID_SIZE],
                'horizontal_crs':'EPSG:32643','elevation_units':'m (source report legend)',
                'vertical_datum':'Not independently established','resampling':'Server output grid; native resolution not increased by requesting this grid.',
                'mesh_spacing_m':mesh['mesh_spacing_m']}
    return payload,metadata


def load_terrain(block, report):
    path = reports.SNAPSHOTS/f'{block}_dem.tif'
    meta = json.loads((reports.SNAPSHOTS/f'{block}_terrain.json').read_text())
    payload = path.read_bytes()
    if sha256(payload).hexdigest()!=meta['sha256'] or meta['uid']!=report['location']['uid']:
        raise ValueError('Saved DEM integrity or watershed identity check failed.')
    return read_mesh(payload,report['boundary']['geometry']),payload,meta


THRESHOLD_RULES = {
    'All vertices':'Keep a triangle only when all three source elevations satisfy the selected limits. This matches point-data thresholding with All Scalars enabled.',
    'Any vertex':'Keep a triangle when at least one vertex satisfies the limits. Retained triangles can include vertices outside the limits.',
    'Elevation interval intersects':'Keep a triangle when its minimum-to-maximum elevation interval intersects the limits, even when none of its vertices falls inside the interval.',
}


def threshold_mesh(mesh, lower, upper, rule='All vertices', invert=False):
    """Inclusive elevation threshold on whole triangle cells, before exaggeration.

    Invert complements the retained-cell decision. Cells are never sliced and
    no boundary vertices or interpolated elevation values are introduced.
    """
    if not np.isfinite([lower,upper]).all() or lower>upper:
        raise ValueError('Threshold limits must be finite, with lower no greater than upper.')
    if rule not in THRESHOLD_RULES:
        raise ValueError('Choose a supported triangle-selection rule.')
    points,faces=mesh['points'],mesh['triangles']
    heights=points[faces,2]
    inside=(heights>=lower)&(heights<=upper)
    if rule=='All vertices':
        keep=inside.all(axis=1)
    elif rule=='Any vertex':
        keep=inside.any(axis=1)
    else:
        keep=(heights.min(axis=1)<=upper)&(heights.max(axis=1)>=lower)
    if invert:
        keep=~keep
    selected=faces[keep]
    used=np.unique(selected)
    remap=np.full(len(points),-1,dtype=int)
    remap[used]=np.arange(len(used))
    result=dict(mesh)
    result.update(points=points[used].copy(),triangles=remap[selected],
        elevation_origin_m=mesh.get('elevation_origin_m',float(points[:,2].min()) if len(points) else 0),
        threshold={'lower_m':float(lower),'upper_m':float(upper),'rule':rule,'invert':bool(invert),
                   'source_triangles':len(faces),'retained_triangles':len(selected)})
    return result


def figure(mesh, exaggeration=1.0, palette='Blue–yellow–red', color_range=None, shading='Relief shading', dark=False):
    if not 1<=exaggeration<=5:
        raise ValueError('Vertical scale must be between 1 and 5.')
    if palette not in PALETTES:
        raise ValueError('Choose a supported terrain color map.')
    if shading not in ['Relief shading','Uniform lighting']:
        raise ValueError('Choose a supported lighting mode.')
    points,faces = mesh['points'],mesh['triangles']
    lower,upper = color_range if color_range is not None else (float(points[:,2].min()),float(points[:,2].max()))
    if not np.isfinite([lower,upper]).all() or lower>upper:
        raise ValueError('Color range must have finite, ordered elevation limits.')
    if color_range is not None and lower==upper:
        raise ValueError('Custom color limits must differ.')
    # A constant-elevation DEM still needs a nonzero display range.
    if lower==upper:
        lower,upper=lower-0.5,upper+0.5
    lighting = dict(ambient=.45,diffuse=.8,specular=.05,roughness=.9) if shading=='Relief shading' else dict(ambient=1,diffuse=0,specular=0)
    z0 = mesh.get('elevation_origin_m',float(points[:,2].min()))
    fig=go.Figure(go.Mesh3d(x=points[:,0],y=points[:,1],z=z0+(points[:,2]-z0)*exaggeration,
            i=faces[:,0],j=faces[:,1],k=faces[:,2],intensity=points[:,2],customdata=points[:,2],
            colorscale=([[0,'#456cdb'],[.25,'#69b5db'],[.5,'#fff0b0'],[.75,'#f5ab60'],[1,'#db5b50']] if dark and palette=='Blue–yellow–red' else PALETTES[palette]),cmin=lower,cmax=upper,cauto=False,
            colorbar=dict(title='Elevation (m)',tickformat=',.0f'),flatshading=False,
            hovertemplate='East: %{x:,.0f} m<br>North: %{y:,.0f} m<br>Source elevation: %{customdata:,.1f} m<extra></extra>',
            lighting=lighting,lightposition=dict(x=-10000,y=10000,z=20000),name='Source DEM'))
    fig.update_layout(height=580,margin=dict(l=0,r=0,t=25,b=0),scene=dict(aspectmode='data',
        xaxis_title='Local east (m)',yaxis_title='Local north (m)',
        zaxis_title='Elevation (m)' if exaggeration==1 else f'Display elevation ({exaggeration:g}× vertical)',
        camera=dict(eye=dict(x=1.5,y=-1.6,z=1.2)),bgcolor='#1d2b36' if dark else '#f5f8fa'),
        template='plotly_dark' if dark else 'plotly_white',paper_bgcolor='rgba(0,0,0,0)',uirevision='terrain-camera')
    return fig


def vtk_bytes(mesh):
    """Export the physical, unexaggerated mesh as scientific VTK PolyData."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ValueError('Install the existing frontend extras to enable VTK export.') from exc
    from tempfile import TemporaryDirectory
    faces=np.column_stack([np.full(len(mesh['triangles']),3),mesh['triangles']]).ravel()
    surface=pv.PolyData(mesh['points'],faces)
    surface.point_data['elevation_m']=mesh['points'][:,2]
    surface.field_data['origin_utm_m']=np.array(mesh['origin_utm_m'])
    surface.field_data['horizontal_crs']=np.array([mesh['horizontal_crs']])
    if 'threshold' in mesh:
        surface.field_data['threshold_json']=np.array([json.dumps(mesh['threshold'])])
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'terrain.vtp';surface.save(path)
        return path.read_bytes()
