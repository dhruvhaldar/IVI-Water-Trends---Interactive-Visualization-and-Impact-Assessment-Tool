"""Physical mesh checks and bounded Phase 1 UI regression tests."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from streamlit.testing.v1 import AppTest

import core_stack_reports as reports
import terrain_3d as terrain

ROOT=Path(__file__).resolve().parents[1]


def test_real_watershed_dem_meshes():
    for block,report in reports.load_snapshots().items():
        mesh,payload,meta=terrain.load_terrain(block,report)
        assert sha256(payload).hexdigest()==meta['sha256']
        assert meta['uid']==report['location']['uid']
        assert mesh['grid_shape']==[192,192]
        points,faces=mesh['points'],mesh['triangles']
        assert np.isfinite(points).all()
        assert len(points)<192**2 and len(faces)<2*192**2
        assert faces.min()>=0 and faces.max()<len(points)
        normals=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
        assert (normals[:,2]>0).all()
        assert points[:,2].min()==pytest.approx(report['summary']['minimum_elevation_m']['value'])
        assert mesh['horizontal_crs']=='EPSG:32643'


def test_display_exaggeration_preserves_source_values():
    report=reports.load_snapshots()['khed']
    mesh,_,_=terrain.load_terrain('khed',report)
    normal=terrain.figure(mesh,1).data[0]
    exaggerated=terrain.figure(mesh,3).data[0]
    np.testing.assert_allclose(normal.z,mesh['points'][:,2])
    z0=mesh['points'][:,2].min()
    np.testing.assert_allclose(exaggerated.z-z0,(normal.z-z0)*3)
    np.testing.assert_allclose(exaggerated.customdata,normal.customdata)
    np.testing.assert_allclose(exaggerated.intensity,normal.intensity)


def test_polygon_hole_and_nodata_are_not_bridged():
    transform=from_origin(73.0,19.0,.001,.001)
    values=np.arange(100,dtype='float32').reshape(10,10)+600
    values[2,2]=-9999
    geometry={'type':'Polygon','coordinates':[
        [[73,18.99],[73.01,18.99],[73.01,19],[73,19],[73,18.99]],
        [[73.004,18.994],[73.006,18.994],[73.006,18.996],[73.004,18.996],[73.004,18.994]]
    ]}
    with MemoryFile() as mem:
        with mem.open(driver='GTiff',height=10,width=10,count=1,dtype='float32',crs='EPSG:4326',transform=transform,nodata=-9999) as dataset:
            dataset.write(values,1)
        mesh=terrain.read_mesh(mem.read(),geometry)
    assert mesh['valid_pixel_count']==95
    assert not np.isin(mesh['points'][:,2],[622,644,645,654,655]).any()
    # 9x9 quads would give 162 triangles; holes/nodata remove more than their own pixels.
    assert len(mesh['triangles'])<162


def test_vtk_export_is_unexaggerated():
    pv=pytest.importorskip('pyvista')
    from tempfile import TemporaryDirectory
    mesh,_,_=terrain.load_terrain('khed',reports.load_snapshots()['khed'])
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'terrain.vtp';p.write_bytes(terrain.vtk_bytes(mesh));surface=pv.read(p)
        np.testing.assert_allclose(surface.points,mesh['points'])
        np.testing.assert_allclose(surface['elevation_m'],mesh['points'][:,2])
        assert surface.n_cells==len(mesh['triangles'])


def test_terrain_ui_for_both_watersheds():
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
    assert not app.exception and not app.error
    next(s for s in app.selectbox if s.label=='Terrain watershed').set_value('mawal').run(timeout=40)
    assert not app.exception and not app.error
    assert next(m for m in app.metric if m.label=='Sampled maximum elevation').value=='1,140.6 m'
    assert any('differs from the report' in i.value for i in app.info)


def test_color_maps_and_lighting_change_only_display():
    mesh,_,_=terrain.load_terrain('mawal',reports.load_snapshots()['mawal'])
    original=terrain.figure(mesh).data[0]
    assert original.cmin==pytest.approx(613.5)
    assert original.cmax==pytest.approx(1140.6400146484375)
    for palette in terrain.PALETTES:
        changed=terrain.figure(mesh,palette=palette,shading='Uniform lighting',color_range=(650,900)).data[0]
        for field in ['x','y','z','i','j','k','intensity','customdata']:
            np.testing.assert_array_equal(getattr(changed,field),getattr(original,field))
        assert changed.cmin==650 and changed.cmax==900
        assert changed.lighting.ambient==1 and changed.lighting.diffuse==0
    assert terrain.figure(mesh,palette='Earth (original)').data[0].colorscale!=original.colorscale


def test_palette_controls_and_descriptions_update():
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
    next(s for s in app.selectbox if s.label=='Elevation color map').set_value('Cividis').run(timeout=40)
    assert not app.exception and not app.error
    assert terrain.PALETTE_DESCRIPTIONS['Cividis'] in [c.value for c in app.caption]
    next(s for s in app.selectbox if s.label=='Terrain lighting').set_value('Uniform lighting').run(timeout=40)
    assert not app.exception
    assert any('removes directional shading' in c.value for c in app.caption)
