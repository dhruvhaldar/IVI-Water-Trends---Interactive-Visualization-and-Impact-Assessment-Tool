"""Read data from two public CoRE Stack reports without executing their scripts.

Report HTML is a presentation endpoint, not the older authenticated API client's
JSON schema. A dedicated adapter preserves source classes, units and provenance.
"""
import ast
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from urllib.parse import urlencode

import pandas as pd
import requests

SOURCES = {
    'khed': {'state': 'maharashtra', 'district': 'pune', 'block': 'khed', 'uid': '18_108086'},
    'mawal': {'state': 'maharashtra', 'district': 'pune', 'block': 'mawal', 'uid': '18_70700'},
}
REPORT_ENDPOINT = 'https://geoserver.core-stack.org/api/v1/generate_mws_report/'
WFS_ENDPOINT = 'https://geoserver.core-stack.org:8443/geoserver/mws_layers/ows'
SNAPSHOTS = Path(__file__).resolve().parent / 'data/core_stack'
# These are library-compatible labels, not a new ecological classification.
WATER_CLASSES = [('kharifData', 'Kharif', 'monsoon'),
                 ('rabiData', 'Kharif-Rabi', 'winter'),
                 ('zaidData', 'Kharif-Rabi-Zaid', 'summer')]
ARRAY_PATTERN = re.compile(r"const\s+(\w+)\s*=\s*JSON\.parse\(\s*'((?:\\.|[^'\\])*)'\s*\)")
SUMMARY_FIELDS = {
    'tbl-area': ('watershed_area_ha', 'ha'), 'tbl-perimeter': ('perimeter_km', 'km'),
    'tbl-max-elev': ('maximum_elevation_m', 'm'), 'tbl-min-elev': ('minimum_elevation_m', 'm'),
    'tbl-relief': ('relief_m', 'm'), 'tbl-drainage-length': ('drainage_length_km', 'km'),
    'tbl-drainage-density': ('drainage_density_per_km', '1/km'),
    'tbl-aquifer': ('aquifer', ''), 'tbl-soge': ('groundwater_extraction_status_2020', ''),
    'tbl-soge-dev': ('groundwater_extraction_2020_pct', '%'),
    'tbl-water-balance': ('reported_water_balance_trend', ''),
    'tbl-mean-water-balance': ('reported_mean_annual_water_balance_mm', 'mm'),
}


class SummaryCells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells, self.active = {}, None

    def handle_starttag(self, tag, attrs):
        cell_id = dict(attrs).get('id')
        if tag == 'td' and cell_id in SUMMARY_FIELDS:
            self.active = cell_id
            self.cells[cell_id] = ''

    def handle_data(self, data):
        if self.active:
            self.cells[self.active] += data

    def handle_endtag(self, tag):
        if tag == 'td':
            self.active = None


def report_url(block):
    return REPORT_ENDPOINT + '?' + urlencode(SOURCES[block])


def wfs_params(block):
    info = SOURCES[block]
    return {'service':'WFS', 'version':'1.0.0', 'request':'GetFeature',
            'typeName':f'mws_layers:deltaG_well_depth_pune_{block}',
            'outputFormat':'application/json', 'CQL_FILTER':f"uid='{info['uid']}'"}


def parse_report(html, block):
    if block not in SOURCES or len(html.encode()) > 4 * 1024 * 1024:
        raise ValueError('Unsupported report or report exceeds 4 MB.')
    arrays = {}
    for name, literal in ARRAY_PATTERN.findall(html):
        # Only a quoted string literal is parsed; never run remote JavaScript.
        value = json.loads(ast.literal_eval("'" + literal + "'"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'Invalid JSON number: {x}')))
        if isinstance(value, list):
            arrays[name] = value
    years = arrays.get('waterYears', [])
    if not years or len(set(years)) != len(years) or not all(re.fullmatch(r'\d{4}', str(y)) for y in years):
        raise ValueError('Report water-year labels are missing, duplicated or malformed; source format may have changed.')
    for key, _, _ in WATER_CLASSES:
        values = arrays.get(key, [])
        if len(values) != len(years) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f'Invalid or misaligned water-area series: {key}.')
    # Validate every other group used by the UI; missing data is not padded with zeros.
    for labels, keys in [('wbYears',['dgData']), ('cropYears',['single','double','triple','uncrop']),
                         ('dg_years',['mod_weeks','sev_weeks','drysp_all']),
                         ('fortnightLabels',['fortnightPrecipData','fortnightEtData','fortnightRunoffData']),
                         ('villageNames',['swc_works','lr_works','plantation_work','iof_works','ofl_works','ca_works','ofw_works'])]:
        if labels not in arrays or any(len(arrays.get(k, [])) != len(arrays[labels]) for k in keys):
            raise ValueError(f'Report series are missing or misaligned: {labels}.')
        for key in keys:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in arrays[key]):
                raise ValueError(f'Report series has nonnumeric values: {key}.')
        if len(set(arrays[labels])) != len(arrays[labels]):
            raise ValueError(f'Report series has duplicate labels: {labels}.')
    parser = SummaryCells()
    parser.feed(html)
    summary = {}
    for cell_id, (field, unit) in SUMMARY_FIELDS.items():
        text = ' '.join(parser.cells.get(cell_id, '').split())
        if not text:
            raise ValueError(f'Report summary field is missing: {cell_id}.')
        summary[field] = {'value':float(text) if unit else text, 'unit':unit}
    return {'location':dict(SOURCES[block]), 'summary':summary, 'arrays':arrays}


def attach_boundary(report, geojson):
    if geojson.get('crs',{}).get('properties',{}).get('name') not in ['urn:ogc:def:crs:EPSG::4326', 'EPSG:4326', None]:
        raise ValueError('Watershed boundary must use EPSG:4326 coordinates.')
    features = geojson.get('features', [])
    if len(features) != 1 or features[0].get('properties',{}).get('uid') != report['location']['uid']:
        raise ValueError('Boundary response must contain exactly the requested watershed.')
    feature = features[0]
    if feature.get('geometry',{}).get('type') not in ['Polygon','MultiPolygon']:
        raise ValueError('Expected a polygon watershed boundary.')
    report['boundary'] = feature
    annual = []
    for period, value in feature['properties'].items():
        if not re.fullmatch(r'\d{4}_\d{4}',period):
            continue
        values = json.loads(value) if isinstance(value,str) else value
        row = {'period':period.replace('_','-')}
        for key,target in [('Precipitation','precipitation_mm'),('RunOff','runoff_mm'),('ET','evapotranspiration_mm'),('DeltaG','modelled_water_balance_mm')]:
            number = values.get(key)
            if isinstance(number,bool) or not isinstance(number,(int,float)) or not math.isfinite(number):
                raise ValueError(f'Missing/nonfinite annual hydrology value: {period}/{key}.')
            row[target] = number
        annual.append(row)
    if not annual:
        raise ValueError('Boundary layer contains no annual hydrology records.')
    report['annual_hydrology'] = sorted(annual,key=lambda r:r['period'])
    return report


def fetch_bytes(url, params):
    # Callers use the two fixed official hosts; no user-provided URLs or redirects.
    with requests.get(url, params=params, timeout=(10,45), stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        if response.is_redirect:
            raise ValueError('The report service redirected; check its URL before refreshing.')
        payload = bytearray()
        for chunk in response.iter_content(65536):
            payload.extend(chunk)
            if len(payload) > 4*1024*1024:
                raise ValueError('Source response exceeds the 4 MB limit.')
        return bytes(payload)


def fetch_report(block):
    if block not in SOURCES:
        raise ValueError('Only the supplied Khed and Mawal watersheds are configured.')
    html = fetch_bytes(REPORT_ENDPOINT, SOURCES[block])
    boundary = fetch_bytes(WFS_ENDPOINT, wfs_params(block))
    report = attach_boundary(parse_report(html.decode('utf-8'),block),json.loads(boundary))
    report['provenance'] = {'report_url':report_url(block), 'boundary_url':WFS_ENDPOINT+'?'+urlencode(wfs_params(block)),
        'retrieved_at':datetime.now(timezone.utc).isoformat(), 'html_sha256':sha256(html).hexdigest(),
        'boundary_sha256':sha256(boundary).hexdigest(), 'extraction':'Published JSON arrays and named HTML table cells; filtered GeoJSON WFS feature. No script execution or graph digitization.'}
    return report


def load_snapshots():
    return {block:json.loads((SNAPSHOTS/f'{block}.json').read_text()) for block in SOURCES}


def water_dataframe(reports):
    rows = []
    for block,report in reports.items():
        for key,label,season in WATER_CLASSES:
            for year,area in zip(report['arrays']['waterYears'],report['arrays'][key],strict=True):
                rows.append({'location_id':report['location']['uid'], 'year':int(year), 'season':season,
                    'water_area_ha':area, 'source_class':label, 'source_year_label':str(year), 'block':block,
                    'source_url':report['provenance']['report_url'], 'retrieved_at':report['provenance']['retrieved_at'],
                    'data_quality':'published_report_not_independently_validated'})
    return pd.DataFrame(rows)


def table(report, group):
    a = report['arrays']
    if group == 'Annual hydrology':
        return pd.DataFrame(report['annual_hydrology'])
    if group == 'Fortnightly hydrology':
        return pd.DataFrame({'date':a['fortnightLabels'],'precipitation_mm':a['fortnightPrecipData'],
                             'evapotranspiration_mm':a['fortnightEtData'],'runoff_mm':a['fortnightRunoffData']})
    if group == 'Cropping':
        return pd.DataFrame({'source_year_label':a['cropYears'],'single_crop_pct':a['single'], 'double_crop_pct':a['double'],
                             'triple_crop_pct':a['triple'],'uncropped_pct':a['uncrop']})
    if group == 'Drought':
        return pd.DataFrame({'source_year_label':a['dg_years'],'moderate_drought_weeks':a['mod_weeks'],
                             'severe_drought_weeks':a['sev_weeks'],'dry_spell_weeks':a['drysp_all']})
    if group == 'Village works':
        return pd.DataFrame({'village':a['villageNames'], 'soil_water_conservation_works':a['swc_works'],
            'land_restoration_works':a['lr_works'], 'plantation_works':a['plantation_work'],
            'irrigation_on_farm_works':a['iof_works'], 'irrigation_site_livelihood_works':a['ofw_works'],
            'off_farm_livelihood_works':a['ofl_works'], 'community_asset_works':a['ca_works']})
    raise ValueError('Unknown report table.')
