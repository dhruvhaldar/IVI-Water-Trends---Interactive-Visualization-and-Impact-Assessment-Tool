# IVI Water Trends - Interactive Visualization and Impact Assessment Tool

A Python-based system for analyzing seasonal surface water trends and assessing the impact of natural resource management (NRM) interventions using CoRE Stack data.

## 🌊 Features

- **Data Integration**: Fetch seasonal surface water data from CoRE Stack APIs
- **Impact Assessment**: Analyze the effectiveness of farm ponds, check dams, and other NRM interventions
- **Interactive Visualizations**: Create stunning charts and dashboards with Plotly
- **Comprehensive Reports**: Generate PDF reports and Short-friendly summaries
- **CLI Tools**: Batch processing and automation capabilities
- **Extensible Design**: Modular architecture for easy customization

## 📋 What's Included

### Core Modules
- **API Client** (`ivi_water/api_client.py`): CoRE Stack integration with caching and retry logic
- **Data Processor** (`ivi_water/data_processor.py`): Data cleaning, merging, and statistical analysis
- **Visualizer** (`ivi_water/visualizer.py`): Interactive charts and 3D visualizations
- **Export Utils** (`ivi_water/export_utils.py`): Report generation and data export
- **CLI Interface** (`ivi_water/cli.py`): Command-line tools for batch processing

### Sample Data & Notebooks
- **Sample Data**: Water trends and NRM impact datasets for testing
- **Getting Started**: Complete demonstration script
- **Documentation**: Comprehensive setup and usage guides

## Local browser dashboard (recommended)

Run from the repository folder:

```bash
./run-dashboard.sh
```

Open http://localhost:8501. The launcher creates `.venv` and installs
`requirements-frontend.txt`; the first run needs an internet connection.
It uses `uv` when available, otherwise Python 3 with `venv` and `pip`.
Python 3.10–3.13 is recommended. Stop with Ctrl+C.

The dashboard includes:

- An automatic offline sample-data view, with no API key needed.
- Water CSV upload and optional NRM CSV upload (20 MB per file).
- Location, season and year filters; interactive seasonal and location charts,
  a heatmap, and a descriptive pond-presence comparison.
- Filtered CSV/Excel, interactive chart HTML, and PDF summary downloads.
- Analysis and Chart studio tabs covering the original library calculations and charts.
- A library export center for all table formats, short summaries, report bundles and static chart exports.
- A Documentation tab explaining data formats, calculations, charts and a complete public-method feature map.

For a manual installation:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-frontend.txt
.venv/bin/python -m streamlit run app.py
```

The Live API tab supports a session-specific CoRE Stack client for spatial units,
observations, trend summaries, elevation and cache controls. Real service compatibility
requires credentials and endpoint verification. Sample figures are demonstration
data, and intervention comparisons do not establish causation. NRM uploads must
have unique location/year keys. All charts and downloads follow the active filters.

### Optional rendering features

For the original 3D renderer and static chart exports:

```bash
./run-dashboard.sh --with-extras
```

This installs PyVista/VTK/Trame and Kaleido in the project virtual environment.
Static chart export also needs an installed Chrome or Chromium browser. The
existing 3D method creates spheres at random positions; it is an illustrative
view, not real terrain. The backend returns the scene as interactive HTML.

All 28 public class methods across the four main library classes are mapped to
app actions in `dashboard_backend.FEATURES`. Private helpers and convenience
aliases are not counted as independent features. API calls require credentials;
renderer availability is distinct from feature wiring. Coverage is checked in
the backend tests so newly added public methods cannot silently go unmapped.

### Earlier frontend found during branch review

`origin/dev` already contains a basic Streamlit `app.py` (branch tip `4762408`,
"feat: add demo mode"). The current dashboard follows that Python/Streamlit
approach on `main`, adds CSV upload, filtering, documentation and exports, and
keeps the current analysis/security library. No old branch was merged.
A fetch and inventory of all 312 remote-tracking refs found no other application
frontend files; several branches contain a generated `debug_chart.html`.

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/ivi-water/ivi-water-trends.git
cd ivi-water-trends

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .   # Remember the dot after -e
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your configuration
# CORE_API_KEY=your_api_key_here
# CORE_API_BASE_URL=https://api.corestack.org/v1
# DATA_DIR=./data
# OUTPUT_DIR=./outputs
```

### 3. Run Demo

```bash
# Run the getting started demo
python notebooks/getting_started.py

# Or use CLI commands
ivi-water get-spatial-units --unit-type village
ivi-water fetch-water-data --locations V001,V002 --start-year 2020 --end-year 2022
ivi-water visualize --data water_data.csv --chart-type seasonal
```

## 📊 Usage Examples

### Python API

```python
from ivi_water import CoREStackClient, DataProcessor, WaterTrendsVisualizer

# Initialize components
client = CoREStackClient()
processor = DataProcessor()
viz = WaterTrendsVisualizer()

# Fetch data
water_data = processor.load_water_data_from_api(
    client, ['V001', 'V002'], 2020, 2022
)

# Create visualizations
fig = viz.create_seasonal_stacked_area_chart(water_data)
fig.show()
```

### Command Line Interface

```bash
# Get spatial units
ivi-water get-spatial-units --unit-type village --state Maharashtra

# Fetch water data
ivi-water fetch-water-data --locations V001,V002 --start-year 2020 --end-year 2022

# Merge with NRM data
ivi-water merge-data --water-data water.csv --nrm-data nrm.csv

# Create visualizations
ivi-water visualize --data merged.csv --chart-type seasonal

# Generate reports
ivi-water generate-report --data merged.csv --report-type summary
```

## 📈 Visualizations

### Available Chart Types
- **Seasonal Stacked Area Charts**: Water availability trends over time
- **Intervention Comparison Plots**: Before/after analysis
- **Water Body Distribution**: Statistical histograms
- **Trend Heatmaps**: Spatial-temporal patterns
- **3D Visualizations**: Optional PyVista-based 3D water body rendering

### Dashboard Features
- Multi-location comparison
- Interactive filtering
- Export capabilities (HTML, PNG, SVG, PDF)
- Responsive design

## 📋 Reports

### Report Types
- **Summary Reports**: Overview with key insights
- **Detailed Reports**: Comprehensive analysis with charts
- **Short Summaries**: Mobile-friendly key takeaways

### Export Formats
- PDF reports with charts and statistics
- Excel workbooks with multiple sheets
- CSV data exports
- HTML interactive dashboards

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `CORE_API_KEY` | CoRE Stack API key | Required |
| `CORE_API_BASE_URL` | API endpoint | `https://api.corestack.org/v1` |
| `DATA_DIR` | Data files directory | `./data` |
| `OUTPUT_DIR` | Output files directory | `./outputs` |
| `CACHE_TTL` | Cache duration (seconds) | `3600` |
| `DEFAULT_CHART_THEME` | Plotly theme | `plotly_white` |

### Data Requirements

#### Water Data Format
```csv
location_id,year,season,water_area_ha,water_body_count,data_quality
V001,2020,perennial,45.2,8,good
V001,2020,winter,32.1,6,good
```

#### NRM Impact Data Format
```csv
location_id,year,pond_presence,crop_yield_ton_per_ha,drought_sensitivity
V001,2020,1,2.8,low
V001,2021,1,3.1,low
```

## 🧪 Testing

```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest --cov=ivi_water tests/

# Run specific test
pytest tests/test_api_client.py
```

## 📚 Documentation

- **Getting Started Guide**: `notebooks/getting_started.py`
- **API Documentation**: Inline docstrings in all modules
- **CLI Help**: `ivi-water --help`
- **Sample Data**: `data/sample/`

## 🏗️ Architecture

```
ivi_water/
├── api_client.py      # CoRE Stack API integration
├── data_processor.py  # Data cleaning and analysis
├── visualizer.py      # Visualization components
├── export_utils.py    # Report generation
└── cli.py            # Command-line interface

data/
├── sample/           # Sample datasets
├── raw/             # Raw data files
└── processed/       # Processed data

notebooks/            # Analysis notebooks
outputs/             # Generated reports and charts
tests/               # Unit tests
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install -e .[dev]

# Run linting
flake8 ivi_water/
black ivi_water/

# Run type checking
mypy ivi_water/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- **Documentation**: Check the `docs/` folder
- **Issues**: Report bugs on GitHub Issues
  
## 🙏 Acknowledgments

- **CoRE Stack**: For providing the water data APIs
- **Plotly**: For amazing visualization capabilities
- **Pandas**: For powerful data manipulation
- **Open Source Community**: For inspiration and best practices

---

**Built with ❤️ for rural landscape planning and water resource management**

## CoRE Stack reports: Khed and Mawal

The app now includes public report snapshots for Khed (`18_108086`) and Mawal
(`18_70700`), Pune, Maharashtra. Choose **CoRE Stack reports** in the sidebar to
analyze 54 source water-area observations (2017-2025). The separate report tab
provides native water-class labels, annual and fortnightly hydrology, cropping,
drought weeks, village works, actual watershed boundaries and source provenance.
No API key is needed for the bundled snapshots or these public report endpoints.
The older authenticated API controls remain separate.

The original water-persistence classes overlap and are not additive. Missing
water-body counts, pond IDs and construction dates are not inferred; these
snapshots do not support causal pond-impact estimates. See
[the integration notes](docs/core-stack-data.md) for source pages, units,
compatibility mappings and source-data limitations.

The report tab also adds **Comparative findings**: area-normalized comparisons,
early-versus-recent period changes, a baseline-index chart, persistence-class
ratios, and a paired modelled water-balance view. Plain-language paragraphs explain
the computed findings, the comparison windows and what cannot be inferred.

## 3D terrain (Phase 0 and Phase 1)

The **3D terrain** tab displays actual CoRE Stack DEM snapshots clipped to Khed
or Mawal, with physical metre-based axes, elevation hover, rotation/zoom and
explicit vertical exaggeration. HTML and GeoTIFF downloads work with the normal
frontend installation. VTK mesh export uses the existing optional PyVista extras.
This is distinct from the old random-sphere demonstration. No water surface or
simulation is inferred from the report's area totals.

See [the phased implementation and source checks](docs/3d-phases.md). Only
Phases 0 and 1 are implemented; later overlays and modelling remain unimplemented.
Dropdowns include selection-specific explanations, and statistical results include
parameter definitions. Missing NRM fields are explained before calculation.
