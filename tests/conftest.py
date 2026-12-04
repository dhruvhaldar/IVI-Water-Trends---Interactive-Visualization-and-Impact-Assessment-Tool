"""Use a headless plotting backend for CLI and Streamlit tests."""
import matplotlib

matplotlib.use("Agg")
