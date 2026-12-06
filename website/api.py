"""
Forwarding stub for uvicorn api:app
Allows running `uvicorn api:app` seamlessly directly from the website/ directory
as well as from the project root.
"""
import os
import sys
import importlib.util

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

parent_api_path = os.path.join(ROOT_DIR, "api.py")
spec = importlib.util.spec_from_file_location("root_api_module", parent_api_path)
root_api = importlib.util.module_from_spec(spec)
sys.modules["root_api_module"] = root_api
spec.loader.exec_module(root_api)

app = root_api.app
predict_solar = getattr(root_api, "predict_solar", None)
predict_wind = getattr(root_api, "predict_wind", None)
compute_solar_elevation = getattr(root_api, "compute_solar_elevation", None)
simulate_grid = getattr(root_api, "simulate_grid", None)
dispatch_step = getattr(root_api, "dispatch_step", None)
get_grid_benchmark = getattr(root_api, "get_grid_benchmark", None)
inspect_panel_json = getattr(root_api, "inspect_panel_json", None)
inspect_panel_upload = getattr(root_api, "inspect_panel_upload", None)
get_cv_samples = getattr(root_api, "get_cv_samples", None)

__all__ = [
    "app", "predict_solar", "predict_wind", "compute_solar_elevation",
    "simulate_grid", "dispatch_step", "get_grid_benchmark",
    "inspect_panel_json", "inspect_panel_upload", "get_cv_samples"
]
