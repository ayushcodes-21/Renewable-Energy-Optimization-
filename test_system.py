"""
Automated Verification Suite for RenewableAI
Tests Pillar 1 (Solar Weather AI), Pillar 2 (Wind Regressors), and FastAPI Endpoints.
"""

import sys
import os
import unittest
from fastapi.testclient import TestClient

# Ensure root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from api import app, compute_solar_elevation

client = TestClient(app)

class TestRenewableAI(unittest.TestCase):

    def test_health(self):
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["solar_weather_model"])
        self.assertTrue(data["wind_model"])

    def test_solar_elevation(self):
        # Summer noon should have high elevation (>50 deg)
        elev_june = compute_solar_elevation(12, 6)
        self.assertGreater(elev_june, 50.0)

        # Midnight should be negative (below horizon)
        elev_night = compute_solar_elevation(0, 6)
        self.assertLess(elev_night, 0.0)

    def test_pillar_1_solar_weather_prediction(self):
        # Clear summer noon condition
        payload = {
            "solar_radiation": 850.0,
            "temperature": 26.5,
            "cloud_cover": 5.0,
            "hour": 12,
            "month": 6
        }
        resp = client.post("/predict/solar", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["energy_type"], "Solar")
        self.assertEqual(data["mode"], "meteorological_weather")
        self.assertGreater(data["predicted_generation"], 10000.0)
        self.assertIn("weather_telemetry", data)
        self.assertEqual(data["weather_telemetry"]["solar_radiation_ghi"], 850.0)

    def test_pillar_1_solar_nighttime_guard(self):
        # Zero solar radiation at night
        payload = {
            "solar_radiation": 0.0,
            "temperature": 10.0,
            "cloud_cover": 50.0,
            "hour": 23,
            "month": 6
        }
        resp = client.post("/predict/solar", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["predicted_generation"], 0.0)

    def test_pillar_1_explicit_endpoint(self):
        payload = {
            "solar_radiation": 600.0,
            "temperature": 20.0,
            "cloud_cover": 10.0,
            "hour": 13,
            "month": 7
        }
        resp = client.post("/predict/solar-weather", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreater(data["predicted_generation"], 5000.0)

    def test_solar_profile_backward_compatibility(self):
        payload = {"solar_profile": 0.25}
        resp = client.post("/predict/solar", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "capacity_profile")
        self.assertGreater(data["predicted_generation"], 5000.0)

    def test_pillar_2_wind_speed_prediction(self):
        # Moderate wind speed 8.5 m/s
        payload = {"wind_speed": 8.5}
        resp = client.post("/predict/wind", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["energy_type"], "Wind")
        self.assertGreater(data["predicted_generation"], 2000.0)
        self.assertEqual(data["input_wind_speed_ms"], 8.5)

    def test_pillar_2_wind_profile_prediction(self):
        payload = {"wind_profile": 0.40}
        resp = client.post("/predict/wind", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreater(data["predicted_generation"], 8000.0)

    def test_analytics_endpoints(self):
        comp = client.get("/analytics/model-comparison")
        self.assertEqual(comp.status_code, 200)
        self.assertIsInstance(comp.json(), list)
        self.assertGreater(len(comp.json()), 0)

        trends = client.get("/analytics/historical-trends")
        self.assertEqual(trends.status_code, 200)
        self.assertIn("solar_hourly", trends.json())

    # ==========================================
    # PILLAR 3: SMART GRID RL TESTS
    # ==========================================
    def test_pillar_3_simulate_24h(self):
        resp = client.post("/grid/simulate", json={"initial_soc": 0.40, "weather_scenario": "balanced"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "success")
        self.assertGreater(data["total_savings_eur"], 0.0)
        self.assertEqual(len(data["timeline"]), 24)

    def test_pillar_3_dispatch_step(self):
        payload = {
            "solar_mw": 20.0,
            "wind_mw": 15.0,
            "load_mw": 18.0,
            "battery_soc": 0.45,
            "tariff_eur": 55.0,
            "hour": 13
        }
        resp = client.post("/grid/dispatch-step", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("action_name", data)
        self.assertIn("recommendation", data)
        self.assertGreaterEqual(data["next_soc_pct"], 10.0)
        self.assertLessEqual(data["next_soc_pct"], 95.0)

    def test_pillar_3_benchmark(self):
        resp = client.get("/grid/benchmark")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("unmanaged_cost_eur", data)
        self.assertIn("rl_agent_cost_eur", data)
        self.assertIn("savings_eur", data)
        self.assertGreater(data["savings_eur"], 0.0)

    # ==========================================
    # PILLAR 4: PREDICTIVE MAINTENANCE CV TESTS
    # ==========================================
    def test_pillar_4_cv_samples(self):
        resp = client.get("/cv/samples")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data), 5)
        names = [item["name"] for item in data]
        self.assertIn("clean", names)
        self.assertIn("hotspot", names)
        self.assertIn("crack", names)

    def test_pillar_4_inspect_sample_clean(self):
        resp = client.post("/cv/inspect-panel", json={"sample_name": "clean"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["defect_code"], "clean")
        self.assertEqual(data["efficiency_loss_pct"], 0.0)
        self.assertIn("maintenance_action", data)

    def test_pillar_4_inspect_sample_crack(self):
        resp = client.post("/cv/inspect-panel", json={"sample_name": "crack"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["defect_code"], "crack")
        self.assertGreater(data["efficiency_loss_pct"], 0.0)
        self.assertTrue(data["anomaly_bounding_box"]["has_anomaly"])
        self.assertTrue(data["annotated_image_base64"].startswith("data:image/png;base64,"))

    def test_pillar_4_inspect_sample_hotspot(self):
        resp = client.post("/cv/inspect-panel", json={"sample_name": "hotspot"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["defect_code"], "hotspot")
        self.assertIn("Critical", data["severity"])
        self.assertGreater(data["efficiency_loss_pct"], 50.0)

if __name__ == "__main__":
    unittest.main()
