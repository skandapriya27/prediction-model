from fastapi.testclient import TestClient
import pandas as pd

from src.api import app


def test_health_endpoint(monkeypatch):
    def fake_load_summary():
        return {"best_model": "arima"}

    monkeypatch.setattr("src.api.load_summary", fake_load_summary)
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_forecast_endpoint_requires_states(monkeypatch):
    sample_data = pd.DataFrame(
        {
            "State": ["California", "California", "California"],
            "Date": ["2022-01-01", "2022-01-02", "2022-01-03"],
            "Total": [100.0, 110.0, 120.0],
            "Category": ["Beverages", "Beverages", "Beverages"],
        }
    )
    sample_data["Date"] = pd.to_datetime(sample_data["Date"])

    def fake_load_sales_data(path=None):
        return sample_data

    class FakeService:
        def forecast(self, fitted, horizon):
            return pd.DataFrame(
                [
                    {"ds": pd.Timestamp("2022-01-04"), "yhat": 130.0, "yhat_lower": None, "yhat_upper": None}
                    for _ in range(56)
                ]
            )

    monkeypatch.setattr("src.api.load_sales_data", fake_load_sales_data)
    monkeypatch.setattr("src.api.load_summary", lambda: {"best_model": "arima"})
    monkeypatch.setattr("src.api._load_saved_model", lambda model_name, state: (FakeService(), object()))

    client = TestClient(app)
    response = client.post("/forecast", json={"states": ["California"]})
    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)
    assert payload[0]["state"] == "California"
    assert len(payload[0]["forecasts"]) == 56
