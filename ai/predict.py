"""
EcoVision AI
Prediction Module
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from ai.model import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "sustainability_model.pth"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"

FEATURE_COLUMNS = [
    "Electricity_kWh",
    "Water_Usage_L",
    "Fuel_Consumption_L",
    "Solar_Energy_kWh",
    "Waste_Generated_kg",
    "Recycling_Rate",
    "Employees",
    "Production_Output",
    "Green_Area_Percentage",
    "Renewable_Energy_Percentage",
    "Carbon_Emission",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SustainabilityPredictor:
    def __init__(self):
        self.scaler = joblib.load(SCALER_PATH)
        self.model = build_model(input_size=len(FEATURE_COLUMNS))
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

    @torch.no_grad()
    def predict(self, values):
        arr = np.asarray(values, dtype=np.float32).reshape(1, -1)
        arr = self.scaler.transform(arr)
        x = torch.tensor(arr, dtype=torch.float32).to(DEVICE)
        pred = self.model(x).cpu().numpy().flatten()[0]
        return float(np.clip(pred, 0, 100))

    def predict_from_dict(self, data: dict):
        values = [data[c] for c in FEATURE_COLUMNS]
        return self.predict(values)

    def predict_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        x = self.scaler.transform(df[FEATURE_COLUMNS])
        x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            preds = self.model(x).cpu().numpy().flatten()
        df["Predicted_Sustainability_Score"] = np.clip(preds,0,100)
        return df


if __name__ == "__main__":
    predictor = SustainabilityPredictor()

    sample = {
        "Electricity_kWh":12000,
        "Water_Usage_L":50000,
        "Fuel_Consumption_L":600,
        "Solar_Energy_kWh":7000,
        "Waste_Generated_kg":700,
        "Recycling_Rate":70,
        "Employees":150,
        "Production_Output":8000,
        "Green_Area_Percentage":20,
        "Renewable_Energy_Percentage":45,
        "Carbon_Emission":65,
    }

    score = predictor.predict_from_dict(sample)
    print(f"Predicted Sustainability Score: {score:.2f}")
