"""
EcoVision AI
Generate a realistic sustainability dataset for Deep Learning

Author: EcoVision AI Project
"""

import os
import random
import numpy as np
import pandas as pd

# -----------------------------
# Configuration
# -----------------------------

NUM_RECORDS = 5000
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

os.makedirs("data", exist_ok=True)

dataset = []

# -----------------------------
# Dataset Generation
# -----------------------------

for _ in range(NUM_RECORDS):

    electricity = np.random.uniform(1500, 25000)          # kWh/month
    water = np.random.uniform(8000, 120000)               # Liters/month
    fuel = np.random.uniform(100, 3500)                   # Liters/month
    solar = np.random.uniform(0, 18000)                   # kWh/month
    waste = np.random.uniform(80, 4500)                   # kg/month
    recycling = np.random.uniform(5, 98)                  # %
    employees = np.random.randint(15, 1200)
    production = np.random.uniform(300, 25000)            # Units/month
    green_area = np.random.uniform(0, 45)                 # %
    renewable = np.random.uniform(0, 100)                 # %

    # Carbon Emission Formula
    carbon = (
        electricity * 0.42
        + fuel * 2.68
        - solar * 0.36
        - renewable * 9
    ) / 100

    carbon += np.random.normal(0, 10)

    carbon = max(carbon, 5)

    # Sustainability Score Formula

    score = (
        100
        - (electricity / 600)
        - (fuel / 90)
        - (waste / 140)
        - (carbon / 8)
        + (solar / 800)
        + (recycling / 3)
        + (green_area / 2)
        + (renewable / 2)
    )

    score += np.random.normal(0, 3)

    score = np.clip(score, 0, 100)

    dataset.append([
        round(electricity, 2),
        round(water, 2),
        round(fuel, 2),
        round(solar, 2),
        round(waste, 2),
        round(recycling, 2),
        employees,
        round(production, 2),
        round(green_area, 2),
        round(renewable, 2),
        round(carbon, 2),
        round(score, 2)
    ])

# -----------------------------
# Create DataFrame
# -----------------------------

columns = [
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
    "Sustainability_Score"
]

df = pd.DataFrame(dataset, columns=columns)

# -----------------------------
# Save Dataset
# -----------------------------

output_path = "data/sustainability_dataset.csv"

df.to_csv(output_path, index=False)

print("=" * 60)
print("EcoVision AI Dataset Generated Successfully")
print("=" * 60)
print(f"Location : {output_path}")
print(f"Records  : {len(df)}")
print(f"Columns  : {len(df.columns)}")
print("=" * 60)

print("\nDataset Preview:\n")
print(df.head())

print("\nStatistics:\n")
print(df.describe())