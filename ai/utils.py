"""
EcoVision AI
Utility Functions
"""

from datetime import datetime


def sustainability_rating(score: float):
    if score >= 85:
        return "Excellent", "🟢"
    elif score >= 70:
        return "Good", "🟢"
    elif score >= 55:
        return "Fair", "🟡"
    elif score >= 40:
        return "Needs Improvement", "🟠"
    return "Critical", "🔴"


def carbon_level(carbon):
    if carbon < 40:
        return "Low"
    elif carbon < 80:
        return "Moderate"
    return "High"


def generate_recommendations(data: dict):
    rec = []

    if data.get("Electricity_kWh", 0) > 15000:
        rec.append("Reduce electricity consumption using smart energy scheduling.")

    if data.get("Solar_Energy_kWh", 0) < 5000:
        rec.append("Increase solar generation by expanding renewable infrastructure.")

    if data.get("Waste_Generated_kg", 0) > 1500:
        rec.append("Improve waste segregation and recycling practices.")

    if data.get("Recycling_Rate", 0) < 50:
        rec.append("Increase recycling initiatives across the facility.")

    if data.get("Renewable_Energy_Percentage", 0) < 40:
        rec.append("Increase renewable energy utilization.")

    if data.get("Carbon_Emission", 0) > 80:
        rec.append("Implement carbon reduction strategies and optimize fuel usage.")

    if not rec:
        rec.append("Current sustainability metrics look healthy. Continue monitoring and continuous improvement.")

    return rec


def kpi_color(score):
    if score >= 85:
        return "#22c55e"
    elif score >= 70:
        return "#84cc16"
    elif score >= 55:
        return "#facc15"
    elif score >= 40:
        return "#fb923c"
    return "#ef4444"


def dashboard_summary(score, carbon):
    rating, icon = sustainability_rating(score)
    return {
        "score": round(score, 2),
        "rating": rating,
        "icon": icon,
        "carbon_level": carbon_level(carbon),
        "generated_at": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "theme_color": kpi_color(score),
    }


if __name__ == "__main__":
    sample = {
        "Electricity_kWh": 18000,
        "Solar_Energy_kWh": 3000,
        "Waste_Generated_kg": 2200,
        "Recycling_Rate": 35,
        "Renewable_Energy_Percentage": 25,
        "Carbon_Emission": 95,
    }

    summary = dashboard_summary(72.5, sample["Carbon_Emission"])

    print(summary)
    print("\nRecommendations:\n")
    for r in generate_recommendations(sample):
        print("-", r)
