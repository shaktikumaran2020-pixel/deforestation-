"""
generate_data.py
Creates the three CSV files used by the dashboard in ./data :
  - deforestation_biodiversity_data.csv  (30 countries x 1995-2023, 16 variables)
  - top10_deforestation_countries.csv
  - correlation_matrix.csv

NOTE: this is SYNTHETIC sample data built to look realistic. If you have a real
dataset with the same column names, just drop your CSVs into ./data instead.
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

# country, region, base deforestation intensity (0-1), starting forest %, land-size factor
COUNTRIES = [
    ("Brazil", "South America", 0.95, 62, 9.0), ("Peru", "South America", 0.55, 58, 2.5),
    ("Colombia", "South America", 0.60, 54, 2.2), ("Bolivia", "South America", 0.80, 52, 2.0),
    ("Paraguay", "South America", 0.90, 40, 0.8), ("Ecuador", "South America", 0.45, 50, 0.6),
    ("Mexico", "Central America", 0.40, 36, 3.0), ("Guatemala", "Central America", 0.65, 40, 0.5),
    ("Honduras", "Central America", 0.70, 45, 0.4), ("Nicaragua", "Central America", 0.75, 48, 0.5),
    ("DR Congo", "Central Africa", 0.70, 68, 4.0), ("Cameroon", "Central Africa", 0.40, 46, 0.9),
    ("Gabon", "Central Africa", 0.10, 89, 0.4), ("Nigeria", "West Africa", 0.85, 25, 1.5),
    ("Ghana", "West Africa", 0.60, 35, 0.5), ("Ivory Coast", "West Africa", 0.80, 32, 0.6),
    ("Liberia", "West Africa", 0.35, 60, 0.2), ("Tanzania", "East Africa", 0.60, 50, 1.8),
    ("Mozambique", "East Africa", 0.55, 50, 1.4), ("Madagascar", "East Africa", 0.65, 25, 0.9),
    ("Indonesia", "Southeast Asia", 0.90, 62, 4.5), ("Malaysia", "Southeast Asia", 0.50, 65, 1.2),
    ("Myanmar", "Southeast Asia", 0.75, 58, 1.5), ("Cambodia", "Southeast Asia", 0.85, 62, 0.5),
    ("Laos", "Southeast Asia", 0.50, 72, 0.5), ("Vietnam", "Southeast Asia", 0.20, 38, 1.0),
    ("India", "South Asia", 0.15, 21, 3.5), ("Nepal", "South Asia", 0.20, 27, 0.3),
    ("Papua New Guinea", "Oceania", 0.45, 82, 0.9), ("Solomon Islands", "Oceania", 0.25, 88, 0.1),
]
YEARS = list(range(1995, 2024))

rows = []
for country, region, base, forest0, size in COUNTRIES:
    forest = float(forest0)
    bio = 100.0
    species0 = rng.integers(40, 120) + 250 * base
    protected0 = rng.uniform(5, 14)
    pop0 = rng.uniform(15, 260)
    for i, year in enumerate(YEARS):
        # deforestation rate (% of forest per year): country level + slow drift + noise
        drift = 1 + 0.10 * np.sin(i / 4.0) + rng.normal(0, 0.10)
        rate = max(0.02, (0.08 + 1.35 * base) * drift)

        agri = np.clip(4 + 9 * rate + rng.normal(0, 1.4), 0.5, None)
        mining = np.clip(8 + 30 * rate + rng.normal(0, 6), 1, 100)
        road = np.clip(10 + 26 * rate + i * 0.5 + rng.normal(0, 5), 1, 100)
        pop = pop0 * (1 + 0.017 * i) + rng.normal(0, 2)
        protected = min(40, protected0 + 0.35 * i + rng.normal(0, 0.3))
        precip = rng.normal(1500 if forest0 > 45 else 1000, 120)
        temp_anom = 0.02 * i + rng.normal(0, 0.15)

        forest = max(2.0, forest - rate * forest / 100 * 1.0)
        forest_loss_km2 = rate / 100 * forest * size * 10_000 / 10
        co2 = max(1.0, 70 * rate * size ** 0.3 + rng.normal(0, 12))
        bio = max(30.0, bio - 0.75 * rate + rng.normal(0, 0.15))
        species = species0 + 210 * rate + i * 1.2 + rng.normal(0, 14)

        rows.append(dict(
            country=country, region=region, year=year,
            forest_area_pct=round(forest, 3),
            annual_deforestation_rate=round(rate, 4),
            forest_loss_km2=round(forest_loss_km2, 1),
            biodiversity_index=round(bio, 3),
            species_at_risk_count=int(round(species)),
            co2_emissions_landuse_mt=round(co2, 3),
            agricultural_expansion_pct=round(agri, 3),
            mining_activity_index=round(mining, 3),
            road_density_index=round(road, 3),
            population_density=round(pop, 2),
            precipitation_mm=round(precip, 1),
            temperature_anomaly_c=round(temp_anom, 3),
            protected_area_pct=round(protected, 2),
        ))

df = pd.DataFrame(rows)
assert df.shape[1] == 16, df.shape
df.to_csv(OUT / "deforestation_biodiversity_data.csv", index=False)

top10 = (df.groupby("country", as_index=False)["annual_deforestation_rate"].mean()
           .sort_values("annual_deforestation_rate", ascending=False).head(10)
           .round({"annual_deforestation_rate": 4}))
top10.to_csv(OUT / "top10_deforestation_countries.csv", index=False)

corr = df.select_dtypes("number").drop(columns=["year"]).corr().round(4)
corr.to_csv(OUT / "correlation_matrix.csv", index_label="")   # blank first header, like the JS expects

print(f"Wrote {len(df)} records, {df.country.nunique()} countries, {df.region.nunique()} regions")
print(corr["annual_deforestation_rate"].sort_values(ascending=False).round(3).to_string())
