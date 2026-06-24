#!/usr/bin/env python3
"""
Test script for ACiFitter using data/racirtest1.csv
Run from project root: python3 tests/fitaci-6800.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from plantecophys import ACiFitter

# Read data (now with clean header rows)
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(project_dir, "data", "racirtest1.csv"))

# Filter photo-only points (Qin > 10)
df_photo = df[df["Qin"] > 10].sort_values("Ci")
print(f"Data points: {len(df_photo)}")
print(f"Ci range: {df_photo['Ci'].min():.0f} - {df_photo['Ci'].max():.0f}")
print(f"A  range: {df_photo['A'].min():.1f} - {df_photo['A'].max():.1f}")

fit_data = pd.DataFrame({
    "Ci": df_photo["Ci"].values,
    "Photo": df_photo["A"].values,
    "Tleaf": df_photo["TleafCnd"].values,
    "PARi": df_photo["Qin"].values,
})

# Default (nonlinear) fit
fitter = ACiFitter(fit_data, fitmethod="default", tcorrect=True, quiet=False)
result = fitter.fit()

if result.success:
    print(f"\n=== Default Fit ===")
    print(f"Vcmax = {result.vcmax:.2f}")
    print(f"Jmax  = {result.jmax:.2f}")
    print(f"Rd    = {result.rd:.3f}")
    print(f"RMSE  = {result.rmse:.4f}")
    print(f"Ci trans = {result.ci_transition:.1f}")
    print(f"\n{result.pars}")
else:
    print(f"Default fit failed: {result.message}")

# Predict and plot
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ci_pred = np.linspace(20, 800, 100)
    pred = result.predict(ci=ci_pred)

    plt.figure(figsize=(8, 5))
    plt.scatter(fit_data["Ci"], fit_data["Photo"], color="red", s=15, label="Measured")
    plt.plot(ci_pred, pred["ALEAF"], "b-", linewidth=2,
             label=f"Fitted: Vcmax={result.vcmax:.1f}, Jmax={result.jmax:.1f}")
    plt.xlabel("Ci (ppm)")
    plt.ylabel("A (umol m-2 s-1)")
    plt.title(f"A-Ci Curve Fit (racirtest1, RMSE={result.rmse:.3f})")
    plt.legend()
    plt.grid(alpha=0.3)
    out = os.path.join(project_dir, "aci_fit_result.png")
    plt.savefig(out, dpi=150)
    print(f"\nPlot saved to {out}")
except ImportError:
    print("\nmatplotlib not available, skipping plot")
