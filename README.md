# plantecophys_py

**Python implementation of coupled leaf gas exchange models**, ported from the R package [`plantecophys`](https://github.com/remkoduursma/plantecophys) by Remko Duursma.

This package provides a Python-native implementation of the Farquhar-von Caemmerer-Berry (FvCB) model of photosynthesis coupled with Ball-Berry type stomatal conductance models, A-Ci curve fitting, leaf energy balance, and related tools for plant physiological ecology.

## Purpose

The goal of this project is to make the functionality of the R `plantecophys` package accessible to Python users — without requiring an R installation or runtime bridge. All models are re-implemented in pure Python (NumPy/SciPy/Pandas), with numerical results cross-validated against R `plantecophys` v1.4.6 (12 comparison tests, all passing within 5-15% tolerance).

## Citation & Attribution

**If you use this software in published research, you must cite the original R package:**

> Duursma, R. A. (2015). Plantecophys — An R Package for Analysing and Modelling Leaf Gas Exchange Data. *PLOS ONE*, 10(11), e0143346. https://doi.org/10.1371/journal.pone.0143346

This Python port is a re-implementation, not the original work. The model equations and algorithms follow the R version closely; any discrepancies or errors in the Python translation are the responsibility of this project's maintainers.

## Disclaimer

**No warranty, express or implied.** This software is provided for research and educational purposes. The authors assume no responsibility for incorrect results, data loss, or any other damages arising from its use. Always verify outputs against known reference data or the original R implementation when making research-critical calculations.

## Features

| Model / Method | Description | Status |
|---|---|---|
| `PhotosynthesisModel` | Coupled FvCB photosynthesis + stomatal conductance (BallBerry, BBLeuning, BBOpti, BBdefine) | Verified vs R |
| `ACiFitter` | A-Ci curve fitting (nonlinear least squares, bilinear, one-point, **differential evolution**) | Verified vs R |
| `BBFitter` / `BBFitsFitter` | Ball-Berry type stomatal model fitting | Unit tested |
| `C4PhotosynthesisModel` | C4 photosynthesis model (von Caemmerer 2000) | Unit tested |
| `LeafEnergyBalance` | Leaf energy balance (Penman-Monteith) | Unit tested |
| `PhotosynthesisEB` | Coupled photosynthesis with energy balance | Verified vs R |
| `FARAO` / `FARAO2` | Optimal stomatal conductance (Cowan-Farquhar) | Verified vs R |
| `PhotosynTuzet` | Tuzet et al. (2003) hydro-active stomatal model | Unit tested |
| Temperature response | Vcmax/Jmax Arrhenius + peaked temperature functions | Verified vs R |

## Requirements

- Python >= 3.8 (tested on Python 3.13)
- numpy >= 1.20
- pandas >= 1.3
- scipy >= 1.7

Older dependency versions may work but are not routinely tested.

## Installation

### From source (recommended)

```bash
git clone https://github.com/zhujiedong/plantecopyts_py.git
cd plantecopyts_py
pip install -e .
```

The `-e` (editable) flag is convenient for development. Omit it for a regular install.

### Direct from GitHub

```bash
pip install git+https://github.com/zhujiedong/plantecopyts_py.git
```

## Quick Start

```python
from plantecophys import PhotosynthesisModel

# Single-point photosynthesis
model = PhotosynthesisModel(vpd=1.5, ca=400, ppfd=1500, tleaf=25, g1=4)
result = model.run()
print(result[['ALEAF', 'GS', 'Ci']])

# A-Ci curve
model = PhotosynthesisModel(ci=[50, 100, 200, 400, 600, 800],
                            vcmax=50, jmax=100, rd=1.5)
result = model.run()
print(result[['Ci', 'ALEAF']])

# A-Ci curve fitting
import pandas as pd
from plantecophys import ACiFitter
data = pd.DataFrame({
    'Ci': [50, 100, 200, 300, 400, 600, 800],
    'Photo': [2.1, 5.3, 10.8, 17.2, 22.5, 28.1, 30.0],
    'Tleaf': [25]*7,
    'PARi': [1500]*7,
})
fitter = ACiFitter(data)
result = fitter.fit()
print(f"Vcmax = {result.vcmax:.1f}, Jmax = {result.jmax:.1f}, Rd = {result.rd:.2f}")

# A-Ci curve fitting with differential evolution (global optimizer)
fitter_de = ACiFitter(data, use_de=True, de_popsize=50)
result_de = fitter_de.fit()
print(f"[DE] Vcmax = {result_de.vcmax:.1f}, Jmax = {result_de.jmax:.1f}, Rd = {result_de.rd:.2f}")
```

## Running Tests

```bash
python3 -m pytest tests/ -v
```

All 67 unit/cross-validation tests should pass. Cross-validation against R plantecophys (requires R + plantecophys package):

```bash
Rscript tests/test_r_comparison.R    # generate reference CSVs
python3 -m pytest tests/test_r_comparison.py -v
```

### Differential Evolution (DE) cross-validation

`ACiFitter` supports an optional differential evolution global optimizer for A-Ci curve
fitting (`use_de=True`).  The DE implementation is validated against R `plantecophys`
v1.4.6 reference data (the built-in `acidata1` dataset).  Results with sufficient
population size (`de_popsize >= 50`) are consistent with the R nls reference:

| Parameter | R reference | DE (pop=50) | Δ% |
|:---|---:|---:|---:|
| Vcmax | 46.85 | 46.77 | **-0.16%** |
| Jmax | 105.24 | 105.12 | **-0.11%** |
| Rd | 1.34 | 1.33 | **-0.65%** |
| **RMSE** | 0.305 | 0.304 | - |

**Note:** `de_popsize=30` with the default random seed can occasionally converge to a
suboptimal local minimum.  Use `de_popsize >= 50` for reliable global convergence.

## Project Structure

```
plantecophys/
├── plantecophys/
│   ├── __init__.py          # package entry, public API
│   ├── constants.py         # physical constants, temperature response
│   ├── photosyn.py          # PhotosynthesisModel (core coupled model)
│   ├── fitaci.py            # ACiFitter, ACiFitResult
│   ├── fitbb.py             # BBFitter, BBFitsFitter
│   ├── acic4.py             # C4PhotosynthesisModel
│   ├── energybalance.py     # LeafEnergyBalance, PhotosynthesisEB
│   ├── farao.py             # FARAO, FARAO2
│   └── tuzet.py             # PhotosynTuzet
├── tests/
│   ├── test_plantecophys.py # unit tests
│   ├── test_r_comparison.R  # R reference data generator
│   ├── test_r_comparison.py # R vs Python cross-validation
│   ├── data_ref/            # R-generated reference CSV files
│   └── fitaci-6800.py       # A-Ci fitting demo with LI-COR data
├── data/
│   ├── aci6400.csv          # LI-COR 6400 sample A-Ci curve
│   ├── aci6800.csv          # LI-COR 6800 sample A-Ci curve
│   └── racirtest1.csv       # LI-COR 6800 sample (high-res matching)
├── setup.py
└── README.md
```

## References

1. Duursma, R. A. (2015). Plantecophys — An R Package for Analysing and Modelling Leaf Gas Exchange Data. *PLOS ONE*, 10(11), e0143346.
2. Farquhar, G. D., von Caemmerer, S., & Berry, J. A. (1980). A biochemical model of photosynthetic CO2 assimilation in leaves of C3 species. *Planta*, 149(1), 78-90.
3. Medlyn, B. E., Duursma, R. A., Eamus, D., et al. (2011). Reconciling the optimal and empirical approaches to modelling stomatal conductance. *Global Change Biology*, 17(6), 2134-2144.
4. Ball, J. T., Woodrow, I. E., & Berry, J. A. (1987). A model predicting stomatal conductance. In *Progress in photosynthesis research* (pp. 221-224). Springer.
5. Leuning, R. (1995). A critical appraisal of a combined stomatal-photosynthesis model for C3 plants. *Plant, Cell & Environment*, 18(4), 339-355.
6. Cowan, I. R., & Farquhar, G. D. (1977). Stomatal function in relation to leaf metabolism and environment. *Symposia of the Society for Experimental Biology*, 31, 471-505.
7. Tuzet, A., Perrier, A., & Leuning, R. (2003). A coupled model of stomatal conductance, photosynthesis and transpiration. *Plant, Cell & Environment*, 26(7), 1097-1116.
