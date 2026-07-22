# UD/RUD Income Framework for SES-Related Inequality

This repository contains the Python implementation of the regression-based alternative to the conventional Concentration Curve (CC) and Concentration Index (CI). It utilizes the Unequally distributed (UD) and Relative UD (RUD) income frameworks to provide an axiomatic partitioning of socioeconomic status (SES)-related inequality.

This code serves as the computational companion to the manuscript: *"The Concentration Curve and Index: A Critical Re-Evaluation and Alternative Framework"*.

## Features

The package bypasses the geometric vulnerabilities of cumulative rank-based indices by offering:
*   **`preprocessing.py` (`RUDSurveyPreprocessor`)**: Handles OECD equivalence scales and generates population-adjusted analytical weights.
*   **`jackknife_threshold_estimate.py`**: A weight-calibrated algorithm that minimizes Asymptotic Mean Squared Error (AMSE) via Cooke’s spacing estimator and empirical plateau detection to find the egalitarian baseline threshold.
*   **`udrud_based_reg.py` (`RUDSocioeconomicModel`)**: Executes Weighted Least Squares (WLS) regression to isolate the SES-explained share of inequality from irreducible stochastic variation.
*   **`conventional_ci.py`**: Computes the conventional Kakwani Concentration Index for baseline comparison.

## Installation

Clone the repository and ensure you have the required dependencies installed:

```bash
git clone [https://github.com/joongyang/udrud-framework.git](https://github.com/joongyang/udrud-framework.git)
cd udrud-framework
pip install pandas numpy
```

## Quick Start

The framework evaluates the systematic departure from perfect equality using non-cumulative, individual-level observations.

```python
import pandas as pd
from preprocessing import RUDSurveyPreprocessor
from jackknife_threshold_estimate import calculate_k_max, detect_plateau_and_estimate
from udrud_based_reg import RUDSocioeconomicModel

# 1. Load microdata
df = pd.read_csv('2025_hc_expenditure.csv')

# 2. Preprocess and Equivalize
preprocessor = RUDSurveyPreprocessor(equivalence_scale='sqrt')
clean_data = preprocessor.transform(df, 'weight', 'hh_size', 'disp_income', 'hc_expenditure')

# 3. Estimate the Egalitarian Baseline (using positive expenditures)
positive_exp = clean_data[clean_data['y'] > 0]
y_val = positive_exp['y'].values
w_val = positive_exp['omega'].values

# Dynamically calculate K_max based on tail depth (p=0.05) and detect plateau
k_max = calculate_k_max(y_val, w_val, p=0.05)
k_range = range(20, max(21, k_max))
gamma_hat, k_star = detect_plateau_and_estimate(y_val, w_val, k_range, window_size=5)

# 4. WLS Regression and Axiomatic Partitioning
model = RUDSocioeconomicModel()
model.fit(clean_data['y'], clean_data['s'], clean_data['omega'], gamma=gamma_hat)

print(model.summary())
```
