# UD/RUD Income Framework for SES-Related Inequality

This repository contains the Python implementation of the regression-based alternative to the conventional Concentration Curve (CC) and Concentration Index (CI). It utilizes the Unequally distributed (UD) and Relative UD (RUD) income frameworks to provide an axiomatic partitioning of socioeconomic status (SES)-related inequality.

This code serves as the computational companion to the manuscript: *"The Concentration Curve and Index: A Critical Re-Evaluation and Alternative Framework"*.

## Features

The package bypasses the geometric vulnerabilities of cumulative rank-based indices by offering:
*   **`RUDSurveyPreprocessor`**: Handles OECD equivalence scales and generates population-adjusted analytical weights.
*   **`ClusterJackknifeEstimator`**: A weight-calibrated algorithm that minimizes Asymptotic Mean Squared Error (AMSE) via Cooke’s spacing estimator to find the egalitarian baseline threshold.
*   **`RUDSocioeconomicModel`**: Executes Weighted Least Squares (WLS) regression to isolate the SES-explained share of inequality from irreducible stochastic variation.
*   **`conventional_ci`**: Computes the conventional Kakwani Concentration Index for baseline comparison.

## Installation

Clone the repository and ensure you have the required dependencies installed:

```bash
git clone [https://github.com/yourusername/ud-rud-inequality-framework.git](https://github.com/yourusername/ud-rud-inequality-framework.git)
cd ud-rud-inequality-framework
pip install pandas numpy
```

## Quick Start
The framework evaluates the systematic departure from perfect equality using non-cumulative, individual-level observations.

```python
import pandas as pd
from preprocessing import RUDSurveyPreprocessor
from estimators import ClusterJackknifeEstimator
from models import RUDSocioeconomicModel

# 1. Load microdata
df = pd.read_csv('2025_hc_expenditure.csv')

# 2. Preprocess and Equivalize
preprocessor = RUDSurveyPreprocessor(equivalence_scale='sqrt')
clean_data = preprocessor.transform(df, 'weight', 'hh_size', 'disp_income', 'hc_expenditure')

# 3. Estimate the Egalitarian Baseline (using positive expenditures)
positive_exp = clean_data[clean_data['y'] > 0]
estimator = ClusterJackknifeEstimator(p=0.05, k_min=20, w_window=5)
estimator.fit(positive_exp['y'], positive_exp['omega'])

# 4. WLS Regression and Axiomatic Partitioning
model = RUDSocioeconomicModel()
model.fit(clean_data['y'], clean_data['s'], clean_data['omega'], gamma=estimator.gamma_hat_)

print(model.summary())
```
