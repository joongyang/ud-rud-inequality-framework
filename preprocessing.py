import numpy as np
import pandas as pd

class RUDSurveyPreprocessor:
    """
    Implements the Transformation Protocol (Section 4.1) for the UD/RUD framework.
    Handles equivalization, baseline isolation, and relative SES scaling.
    """
    
    def __init__(self, equivalence_scale='sqrt'):
        self.equivalence_scale = equivalence_scale
        self.mean_s_w_ = None
        
    def transform(self, df, weight_col, hh_size_col, ses_col, focal_col):
        """
        Transforms raw household data into individual-level axiomatic inputs
        (y_i, s_i, omega_i, t_i) for the regression-based alternative.
        """
        data = df.copy()
        
        # Data Cleaning: Drop missing values (Extensive Margin check)
        initial_len = len(data)
        data = data.dropna(subset=[weight_col, hh_size_col, ses_col, focal_col])
        
        # Determine Equivalence Scale
        if self.equivalence_scale == 'sqrt':
            scale = np.sqrt(data[hh_size_col])
        elif self.equivalence_scale == 'per_capita':
            scale = data[hh_size_col]
        elif self.equivalence_scale == 'none':
            scale = 1.0
        else:
            raise ValueError("Invalid scale. Choose 'sqrt', 'per_capita', or 'none'.")
            
        # Section 4.1, Step 1 & 3 Preparation: Equivalize Variables
        s_i = data[ses_col] / scale
        y_i = data[focal_col] / scale
        
        # Create Population-Adjusted Analytical Weights (w_i)
        omega_i = data[weight_col] * data[hh_size_col]
        
        # Section 4.1, Step 4: Standardization (Relative SES, t_i)
        self.mean_s_w_ = np.average(s_i, weights=omega_i)
        
        if self.mean_s_w_ <= 0:
            raise ValueError(
                f"Weighted mean of SES is {self.mean_s_w_:.2f}. "
                "Framework requires a strictly positive mean to compute t_i."
            )
            
        t_i = s_i / self.mean_s_w_
        
        processed_df = pd.DataFrame({
            'y': y_i,          # Equivalized Focal Variable
            's': s_i,          # Equivalized SES Variable
            'omega': omega_i,  # Survey Weights
            't': t_i           # Relative SES Metric
        })
        
        return processed_df

    def get_equivalised_data(self, df, weight_col, hh_size_col, ses_col, focal_col):
        """Returns full equivalised data (including zeros) for conventional CI comparison."""
        data = df.dropna(subset=[weight_col, hh_size_col, ses_col, focal_col]).copy()
        
        scale = np.sqrt(data[hh_size_col]) if self.equivalence_scale == 'sqrt' else data[hh_size_col]
        s_i = data[ses_col] / scale
        y_i = data[focal_col] / scale
        omega_i = data[weight_col] * data[hh_size_col]
        
        return y_i.values, s_i.values, omega_i.values