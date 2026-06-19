import numpy as np
import pandas as pd

class RUDSurveyPreprocessor:
    """
    Prepares household-level survey microdata for the UD/RUD framework.
    Handles equivalization, population weight adjustment, and relative SES scaling.
    """
    
    def __init__(self, equivalence_scale='sqrt'):
        """
        Parameters:
        -----------
        equivalence_scale : str
            The method used to equivalize household variables.
            'sqrt' : Square root of household size (Standard OECD approach).
            'per_capita' : Divides directly by household size.
            'none' : No equivalization (evaluates at the household level).
        """
        self.equivalence_scale = equivalence_scale
        self.mean_s_w_ = None
        
    def transform(self, df, weight_col, hh_size_col, ses_col, focal_col):
        """
        Transforms raw household data into individual-level axiomatic inputs.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            The raw survey dataset.
        weight_col : str
            Column name for the household sampling weights.
        hh_size_col : str
            Column name for the number of individuals in the household.
        ses_col : str
            Column name for the raw SES variable (e.g., disposable income).
        focal_col : str
            Column name for the raw focal variable (e.g., healthcare expenditure).
            
        Returns:
        --------
        pandas.DataFrame
            A clean dataframe containing exactly the variables needed for the 
            UD/RUD models: 'y', 's', 'omega', and 't'.
        """
        # Create a working copy to avoid SettingWithCopy warnings
        data = df.copy()
        
        # 1. Data Cleaning: Drop rows with missing values in required columns
        initial_len = len(data)
        data = data.dropna(subset=[weight_col, hh_size_col, ses_col, focal_col])
        dropped = initial_len - len(data)
        if dropped > 0:
            print(f"Warning: Dropped {dropped} rows containing NaN values in required columns.")
            
        # 2. Determine Equivalence Scale
        if self.equivalence_scale == 'sqrt':
            scale = np.sqrt(data[hh_size_col])
        elif self.equivalence_scale == 'per_capita':
            scale = data[hh_size_col]
        elif self.equivalence_scale == 'none':
            scale = 1.0
        else:
            raise ValueError("Invalid equivalence_scale. Choose 'sqrt', 'per_capita', or 'none'.")
            
        # 3. Equivalize Variables
        s_i = data[ses_col] / scale
        y_i = data[focal_col] / scale
        
        # 4. Create Population-Adjusted Analytical Weights
        omega_i = data[weight_col] * data[hh_size_col]
        
        # 5. Calculate Relative SES Metric (t_i)
        self.mean_s_w_ = np.average(s_i, weights=omega_i)
        
        # Explicit mathematical constraint check (from Table 1 requirements)
        if self.mean_s_w_ <= 0:
            raise ValueError(
                f"The weighted mean of the SES variable is {self.mean_s_w_:.2f}. "
                "The UD/RUD framework requires a strictly positive mean for the SES metric to compute t_i."
            )
            
        t_i = s_i / self.mean_s_w_
        
        # 6. Assemble the final standardized DataFrame
        processed_df = pd.DataFrame({
            'y': y_i,          # Raw Equivalized Focal Variable
            's': s_i,          # Raw Equivalized SES Variable
            'omega': omega_i,  # Population Weight
            't': t_i           # Relative SES Metric
        })
        
        return processed_df

    def get_equivalised_data(self, df, weight_col, hh_size_col, ses_col, focal_col):
        """
        Returns full equivalised data (including zeros) for conventional CI.
        """
        data = df.dropna(subset=[weight_col, hh_size_col, ses_col, focal_col]).copy()
        
        # 1. Equivalise both variables
        scale = np.sqrt(data[hh_size_col]) if self.equivalence_scale == 'sqrt' else data[hh_size_col]
        s_i = data[ses_col] / scale
       	y_i = data[focal_col] / scale
        
        # 2. Population-adjusted weights
        omega_i = data[weight_col] * data[hh_size_col]
        
        return y_i.values, s_i.values, omega_i.values


# =====================================================================
# EXAMPLE USAGE (The Complete End-to-End Pipeline)
# =====================================================================
# if __name__ == "__main__":
#     # Assume we have raw household data
#     raw_data = pd.DataFrame({
#         'hh_weight': [1.2, 0.8, 1.5, 1.1, 2.0],
#         'hh_size': [1, 4, 2, 3, 5],
#         'disp_income': [30000, 80000, 45000, 60000, 90000],
#         'health_exp': [500, 2000, 0, 1500, 8000]
#     })
#     
#     # Step 1: Preprocessing
#     print("1. Preprocessing Data...")
#     preprocessor = RUDSurveyPreprocessor(equivalence_scale='sqrt')
#     clean_df = preprocessor.transform(raw_data, 'hh_weight', 'hh_size', 'disp_income', 'health_exp')
#     
#     print(clean_df.head())