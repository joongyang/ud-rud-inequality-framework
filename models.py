import numpy as np
import pandas as pd

class RUDSocioeconomicModel:
    """
    Implements the UD/RUD Weighted Least Squares (WLS) regression framework 
    to evaluate socioeconomic-related inequality.
    """
    
    def __init__(self):
        """
        Initializes the model. No hyperparameters are strictly required 
        for the exact WLS solution, but attributes are prepared.
        """
        self.alpha_ = None
        self.beta_ = None
        self.indices_ = {}
        self.decomposition_df_ = None
        
    def fit(self, y, s, omega, gamma=0.0):
        """
        Fits the WLS model and partitions the inequality.
        
        Parameters:
        -----------
        y : array-like
            Raw focal variable (e.g., equivalized healthcare expenditure).
        s : array-like
            Raw SES variable (e.g., equivalized disposable income).
        omega : array-like
            Survey weights (population-adjusted analytical weights).
        gamma : float
            The egalitarian baseline threshold (default is 0.0 for full-sample).
        """
        y = np.asarray(y)
        s = np.asarray(s)
        omega = np.asarray(omega)
        
        # -------------------------------------------------------------
        # Step 1: Sub-sample and Surplus Transformation
        # -------------------------------------------------------------
        # Filter for observations strictly above the baseline
        valid_mask = y >= gamma
        y_val = y[valid_mask]
        s_val = s[valid_mask]
        omega_val = omega[valid_mask]
        
        # Calculate the pure unequal surplus (UD focal variable)
        x = y_val - gamma
        
        # -------------------------------------------------------------
        # Step 2: Relative Variable Standardization
        # -------------------------------------------------------------
        total_weight = np.sum(omega_val)
        
        # Weighted means
        mean_x_w = np.average(x, weights=omega_val)
        mean_s_w = np.average(s_val, weights=omega_val)
        
        # Relative focal variable (z_i) and relative SES metric (t_i)
        z = x / mean_x_w
        t = s_val / mean_s_w
        
        # -------------------------------------------------------------
        # Step 3: WLS Regression (z_i = alpha + beta * t_i + epsilon)
        # -------------------------------------------------------------
        # Since mean_z_w = 1 and mean_t_w = 1 by construction, 
        # the WLS slope simplifies beautifully.
        cov_zt_w = np.average((z - 1) * (t - 1), weights=omega_val)
        var_t_w = np.average((t - 1)**2, weights=omega_val)
        
        self.beta_ = cov_zt_w / var_t_w
        self.alpha_ = 1 - (self.beta_ * 1) # Because mean(z) = mean(t) = 1
        
        # Predicted values and residuals
        z_hat = self.alpha_ + self.beta_ * t
        residuals = z - z_hat
        
        # -------------------------------------------------------------
        # Step 4: Axiomatic Variance Partitioning
        # -------------------------------------------------------------
        # 1. Total Inequality (Uncentered Second Moment: L_{2,q}^2)
        i_total = np.average(z**2, weights=omega_val)
        
        # 2. Distance-to-Mean Component (Since mean_z = 1, this is strictly 1.0)
        distance_to_mean = 1.0 
        
        # 3. Internal Variation Component
        i_within = np.average((z - 1)**2, weights=omega_val)
        
        # 4. SES-Explained Systematic Variation
        i_ses_within = (self.beta_**2) * var_t_w
        
        # 5. SES-Explained Share (Weighted R-squared)
        ses_share_internal = i_ses_within / i_within
        ses_share_total = i_ses_within / i_total
        
        # Store results
        self.indices_ = {
            'Total_Inequality_Uncentered': i_total,
            'Distance_to_Mean_Equality': distance_to_mean,
            'Internal_Variation': i_within,
            'SES_Systematic_Variation': i_ses_within,
            'SES_Share_of_Internal_Var': ses_share_internal,
            'SES_Share_of_Total_Ineq': ses_share_total
        }
        
        return self

    def summary(self):
        """
        Returns a cleanly formatted string summarizing the model outputs,
        designed to mimic the structure of an academic table.
        """
        if self.beta_ is None:
            return "Model has not been fitted yet."
            
        report = (
            f"==========================================================\n"
            f"          UD/RUD SES Inequality WLS Decomposition         \n"
            f"==========================================================\n"
            f"WLS Gradient (\u03b2):               {self.beta_:.5f}\n"
            f"WLS Intercept (\u03b1):              {self.alpha_:.5f}\n"
            f"----------------------------------------------------------\n"
            f"Axiomatic Inequality Partitioning:\n"
            f"  1. Total Inequality (Uncentered):   {self.indices_['Total_Inequality_Uncentered']:.5f}\n"
            f"  2. Baseline Distance-to-Mean:       {self.indices_['Distance_to_Mean_Equality']:.5f}\n"
            f"  3. Internal Variation:              {self.indices_['Internal_Variation']:.5f}\n"
            f"     |-- SES Systematic Variation:    {self.indices_['SES_Systematic_Variation']:.5f}\n"
            f"----------------------------------------------------------\n"
            f"Proportional Interpretations:\n"
            f"  SES Share of Internal Var (R\u00b2_w):   {self.indices_['SES_Share_of_Internal_Var']:.2%}\n"
            f"  SES Share of Total Inequality:      {self.indices_['SES_Share_of_Total_Ineq']:.2%}\n"
            f"=========================================================="
        )
        return report

# =====================================================================
# EXAMPLE USAGE
# =====================================================================
# if __name__ == "__main__":
#     # Mimicking the conditional approach (Approach B) we discussed
#     np.random.seed(42)
#     n = 5000
#     
#     # Synthetic Equivalized Data
#     income = np.random.lognormal(mean=10, sigma=0.8, size=n)
#     health_exp = np.random.lognormal(mean=6, sigma=1.2, size=n)
#     weights = np.random.uniform(1, 5, size=n)
#     
#     # Assume we found a system-entry cost of gamma = 150 from estimators.py
#     estimated_gamma = 150.0 
#     
#     # Initialize and Fit
#     model = RUDSocioeconomicModel()
#     model.fit(y=health_exp, s=income, omega=weights, gamma=estimated_gamma)
#     
#     # Print academic summary
#     print(model.summary())