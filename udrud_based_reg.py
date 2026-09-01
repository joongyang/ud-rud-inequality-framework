import numpy as np
import pandas as pd

class RUDSocioeconomicModel:
    """
    Implements the UD/RUD Weighted Least Squares (WLS) regression framework 
    (Section 3) to evaluate and partition socioeconomic-related inequality.
    """
    
    def __init__(self):
        self.alpha_ = None
        self.beta_ = None
        self.indices_ = {}
        
    def fit(self, y, s, omega, gamma=0.0):
        y = np.asarray(y)
        s = np.asarray(s)
        omega = np.asarray(omega)
        
        # Section 4.1, Step 3: Isolating the Surplus (x_i = y_i - \gamma)
        valid_mask = y >= gamma
        y_val = y[valid_mask]
        s_val = s[valid_mask]
        omega_val = omega[valid_mask]
        
        x = y_val - gamma

        # Section 4.1, Step 4: Standardization (z_i and t_i)
        mean_y_w = np.average(y_val, weights=omega_val)
        mean_s_w = np.average(s_val, weights=omega_val)

        z = x / mean_y_w
        t = s_val / mean_s_w
        
        # Calculate the true mean of z
        mean_z_w = np.average(z, weights=omega_val)
        mean_t_w = 1.0 # t_i is still scaled by its own mean, so this remains 1

        # Section 4.3: WLS Regression (Equation 9: z_i = \alpha + \beta t_i + \epsilon_i)
        cov_zt_w = np.average((z - mean_z_w) * (t - mean_t_w), weights=omega_val)
        var_t_w = np.average((t - mean_t_w)**2, weights=omega_val)

        self.beta_ = cov_zt_w / var_t_w
        self.alpha_ = mean_z_w - (self.beta_ * mean_t_w) 

        # Section 3: Axiomatic Partitioning of Total Inequality
        # 1. Total Inequality (I_Total)
        i_total = np.average(z**2, weights=omega_val)

        # 2. Within-Distribution Share (I_Within)
        i_within = np.average((z - mean_z_w)**2, weights=omega_val)
        i_within_share = i_within / i_total

        # 3. Systematic Variation Share of Within-Distribution Inequality (I_{SES, Within})
        i_ses_within = (self.beta_**2) * var_t_w
        sys_var_share = i_ses_within / i_within

        # 4. SES-Explained Share of Total Inequality (I_{SES, Total})
        ses_explained_total = i_ses_within / i_total

        self.indices_ = {
            'Total Inequality': i_total,
            'Distance-to-Mean Component': mean_z_w**2, 
            'Within-Distribution Share': i_within_share,
            'Systematic Variation Share': sys_var_share,
            'SES-Explained Share': ses_explained_total
        }
                
        return self

    def summary(self):
        """Returns a summary string mirroring the empirical results table in Section 4.4."""
        if self.beta_ is None:
            return "Model has not been fitted yet."
            
        report = (
            f"==========================================================\n"
            f"   UD/RUD Regression-Based Inequality Partitioning (WLS)  \n"
            f"==========================================================\n"
            f"WLS Gradient (\u03b2_w):              {self.beta_:.4f}\n"
            f"WLS Intercept (\u03b1_w):             {self.alpha_:.4f}\n"
            f"----------------------------------------------------------\n"
            f"Axiomatic Inequality Partitioning:\n"
            f"  Total Inequality (I_Total):             {self.indices_['Total Inequality']:.4f}\n"
            f"  1. Within-Distribution Share:           {self.indices_['Within-Distribution Share']:.2%}\n"
            f"  2. Systematic Variation Share:          {self.indices_['Systematic Variation Share']:.2%}\n"
            f"  3. Net SES-Explained Share:             {self.indices_['SES-Explained Share']:.2%}\n"
            f"=========================================================="
        )
        return report