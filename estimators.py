import numpy as np
import pandas as pd

class ClusterJackknifeEstimator:
    """
    Implements the weight-calibrated Cluster-Jackknife estimator for the 
    egalitarian baseline using Extreme Value Theory (EVT), as proposed 
    in the UD/RUD income framework.
    """
    
    def __init__(self, p=0.05, k_min=20, w_window=5):
        """
        Parameters:
        -----------
        p : float
            Target fractional depth of the tail (default 0.05).
        k_min : int
            Initial search parameter to bypass small-sample volatility (default 20).
        w_window : int
            Moving window size for rolling variance plateau detection (default 5).
        """
        self.p = p
        self.k_min = k_min
        self.w_window = w_window
        
        self.k_star_ = None
        self.gamma_hat_ = None
        self.empirical_trajectory_ = None

    def _cooke_base_estimate(self, y_unique):
        """
        Calculates the base spacing estimate on unique values.
        """
        k = len(y_unique)
        if k < 2:
            return np.nan
            
        y_1 = y_unique[0]
        # Calculate geometric gaps: (y_{j+1} - y_j)
        gaps = np.diff(y_unique) 
        
        # Calculate Cooke's spacing weights (xi_j)
        j_vals = np.arange(1, k)
        xi = (2 * (k - j_vals)) / (k * (k - 1))
        
        return y_1 - np.sum(xi * gaps)

    def fit(self, y, w):
        """
        Executes the three-step algorithm to find the egalitarian baseline.
        
        Parameters:
        -----------
        y : array-like
            Raw focal variable (e.g., equivalized income or health expenditure).
        w : array-like
            Survey weights (population-adjusted analytical weights).
        """
        y = np.asarray(y)
        w = np.asarray(w)
        
        # -------------------------------------------------------------
        # Aggregate ties into unique values
        # -------------------------------------------------------------
        df = pd.DataFrame({'y': y, 'w': w})
        df_unique = df.groupby('y', as_index=False)['w'].sum().sort_values('y')
        y_u = df_unique['y'].values
        w_u = df_unique['w'].values
        
        # -------------------------------------------------------------
        # Algorithm 1: Weight Calibration
        # -------------------------------------------------------------
        N = np.sum(w_u)
        cum_w = np.cumsum(w_u)
        
        # Find K_max: maximum unique values where cumulative weight <= p * N
        valid_indices = np.where(cum_w <= self.p * N)[0]
        if len(valid_indices) == 0:
            k_max = len(y_u)
        else:
            k_max = valid_indices[-1] + 1  # +1 because k is a count
            
        k_max = min(k_max, len(y_u))
        
        # -------------------------------------------------------------
        # Algorithm 2: The Cluster-Jackknife Estimator
        # -------------------------------------------------------------
        gamma_jack_vals = {}
        
        # Ensure the search space is logical
        search_start = min(self.k_min, k_max)
        
        for k in range(search_start, k_max + 1):
            y_k = y_u[:k]
            
            # Step 2.1: Base Cooke's Estimate
            gamma_base = self._cooke_base_estimate(y_k)
            
            # Step 2.2: Leave-One-Cluster-Out Estimates
            gamma_jack_m = np.zeros(k)
            for m in range(k):
                y_k_minus_m = np.delete(y_k, m)
                gamma_jack_m[m] = self._cooke_base_estimate(y_k_minus_m)
                
            # Step 2.3: Jackknife Bias Correction
            gamma_jack = (k * gamma_base) - (((k - 1) / k) * np.sum(gamma_jack_m))
            gamma_jack_vals[k] = gamma_jack
            
        # -------------------------------------------------------------
        # Algorithm 3: Empirical Plateau Detection
        # -------------------------------------------------------------
        k_list = list(gamma_jack_vals.keys())
        gamma_list = list(gamma_jack_vals.values())
        
        best_rolling_var = np.inf
        best_k_star = None
        
        if len(gamma_list) >= self.w_window:
            # Slide the window W across the estimates
            for i in range(len(gamma_list) - self.w_window + 1):
                window_gammas = gamma_list[i : i + self.w_window]
                window_ks = k_list[i : i + self.w_window]
                
                var_w = np.var(window_gammas, ddof=1)
                
                if var_w < best_rolling_var:
                    best_rolling_var = var_w
                    # Identify optimal k* as the median of the stable window
                    best_k_star = int(np.median(window_ks))
                    
            self.k_star_ = best_k_star
            self.gamma_hat_ = gamma_jack_vals[self.k_star_]
        else:
            # Fallback if the valid search space is smaller than W
            self.k_star_ = k_list[-1]
            self.gamma_hat_ = gamma_list[-1]
            
        self.empirical_trajectory_ = gamma_jack_vals
        
        return self

# =====================================================================
# EXAMPLE USAGE
# =====================================================================
# if __name__ == "__main__":
#     import numpy as np
#     import pandas as pd
#     
#     print("Generating synthetic household survey data...")
#     np.random.seed(42)
#     
#     # 1. Generate mock data (e.g., mimicking KHFS income dataset)
#     n_households = 10000
#     # Assume a baseline of 5000, plus a lognormal distribution for inequality
#     base_income = 5000
#     surplus_income = np.random.lognormal(mean=9, sigma=1.2, size=n_households)
#     income = base_income + surplus_income
#     
#     # Generate survey weights (e.g., household weights * household size)
#     weights = np.random.uniform(30, 150, size=n_households) 
#     
#     # Create DataFrame
#     df = pd.DataFrame({'equivalized_income': income, 'omega_w': weights})
#     
#     # 2. Instantiate the estimator
#     # p=0.05 (5% target depth), k_min=20 (skip first 20), w_window=5 (rolling var)
#     print("Instantiating ClusterJackknifeEstimator...")
#     estimator = ClusterJackknifeEstimator(p=0.05, k_min=20, w_window=5)
#     
#     # 3. Fit the model to estimate the egalitarian baseline
#     print("Fitting the model... (this executes the 3-step algorithm)")
#     estimator.fit(df['equivalized_income'], df['omega_w'])
#     
#     # 4. Extract and print the results
#     print("\n--- ESTIMATION RESULTS ---")
#     print(f"Optimal unique extreme values (k*): {estimator.k_star_}")
#     print(f"Estimated Egalitarian Baseline (\u03b3\u0302): {estimator.gamma_hat_:.2f}")
#     
#     # 5. Access the trajectory (useful for plotting the plateau)
#     trajectory = estimator.empirical_trajectory_
#     # Example of extracting points for a plot:
#     # ks = list(trajectory.keys())
#     # gammas = list(trajectory.values())
#     print(f"\nTrajectory evaluated {len(trajectory)} different k values.")
# =====================================================================