import numpy as np

def compute_weighted_ci(y, s, omega):
    """
    Computes the conventional survey-weighted Concentration Index (CI_w).
    
    In the context of the manuscript (Section 2), this function calculates the 
    baseline metric that suffers from the "information mixture" (Problem 1) 
    and "ambiguous interpretation" (Problem 6) flaws.
    
    Parameters:
    -----------
    y : array-like
        Raw focal variable (e.g., healthcare expenditure, y_i).
    s : array-like
        SES variable (e.g., disposable income, s_i).
    omega : array-like
        Survey weights (f_i or w_i).
        
    Returns:
    --------
    mean_y_w : float
        The survey-weighted mean of the focal variable.
    ci_w : float
        The conventional Concentration Index.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    omega = np.asarray(omega)
    
    # 1. Rank the data by SES (s_i)
    sort_idx = np.argsort(s)
    y_sorted = y[sort_idx]
    s_sorted = s[sort_idx]
    omega_sorted = omega[sort_idx]
    
    # 2. Calculate fractional rank (r_i) 
    # (Manuscript Problem 2: Loss of Information by compressing cardinal SES)
    cum_omega = np.cumsum(omega_sorted)
    total_omega = np.sum(omega_sorted)
    r = (cum_omega - 0.5 * omega_sorted) / total_omega
    
    # 3. CI_w = (2 / mean(y)) * Cov_w(y, r)
    mean_y_w = np.average(y, weights=omega_sorted)
    
    # Weighted covariance between y and rank r
    cov_y_r = np.average((y_sorted - mean_y_w) * (r - 0.5), weights=omega_sorted)
    
    ci_w = (2 / mean_y_w) * cov_y_r
    return mean_y_w, ci_w