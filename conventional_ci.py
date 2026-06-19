import numpy as np

def compute_weighted_ci(y, s, omega):
    """
    Computes the conventional survey-weighted Concentration Index (CI_w).
    
    Parameters:
    -----------
    y : array-like
        Focal variable (e.g., healthcare expenditure).
    s : array-like
        SES variable (e.g., disposable income).
    omega : array-like
        Survey weights.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    omega = np.asarray(omega)
    
    # 1. Rank the data by SES (s)
    sort_idx = np.argsort(s)
    y_sorted = y[sort_idx]
    s_sorted = s[sort_idx]
    omega_sorted = omega[sort_idx]
    
    # 2. Calculate fractional rank (r_i)
    # The cumulative share of the population weights
    cum_omega = np.cumsum(omega_sorted)
    total_omega = np.sum(omega_sorted)
    r = (cum_omega - 0.5 * omega_sorted) / total_omega
    
    # 3. CI_w = (2 / mean(y)) * Cov_w(y, r)
    mean_y_w = np.average(y, weights=omega_sorted)
    
    # Weighted covariance between y and rank r
    cov_y_r = np.average((y_sorted - mean_y_w) * (r - 0.5), weights=omega_sorted)
    
    ci_w = (2 / mean_y_w) * cov_y_r
    return mean_y_w, ci_w