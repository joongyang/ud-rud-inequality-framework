import numpy as np
import pandas as pd

# ==========================================================
# LEVEL 1: THE MATHEMATICAL PRIMITIVES (EVT Spacing)
# ==========================================================
def cookes_base_estimate(y_k):
    """Calculates Cooke's (1979) base estimate using minimax weights (Eq. 7)."""
    if len(y_k) == 0: 
        return np.nan
        
    k = len(y_k)
    if k < 2: 
        return y_k[0]
        
    y_1 = y_k[0]
    j_vals = np.arange(1, k)
    
    # Vectorized calculation of the minimax weights (xi_j)
    xi = (2 * (k - j_vals)) / (k * (k - 1))
    
    # Vectorized calculation of all geometric gaps
    gaps = np.diff(y_k)
    
    estimate = y_1 - np.sum(xi * gaps)
    return estimate

def cluster_jackknife(y_k):
    """
    Appendix A, Algorithm 2: The Jackknife Estimator.
    Actively filters out first-order asymptotic bias via leave-one-cluster-out 
    recalculation (Eq. 8).
    """
    k = len(y_k)
    base_est = cookes_base_estimate(y_k)
    
    if np.isnan(base_est):
        return np.nan
    if k < 2:
        return base_est
    
    jackknife_sum = 0
    valid_iterations = 0
    
    for m in range(k):
        y_minus_m = np.delete(y_k, m)
        res = cookes_base_estimate(y_minus_m)
        
        if not np.isnan(res):
            jackknife_sum += res
            valid_iterations += 1
            
    if valid_iterations < k:
        return np.nan
        
    # Equation (8): \hat{\gamma}^{Jack}
    return k * base_est - ((k - 1) / k) * jackknife_sum

# ==========================================================
# LEVEL 2: THE DRIVER (Survey-Weight Adaptations)
# ==========================================================

def get_unique_support(y, w):
    """
    Appendix A, Algorithm 1 (Part 1): Aggregates raw weighted data 
    into unique support points to prevent zero-gaps in spacing estimators.
    """
    df = pd.DataFrame({'y': np.array(y), 'w': np.array(w)})
    support = df.groupby('y', as_index=False)['w'].sum()
    support = support.sort_values('y').reset_index(drop=True)
    return support['y'].values

def calculate_k_max(y, w, p=0.05):
    """
    Appendix A, Algorithm 1 (Part 2): Weight Calibration.
    Determines the maximum truncation parameter (K_max) based on the target 
    fractional tail depth (p) using cumulative survey weights.
    """
    y = np.array(y)
    w = np.array(w)
    N = np.sum(w)
    target_weight = p * N
    
    df = pd.DataFrame({'y': y, 'w': w})
    support_w = df.groupby('y')['w'].sum().sort_index()
    cum_w = support_w.cumsum().values
    
    k_max = np.searchsorted(cum_w, target_weight, side='right')
    return k_max

def estimate_gamma_for_k(y, w, k):
    """Calculates the weight-calibrated Jackknife estimate for a specific k."""
    y_unique = get_unique_support(y, w) 
    
    if len(y_unique) == 0:
        return np.nan
        
    k_actual = min(k, len(y_unique))
    y_k = y_unique[:k_actual]
    
    return cluster_jackknife(y_k)

# ==========================================================
# LEVEL 3: THE OPTIMIZER (PLATEAU DETECTION)
# ==========================================================

def detect_plateau_and_estimate(y, w, k_range, window_size=5):
    """
    Appendix A, Algorithm 3: Empirical Plateau Detection.
    Isolates the stable region by finding the median k* yielding the 
    minimum rolling variance.
    """
    estimates = []
    
    for k in k_range:
        estimates.append(estimate_gamma_for_k(y, w, k))
        
    valid_estimates = pd.Series(estimates, index=k_range).dropna()
    
    if valid_estimates.empty:
        return np.nan, np.nan
        
    # Calculate rolling standard deviation with window size W (default=5)
    rolling_std = valid_estimates.rolling(window=window_size).std()
    
    # Identify k*
    best_k = rolling_std.idxmin()
    
    if pd.isna(best_k):
        return valid_estimates.mean(), valid_estimates.index[0]
        
    return valid_estimates[best_k], best_k