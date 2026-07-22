import numpy as np

# ==========================================
# UD/RUD METRICS ENGINE
# ==========================================

def weighted_mean(val, w):
    return np.average(val, weights=w)

def weighted_variance(val, w):
    mean_val = weighted_mean(val, w)
    return np.average((val - mean_val)**2, weights=w)

def weighted_gini(val, w):
    """Calculates the weighted Gini coefficient via the covariance method."""
    sorted_indices = np.argsort(val)
    val_sorted = val[sorted_indices]
    w_sorted = w[sorted_indices]
    
    cum_w = np.cumsum(w_sorted)
    total_w = cum_w[-1]
    
    mean_val = weighted_mean(val_sorted, w_sorted)
    if mean_val == 0:
        return 0.0
        
    w_prop = w_sorted / total_w
    cum_w_prop = np.cumsum(w_prop)
    
    # F(y) is the cumulative distribution function
    F = cum_w_prop - (w_prop / 2)
    
    cov = np.cov(val_sorted, F, aweights=w_prop)[0][1]
    return 2 * cov / mean_val

def calculate_ud_rud_metrics(y, w, gamma):
    """
    Calculates the foundational UD/RUD scale-independent inequality metrics.
    L2_q_sq is equivalent to the Total Inequality (I_Total) partitioned 
    in the WLS regression framework (Section 3).
    """
    y = np.array(y)
    w = np.array(w)
    
    mu_y = weighted_mean(y, w)
    gini_y = weighted_gini(y, w)
    cv_y = np.sqrt(weighted_variance(y, w)) / mu_y if mu_y != 0 else 0
    
    # Isolate unequal surplus and transform to RUD space
    x = y - gamma          
    z = x / mu_y           
    
    mu_z = weighted_mean(z, w)
    var_z = weighted_variance(z, w)
    cv_z = np.sqrt(var_z) / mu_z if mu_z != 0 else 0
    gini_z = weighted_gini(z, w)
    
    # L1 Norms
    L1_c = mu_z
    L1_q = mu_z
    L1_cq = 2 * mu_z
    
    # Squared L2 Norms
    L2_c_sq = mu_z * (1 - gini_z)
    L2_q_sq = (mu_z ** 2) + var_z  # Equivalent to I_Total
    L2_cq_sq = L2_c_sq + L2_q_sq
    
    return {
        'Gamma^': gamma,
        'mu_y': mu_y,
        'Gini_y': gini_y,
        'CV_y': cv_y,
        'mu_z': mu_z,
        'V_z': var_z,
        'Gini_z': gini_z,
        'CV_z': cv_z,
        'L1_c': L1_c,
        'L1_q': L1_q,
        'L1_cq': L1_cq,
        'L2_c_sq': L2_c_sq,
        'L2_q_sq': L2_q_sq,
        'L2_cq_sq': L2_cq_sq
    }