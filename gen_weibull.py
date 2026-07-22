import numpy as np

def generate_3p_weibull(n, gamma, scale, shape):
    """
    Generates data from a 3-parameter Weibull distribution.
    
    This function is used to conduct the Monte Carlo performance and sensitivity 
    analysis (Appendix B) comparing the weight-calibrated Jackknife estimator 
    against Cooke's base estimator under heavy-tailed conditions.
    
    Formula: y = gamma + scale * (Weibull(shape))^(1/shape)
    
    Parameters:
    n : int - Sample size
    gamma : float - Location parameter (The egalitarian baseline threshold)
    scale : float - Scale parameter (lambda)
    shape : float - Shape parameter (alpha, varying from 1.0 to 3.0 in Appendix B)
    """
    # np.random.weibull returns values from a Weibull distribution with shape=alpha, scale=1
    # We transform it to the 3-parameter version to simulate the unequal surplus
    base_weibull = np.random.weibull(shape, n)
    return gamma + (scale * base_weibull)