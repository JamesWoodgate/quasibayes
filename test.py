import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


# Create two 2x2 matrices
A = np.array([[.1,.2,.3]])

B = np.array([[0.1, 1]])

# 1. Using the @ operator (Recommended)
print(A.shape)
print(B.shape)
result = (A.T @ B)/np.square(A).T
before = (A.T@B)


def H(u, v, rho):
    '''
    Equation 5 in Quasi-Bayes Meets Vines: https://arxiv.org/pdf/2406.12764

    Inputs
    u, v : both are real valued
    ro : a real number on [0,1] to be optimised

    Outputs: A value of H

    ''' 
    if type(rho) == float:
        return norm.cdf((norm.ppf(u) - rho*norm.ppf(v))/np.sqrt(1-np.square(rho)))
    return norm.cdf((norm.ppf(u) - rho.T@norm.ppf(v))/np.sqrt(1-np.square(rho).T))
print(H(norm.cdf(B), norm.cdf(B), A))

# Output is [[19, 22], [43, 50]] for all three
