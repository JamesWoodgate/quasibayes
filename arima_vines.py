import numpy as np  
import matplotlib.pyplot as plt
import pyvinecopulib as pv
import torch

from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import norm
from scipy.optimize import minimize_scalar


#Produce one step ahead prediction from vines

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

def alphan(n):
    return (2-1/n)/(n+1)

def bg_copula(x, y, ro):
    return 1/(np.sqrt(1-np.square(ro)))*np.exp((np.square(x)-2*ro*x*y+np.square(y))/(2*(1-np.square(ro))))



def crps_integral(cdf_grid: torch.Tensor, grid:torch.Tensor, ys:torch.Tensor)-> torch.Tensor: 
    '''
    Calculates the CRPS scores from grids of cdf, x, y.

    Adapted from: https://github.com/kckhchen/recursive-vine-cop 
    '''
    sq = torch.square(cdf_grid-(grid>=ys).float())
    return  torch.trapz(sq, grid, dim=1)

def crps_integral_rho(rho, cdf, grid:torch.Tensor, ys:torch.Tensor)-> torch.Tensor: 
    '''
    Calculates the CRPS scores from grids of cdf, x, y.

    Adapted from: https://github.com/kckhchen/recursive-vine-cop 
    '''
    return  np.trapezoid(np.square(cdf(rho, grid)-(grid>=ys).astype(float)), grid)

def cdf_recursion(P, n, y):
    a = alphan(n)
    return lambda ro, x:  (1-a)*P(ro, x) + a* H(P(ro, x), P(ro, y), ro)

def calc_cdf(ys, P0):
    n = len(ys)
    cdf = P0
    for i in range(1, n-1):
        cdf = cdf_recursion(cdf, i, ys[i-1])
    return cdf


#lambda rho: crps_integral_rho(rho, cdf, grid, ys) 
 

if __name__ == "__main__":
    #cop = pv.Bicop(family=pv.gaussian, parameters=np.array([[.99]]))
    #cop.plot()  # surface plot of copula density
    #Simulate an ARIMA sequence given a seed.
    print("Simulating ARIMA")
    l=5
    nsims=1
    endog = np.zeros(10)
    xt = np.zeros((nsims,l))
    model = ARIMA(endog, order=(1,1,1))
    rng = np.random.default_rng(42)
    
    for i in range(nsims):
        xt[i,:] = model.simulate(params=[.7, .2, .5], 
                                nsimulations=l, 
                                initial_state=np.zeros(model.k_states),
                                random_state=rng )
        #plt.plot(xt[i,:])
    #plt.show()
    
    print("Calculating CDF Function")
    cdf = calc_cdf(xt[0], lambda ro, a: norm.cdf(a))

    print("starting cdf evaluation")
    print(cdf(0.1, 0))
    print("Maximising the CRPS wrt ro")
    xgrid = np.array([np.linspace(-2,2, l)])
          
    crps = lambda rho: -1*crps_integral_rho(rho, cdf, xgrid, xt)
    ro = np.array([np.linspace(0.1,0.99, num=l)])
    print(xt.shape)
    print(crps(ro))
    #ro = minimize_scalar(crps, bounds=(0,1))
    #print(ro)

    # print("Maximising LL wrt Ro")
    # ro = minimize_scalar(negll, bounds=(0,1))
    # print(ro)
        
