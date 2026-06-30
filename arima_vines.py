import numpy as np  
import matplotlib.pyplot as plt
import pyvinecopulib as pv

from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import norm
from scipy.optimize import minimize_scalar


#Produce one step ahead prediction from vines
def addfuncs(f1, f2):
    return lambda x: f1(x) + f2(x)

def addscalefuncs(a1, a2, f1, f2):
    return lambda x: a1*f1(x) + a2*f2(x)

def H(u, v, ro):
    '''
    Equation 5 in Quasi-Bayes Meets Vines: https://arxiv.org/pdf/2406.12764

    Inputs
    u, v : both are real valued
    ro : a real number on [0,1] to be optimised

    Outputs: A value of H

    ''' 
    return norm.cdf((norm.ppf(u) - ro*norm.ppf(v))/np.sqrt(1-np.square(ro)))

def alphan(n):
    return (2-1/n)/(n+1)

def bg_copula(x, y, ro):
    return 1/(np.sqrt(1-np.square(ro)))*np.exp((np.square(x)-2*ro*x*y+np.square(y))/(2*(1-np.square(ro))))

def cdf_recursion(P, n, y):
    a = alphan(n)
    return lambda ro, x:  (1-a)*P(ro, x) + a* H(P(ro, x), P(ro, y), ro)

def nll_recursion(nll, x, P, n, j):
    a = alphan(j-1)
    return lambda ro : nll(ro) - (n-j)*(1-a+a*bg_copula(P(ro, x[j+1]), P(ro, x[j]), ro))

def ll_rbp_ro(x, P0):
    n = len(x)

    like = lambda ro: 0
    cdf = [P0]*n
    for i in range(1, n):
        cdf[i] = cdf_recursion(cdf[i-1], i, x[i], x[i-1])
        for j in range(1, i-1):
            print(like, "\n")
            like = addfuncs(like, lambda ro, j=j, cdf_val=cdf[j-1]: -np.log((1-alphan(j))+alphan(j)*bg_copula(cdf_val(ro, x[j]), cdf_val(ro, x[j-1]))))
    return like

def neg_ll_rbp_ro(x, P0):
    n = len(x)
    cdf = [P0]*n
    pdf = [None]*n
    nll = lambda ro: 0
    for i in range(1, n-1):
        cdf[i] = cdf_recursion(cdf[i-1], i, x[i-1])

    for j in range(2,n-1):
        a = alphan(j-1)
        nll = nll_recursion(nll, x, cdf[j-1], n, j)

    return nll


if __name__ == "__main__":
    #cop = pv.Bicop(family=pv.gaussian, parameters=np.array([[.99]]))
    #cop.plot()  # surface plot of copula density
    #Simulate an ARIMA sequence given a seed.
    print("Simulating ARIMA")
    l=100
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
    
    print("Calculating Ro Log-Likelihood Function")
    negll = neg_ll_rbp_ro(xt[0], lambda ro, a: norm.cdf(a))

    print("Plotting in r")
    r = np.linspace(0, 0.99)
    y = negll(r)

    plt.plot(r, y)
    plt.show()

    print("Maximising LL wrt Ro")
    ro = minimize_scalar(negll, bounds=(0,1))
    print(ro)
        

