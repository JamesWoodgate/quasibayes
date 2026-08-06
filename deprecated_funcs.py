import numpy as np  

def alphan(n):
    return (2-1/n)/(n+1)

def addfuncs(f1, f2):
    return lambda x: f1(x) + f2(x)

def addscalefuncs(a1, a2, f1, f2):
    return lambda x: a1*f1(x) + a2*f2(x)

def cdf_recursion(P, n, y):
    a = alphan(n)
    return lambda ro, x:  (1-a)*P(ro, x) + a* H(P(ro, x), P(ro, y), ro)

def nll_recursion(nll, x, P, n, j):
    a = alphan(j-1)
    return lambda ro : nll(ro) - (n-j)*(1-a+a*bg_copula(P(ro, x[j+1]), P(ro, x[j]), ro))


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