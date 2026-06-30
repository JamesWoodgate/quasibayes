import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def addfuncs(f1, f2):
    return lambda x: f1(x)+ 2.1*f2(x)

def add(f, g):
    def h(x):
        return f(x)+g(x)
    return h

a = lambda x: norm.pdf(x, loc=2)
b =  lambda x: norm.pdf(x, loc = 5)

x = np.linspace(-5, 15, 100)
plt.plot(x, a(x))
plt.plot(x, b(x))
plt.plot(x, addfuncs(a, b)(x))
plt.show()
