import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import pyvinecopulib as pv


a = np.array([1,2,3,0])
b = np.array([4,5,3,0])
c = np.array([4,5,1,2])
# conditioning = np.setxor1d(a, b) #returns sorted array
# conditionals = np.intersect1d(a, b, return_indices=True)
# idxs = np.sort(conditionals[2])
# print(conditioning, conditionals[2], b[idxs])

cops = np.array([[2, 1, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0],
        [4, 1, 0, 0, 0, 0, 0],
        [5, 3, 0, 0, 0, 0, 0],
        [6, 1, 0, 0, 0, 0, 0]])

def t_idx(t:int, dim:int)->int:
    '''
    Finds the starting index of a tree along a flattened array of copulas.
    '''
    return int(t*(dim+1-(t+1)/2))


t=0
d=5
for i in range(15):
    t += i//t_idx(t+1, d)
    print(t, t_idx(t+1, d))

