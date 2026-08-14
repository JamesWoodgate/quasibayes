import pyvinecopulib as pv
import matplotlib.pyplot as plt
import numpy as np
import pyvinecopulib.torch as pvtorch
from itertools import chain

def t_idx(t:int, dim:int)->int:
    '''
    Finds the starting index of a tree along a flattened array of copulas.
    '''
    return int(t*(dim+1-(t+1)/2))


#This can be way more efficient with the matrix I think. Not sure how to implement that currently.
#Requires unit Testing. Won't work to the same pdf after 3d
def eval_h_functions(u: np.array, vine:pv.Vinecop)-> tuple: #Should this be put into torch (we need gradients)?
    '''
    Evaluates all h functions required for the vine structure, therefore allowing conditional copulas to be evaluated
    from these values (From a structure containing the tree subset to condition on).
    '''
    cops = vine.get_trees() #Indexing: [tree][edges][other]. Order of edges is not necessarily increasing in ['conditioning'][0].
    n = u.shape[0]
    d = u.shape[1]
    n_cft = len(cops[0]) #Number of copulas in the first tree
    n_cs = len(sum(cops, []))
    h_evals = np.zeros((d+n_cs,2,n)) #Flatten over trees and edges so we have
                                                # a nice data structure to deal with (i.e. numpy/torch)
                                                # n_cops, 2, n
    h_evals[:d, 0] = h_evals[:d, 1] = u.T
    h_pointers = np.zeros((n_cs, 2, 2), dtype=int)

    for j, cop in enumerate(cops[0]):
        c1, c2 = cop['conditioned']
        c1 -= 1
        c2 -= 1
        # If I put something for c2>c1 etc. I also need to put it here.
        h_evals[j+d,0] = cop['pair_copula'].hfunc1(u[:, [c1,c2]]) # c2|c1
        h_evals[j+d,1] = cop['pair_copula'].hfunc2(u[:, [c1,c2]]) # c1|c2

        mask = ((c1, c2),(0,0))
        h_pointers[j] = mask

    for i in range(1,len(cops)): #trees, t>0
        for j, cop in enumerate(cops[i]): #edges
            #I want to find the h_eval required to compute the next one correctly according to the vine.
            c1, c2 = cop['conditioned']
            cing = cop['conditioning']
            up1 = np.append(cing, c1)
            up2 = np.append(cing, c2)
            nup = i+1

            count = 0
            new_eval_start = t_idx(i+1, d)
            point_start = t_idx(i, d-1)
            old_eval_start = t_idx(i, d)
            #Can I vectorise this - numpy?
            #Find the h_evals in the vine above corresponding to the current copula.
            print(len(cops[i-1]))
            for k, upcop in enumerate(cops[i-1]):
                allc = upcop['conditioned']+tuple(upcop['conditioning'])

                if np.sum(np.isin(up1, allc))==nup: # Use np.all?
                    idx1 = k
                    count += 1
                    if count == 2:
                        break
                elif np.sum(np.isin(up2, allc))==nup:
                    idx2 = k
                    count += 1
                    if count == 2:
                        break
            
            #Which h-function should I use?
            if cops[i-1][idx1]['conditioned'][0]==c1:
                funcidx1 = 1
            else:
                funcidx1 = 0
            if cops[i-1][idx2]['conditioned'][0]==c2:
                funcidx2 = 1
            else:
                funcidx2 = 0
            print("old_eval_start = ", old_eval_start, "idx1 = ", idx1, "idx2 = ", idx2)
            mask = ((old_eval_start+ idx1, old_eval_start+ idx2),(funcidx1,funcidx2))# Points to correct h_evals
            h_pointers[point_start+j] = mask

            #Assign h function evaluations # if statement has not fixed it.
            h_evals[new_eval_start+j,0] = cop['pair_copula'].hfunc1(h_evals[mask].T)
            h_evals[new_eval_start+j,1] = cop['pair_copula'].hfunc2(h_evals[mask].T)

    return h_evals, (h_pointers[:,0], h_pointers[:,1])

def find_subtree_mask(conditioning_set:tuple, trees:list)->np.array:
    '''
    Finds the complement of the sub tree in the list of trees given. Returns a boolean array with True corresponding to the copulas which 
    should be evaluated.

    By definition in the conditioning-set control knob, there wil be a sub-tree containing the conditioning set, fitted first.
    Hence we only need to look for a tree of smaller depth!

    There are specific cases that do not require this method, such as if there are only two conditioned variables, positioned at either end of the order.
    '''
    mask = np.zeros_like(trees, dtype=bool)

    for i, cop in enumerate(trees):
        allc = cop['conditioned']+tuple(cop['conditioning'])
        # Is there a number that isn't in the conditioning set? Set to True
        mask[i] = False in np.isin(allc, conditioning_set)
    return mask

def conditional_copula(conditioning_set, vine:pv.Vinecop):
    def cond_cop(data):
        density = 1
        #unpack trees into maskable array
        #pass trees into eval_h_funcs
        #pass trees into find_subtree_mask
        #mask trees, h_evals, h_pointers
        #iterate over masked items, taking product
        #n_cops = t_idx(vine.dim, vine.dim)

        treesnp = np.fromiter(chain.from_iterable(vine.get_trees()), dtype=object)
        h_evals, h_points = eval_h_functions(data, vine)
        mask = find_subtree_mask(conditioning_set, treesnp)
        print(mask)
        treesnp = treesnp[mask]
        h_points = tuple(np.array(h_points)[:, mask])

        for i, cop in enumerate(treesnp):
            print(h_evals[h_points][i].T, i)
            density *= cop['pair_copula'].pdf(h_evals[h_points][i].T)
        return density

    return cond_cop

class conditional_vine_copula:
    '''
    Class to mimic some of pv.Vinecop for cleaner code.

    Can calculate the pdf of a conditional vine copula when passed a pv.Vinecop object constructed with a conditional set.
    '''
    def __init__(self, conditioning_set, vine:pv.Vinecop):
        if len(conditioning_set) == 1:
            print("WARNING: This wil not produce the true conditional pdf, you must not multiply by the marginal of the conditioning variable")
        if len(conditioning_set) == 2:
            print("WARNING: If the copula of the conditioning is not contained in the Vine, this will not give the correct value.")
        
        self.vine = vine
        self.trees_np = np.fromiter(chain.from_iterable(vine.get_trees()), dtype=object)

        self.subtree_mask = self.__find_subtree_mask(conditioning_set)
        self.conditioning_set = np.array(conditioning_set)
        self.ed_set = np.setdiff1d(vine.order, conditioning_set)
        print(self.ed_set)
        self.subtrees_np = self.trees_np[self.subtree_mask]

    def __find_subtree_mask(self, conditioning_set:tuple)->np.array:
        '''
        Finds the complement of the sub tree in the list of trees given. Returns a boolean array with True corresponding to the copulas which 
        should be evaluated.

        By definition in the conditioning-set control knob, there wil be a sub-tree containing the conditioning set, fitted first.
        Hence we only need to look for a tree of smaller depth!

        There are specific cases that do not require this function, such as if there are only two conditioned variables, positioned at either end of the order.
        '''
        mask = np.zeros_like(self.trees_np, dtype=bool)

        for i, cop in enumerate(self.trees_np):
            allc = cop['conditioned']+tuple(cop['conditioning'])
            # Is there a number that isn't in the conditioning set? Set to True
            mask[i] = False in np.isin(allc, conditioning_set)
        return mask
    
    @staticmethod
    def __t_idx(t:int, dim:int)->int:
        '''
        Finds the starting index of a tree along a flattened array of copulas.
        '''
        return int(t*(dim+1-(t+1)/2))

    def __eval_h_functions(self, u: np.array)-> tuple: #Should this be put into torch (we need gradients)?
        '''
        Evaluates all h functions required for the vine structure, therefore allowing conditional copulas to be evaluated
        from these values (From a structure containing the tree subset to condition on).
        '''
        cops = self.trees_np #Indexing: [tree][edges][other]. Order of edges is not necessarily increasing in ['conditioning'][0].
        n = u.shape[0]
        d = u.shape[1]
        n_cs = len(cops)
        h_evals = np.zeros((d+n_cs,2,n)) #Flatten over trees and edges so we have
                                                    # a nice data structure to deal with (i.e. numpy/torch)
                                                    # n_cops, 2, n
        h_evals[:d, 0] = h_evals[:d, 1] = u.T
        h_pointers = np.zeros((n_cs, 2, 2), dtype=int)
        end_first_tree = self.__t_idx(1, d-1)
        # Go through the first tree, this works!
        for j, cop in enumerate(cops[0:end_first_tree]):
            c1, c2 = cops[j]['conditioned']
            c1 -= 1
            c2 -= 1
            h_evals[j+d,0] = cop['pair_copula'].hfunc1(u[:, [c1,c2]]) # c2|c1
            h_evals[j+d,1] = cop['pair_copula'].hfunc2(u[:, [c1,c2]]) # c1|c2

            mask = ((c1, c2),(0,0))
            h_pointers[j] = mask
        t=1
        #Go through trees > 1. This does not work with indexing!
        for j, cop in enumerate(cops[end_first_tree:]):

                t += (j+self.__t_idx(t, d-1))//self.__t_idx(t+1, d-1)
                point_start = self.__t_idx(t-1, d-1)
                new_point_start = self.__t_idx(t, d-1)
                old_eval_start = self.__t_idx(t, d)
                #I want to find the h_eval required to compute the next one correctly according to the vine.
                c1, c2 = cop['conditioned']
                cing = cop['conditioning']
                up1 = np.append(cing, c1)
                up2 = np.append(cing, c2)
                nup = t+1

                count = 0
                #Can I vectorise this - numpy?
                #Find the h_evals in the vine above corresponding to the current copula.
                for k, upcop in enumerate(cops[point_start:new_point_start]):
                    allc = upcop['conditioned']+tuple(upcop['conditioning'])

                    if np.sum(np.isin(up1, allc))==nup: # Use np.all?
                        idx1 = k
                        count += 1
                        if count == 2:
                            break
                    elif np.sum(np.isin(up2, allc))==nup:
                        idx2 = k
                        count += 1
                        if count == 2:
                            break
                #Which h-function should I use?
                if cops[point_start+idx1]['conditioned'][0]==c1:
                    funcidx1 = 1
                else:
                    funcidx1 = 0
                if cops[point_start+idx2]['conditioned'][0]==c2:
                    funcidx2 = 1
                else:
                    funcidx2 = 0

                mask = ((old_eval_start+ idx1, old_eval_start+ idx2),(funcidx1,funcidx2))# Points to correct h_evals
                h_pointers[end_first_tree+j] = mask

                #Assign h function evaluations # if statement has not fixed it.
                h_evals[d+end_first_tree+j,0] = cop['pair_copula'].hfunc1(h_evals[mask].T)
                h_evals[d+end_first_tree+j,1] = cop['pair_copula'].hfunc2(h_evals[mask].T)

        return h_evals, (h_pointers[:,0], h_pointers[:,1])
    
    def pdf(self, data: np.array)->np.array:
        density = 1 # This expands out to nd automatically if data is nd
        h_evals, h_points = self.__eval_h_functions(data)

        # for i, cop in enumerate(self.subtrees_np):
        #     density *= cop['pair_copula'].pdf(h_evals[h_points][i].T)

        for i, mask in enumerate(self.subtree_mask):
            if mask:
                density *= self.trees_np[i]['pair_copula'].pdf(h_evals[h_points][i].T)

        return density
    
    def cdf_numerical(self, data, n_points = 6):
        '''
        Numerical integration over all conditioned variables. This is more complex than it seems and infeasable in high dimensions,
        try Monte-Carlo Methods using Vinecop.simulate_conditional.
        '''
        
        ed_idxs = self.ed_set-1
        ing_idxs = self.conditioning_set-1
        print(ing_idxs)
        if len(ing_idxs) == 0:
            print("try cdf_mc")
            raise NotImplementedError
        elif len(ed_idxs) == 1:
            data_ing = data[:, ing_idxs]
            ed_idx = ed_idxs[0]
            data_ed = data[:, ed_idx]

            zero_to_data = np.vstack([
                np.linspace(1e-10, value, n_points)
                for value in data_ed
            ])
            print("zero to data :",zero_to_data)
            numer_inputs = np.repeat(data[:, None, :], n_points, axis=1)
            print(numer_inputs)
            numer_inputs[:, :, ed_idx] = zero_to_data
            print(numer_inputs)
            numer_inputs = numer_inputs.reshape(-1, data.shape[1])


            print(numer_inputs)
            y = self.pdf(numer_inputs).reshape(data.shape[0], n_points)
            print(y)

            return np.trapezoid(y, x=zero_to_data, axis=1)

        else:
            print("Not yet implemented, try cdf_mc")
            raise NotImplementedError
            data_ing = data[:, ing_idxs]
            eps = 1e-10

            zero_to_data = np.linspace(0, data[:,idx], n_points)
            numer_inputs = np.column_stack([zero_to_data, np.tile(data_ing, (n_points, 1))])
            print(numer_inputs.shape)
            #Need n x d x 300?

            y = self.pdf(numer_inputs)
            y = np.trapz(y, s_part)

            for idx in ed_idxs[1:]:
                # We must integrate up to data
                numerator = np.trapz(y, s_part)
            y = np.trapezoid(y, zero_to_data)

        return y
    
    def cdf_mc(self, data, n_samples = 100000):

        if len(self.conditioning_set)>0:
            print(self.conditioning_set)
            data_ing = data[:, self.conditioning_set-1]
            data_ed = data[:, self.ed_set-1]
            conds = np.zeros((data_ing.shape[0]*n_samples, data_ing.shape[1]))
            # How to parallelise/optimise this?
            for i, point in enumerate(data_ing):
                conds[i*n_samples: (i+1)*n_samples] = np.repeat([point], n_samples, axis=0)

            samples = self.vine.simulate_conditional(conds, True, num_threads=4)
            samples = samples.reshape((data.shape[0], n_samples, data.shape[1]))

            p = np.mean(np.all(np.less(samples[:, :, self.ed_set-1], data_ed[:, None, :]), axis=2), axis = 1)
            return p
        else:
            samples = self.vine.simulate(n_samples)
            p = np.mean(np.all(np.less(samples, data[:, None, :]), axis=2), axis = 1)
            return p
        
    

    

if __name__ == "__main__":
    #Specify pair-copulas
    dim = 4
    bicop = pv.Bicop(pv.bb1, 90, parameters=np.array([[1.0], [2.0]]))
    pcs = [[bicop, bicop, bicop], [bicop, bicop], [bicop]] #[bicop, bicop, bicop, bicop, bicop], [bicop, bicop, bicop, bicop], 
    # Specify R-vine matrix
    struct = pv.CVineStructure.from_dimension(d=dim)
    mat = np.array([[1, 1, 1, 1], 
                    [2, 2, 2, 0], 
                    [3, 3, 0, 0], 
                    [4, 0, 0, 0]])

    # Set-up a vine copula
    cop = pv.Vinecop.from_structure(structure=struct, pair_copulas=pcs)

    ord = cop.order


    u = cop.simulate(n=1000)# seeds=[1, 2, 3]
    #print(u)

    cop3 = pv.Vinecop(d=dim)
    controls = pv.FitControlsVinecop(family_set=[pv.families.bb1])
    controls.conditioning_set = [2,3,4]
    cop3.select(data=u, controls=controls)
    #cop3.plot()

    # print(cop3)
    # print(cop3.order)
    # print(cop3.matrix)
    trees = cop3.get_trees()


    u1 = np.expand_dims(np.linspace(0.2, 0.9, dim), axis=0)#,[.2,.3,.4,.5,.6,.7]
    u2 = np.expand_dims(np.linspace(0.4, 0.8, dim), axis=0)

   # u = np.repeat(u1, repeats=5, axis=0)
    u = np.vstack((u1,u2))

    u[0,0] = u[1,0] = 1

    print(u)

    v = np.array([[.5,.9,.9,.9]])
    condcop = conditional_vine_copula([2,3,4], cop3)
    print(condcop.pdf(v))

    print("starting cdf")
    print("Numerical 1d implementation:", condcop.cdf_mc(u))
    
    # print("My implementation value:", condcop.cdf_mc(u))


   
    #print("True cdf value:", cop3.cdf(u, N = 100000))



