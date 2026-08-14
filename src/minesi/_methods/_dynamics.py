import logging
from typing import Callable, Optional

import numpy as np
import sparse as sp

from .._backend import cp, cps

def ensure_dense(arr) :
    return getattr(arr, 'todense', lambda : arr)()

_opt_intake = {'linear' : lambda R,params : params['C'] * R,
               'monod' : lambda R,params : params['C'] * R / (1 + params['C'] * R / params['sigma_max']),
               'hill' : lambda R,params : (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])
              }

def sigma(R, params) :
    v_in = _opt_intake[params['intake']](R, params)
    idx = ensure_dense((np.sum(v_in, axis=0) > R) & (R > 0))    # resources for which the intake exceeds availability
    scale = R.copy()
    scale[idx] = ensure_dense(np.sum(v_in[:, idx], axis=0))
    scale[scale == 0] = 1.
    v_in = v_in * (R / scale)
    return v_in

_opt_reg = {'independent' : lambda R,params : 1.,
            'limiting' : lambda R,params : np.where(params['C']*R==0, 0, np.min(np.where(params['C']*R==0, np.inf, params['C']*R), axis=1, keepdims=True) / params['C']*R),
            'mass' : lambda R,params : ((params['C']*R ** params['nreg']).T / np.sum(params['C']*R ** params['nreg'], axis=1)).T
           }

def u(R, params) :
    return _opt_reg[params['regulation']](R, params)

_opt_supply = {'off' : lambda R,params: 0.,
               'external' : lambda R,params : (params['Rss'] - R) / params['tau'],
               'self-renewing' : lambda R,params : params['r'] * R * (params['Rss'] - R),
               'predator' : lambda R,params : params['r'] * R * (params['Rss'] - R) - params['u'] * R
              } 

def h(R, params) :
    return _opt_supply[params['supply']](R, params)

_opt_cost = {'off' : lambda cost,params : params['m_max'] - params['m_d'],
             'arctan' : lambda cost,params : params['m_max'] * (np.arctan(cost) * 2 / np.pi),
             'log' : lambda cost,params : params['m_max'] * np.log(cost + 1),
             'linear' : lambda cost,params : params['m_max'] * cost
             }

def _dydt(t, y, params, S) :
    v_in = lambda R,params : u(R, params) * sigma(R, params)
    J_in = lambda v_in_array,params : params['E'] * v_in_array
    v_out = lambda J_in_array,params : params['l'] * np.einsum('bmn, bn -> bm', params['D'], J_in_array) / np.absolute(params['E'])
    J_growth = lambda J_in_array,params : (1 - params['l']) * J_in_array

    def dNdt(N, J_in_array, params) :
        dN = params['g'] * N * (np.sum(J_growth(J_in_array, params), axis=1) - params['m'])
        return dN
    def dRdt(N, R, v_in_array, J_in_array, params) :
        return h(R, params) - (v_in_array.T).dot(N) + ((v_out(J_in_array, params)).T).dot(N)
    
    y[y < 0] = 0.
    v_in_array = v_in(y[S:], params)
    J_in_array = J_in(v_in_array, params)
    # BUG there is a bug where some times one of dNdt or dRdt returns a sparse array instead that a numpy array. This happens when compression makes the
    # vector of length 1. In this case the sum of a 1 len sparse array and a 1 len numpy array stays sparse. Adding ensure_dense fixes the issue (performance issue?)
    return np.hstack([ensure_dense(dNdt(y[:S], J_in_array, params)),
                      ensure_dense(dRdt(y[:S], y[S:], v_in_array, J_in_array, params))])

def _dydt_cp(t, y, params, S) :
    """
    Dense RHS of the state equations for the MicroCRM model, implemented in a way that is compatible with GPU acceleration using CuPy.
    """
    def sigma(R, params) :
        if params['intake'] == 'linear' :
            return params['C'] * R
        elif params['intake'] == 'monod' :
            return params['C'] * R / (1 + params['C'] * R / params['sigma_max'])
        elif params['intake'] == 'hill' :
            return (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])
    
    def u(R, params) :
        if params['regulation'] == 'independent' :
            return cp.ones_like(R)
        elif params['regulation'] == 'mass' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the CuPy solver of the MicroCRM model.")
        elif params['regulation'] == 'limiting' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the CuPy solver of the MicroCRM model.")
        
    def h(R, params) :
        if params['supply'] == 'off' :
            return 0.
        elif params['supply'] == 'external' :
            return (params['Rss'] - R) / params['tau']
        elif params['supply'] == 'self-renewing' :
            return params['r'] * R * (params['Rss'] - R)

    def v_in(R, params) :
        return sigma(R, params)
    def J_in(v_in_array, params) :
        return params['E'] * v_in_array
    def v_out(J_in_array, params) :
        return params['l'] * cp.einsum('bmn, bn -> bm', params['D'], J_in_array) / cp.absolute(params['E'])
    def J_growth(J_in_array, params) :
        return J_in_array * (1 - params['l'])
    
    def dNdt(N, J_in_array, params) :
        return params['g'] * N * (J_growth(J_in_array, params).sum(axis=1) - params['m'])
    def dRdt(N, R, v_in_array, J_in_array, params) :
        return h(R, params) - v_in_array.T @ N + v_out(J_in_array, params).T @ N

    y = cp.asarray(y)
    y[y < 0] = 0.
    N = y[:S]
    R = y[S:]
    v_in_array = v_in(R, params)
    J_in_array = J_in(v_in_array, params)
    return cp.hstack([dNdt(N, J_in_array, params),
                      dRdt(N, R, v_in_array, J_in_array, params)]).get()

def _dydt_cps(t, y, params, S) :
    """
    Sparse RHS of the state equations for the MicroCRM model, implemented in a way that is compatible with GPU acceleration using CuPy and sparse matrices.
    """
    def sigma(R, params) :
        R_diag = cps.diags(R)
        if params['intake'] == 'linear' :
            return params['C'] * R_diag
        elif params['intake'] == 'monod' :
            # params['C'] * R / (1 + params['C'] * R / params['sigma_max'])
            prod = params['C'] * R_diag
            den = prod.multiply(1 / params['sigma_max'])
            den.data = 1 + den.data
            prod.data = prod.data / den.data
            return prod
        elif params['intake'] == 'hill' :
            return (params['C'] * R_diag) ** params['nhill'] / (1 + (params['C'] * R_diag) ** params['nhill'] / params['sigma_max'])
    
    def u(R, params) :
        if params['regulation'] == 'independent' :
            return cp.ones_like(R)
        elif params['regulation'] == 'mass' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the CuPy solver of the MicroCRM model.")
        elif params['regulation'] == 'limiting' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the CuPy solver of the MicroCRM model.")
        
    def h(R, params) :
        if params['supply'] == 'off' :
            return 0.
        elif params['supply'] == 'external' :
            return (params['Rss'] - R) / params['tau']
        elif params['supply'] == 'self-renewing' :
            return params['r'] * R * (params['Rss'] - R)

    def v_in(R, params) :
        return sigma(R, params)
    def J_in(v_in_array, params) :
        return v_in_array.multiply(params['E']) + v_in_array
    def v_out(J_in_array_flat, params) :
        return J_in_array_flat @ params['D'] * cps.diags(params['l'])   # division by E is not needed since sparse implementation supports only constant energy conversion coefficients
    def J_growth(J_in_array, params) :
        return J_in_array * cps.diags(1 - params['l'])
    
    def dNdt(N, J_in_array, params) :
        return params['g'] * N * (J_growth(J_in_array, params).sum(axis=1).ravel() - params['m'])
    def dRdt(N, R, v_in_array, J_in_array_flat, params) :
        return h(R, params) - v_in_array.T @ N + v_out(J_in_array_flat, params).T @ N

    y = cp.asarray(y)
    y[y < 0] = 0.
    N = y[:S]
    R = y[S:]
    v_in_array = v_in(R, params)
    J_in_array = J_in(v_in_array, params)
    J_in_array_coo = J_in_array.tocoo()
    cols = J_in_array_coo.col + (J_in_array_coo.row * J_in_array_coo.shape[1])
    J_in_array_flat = cps.csr_matrix((J_in_array_coo.data, (J_in_array_coo.row, cols)), shape=(J_in_array.shape[0], J_in_array.shape[0] * J_in_array.shape[1]))
    return cp.hstack([dNdt(N, J_in_array, params),
                      dRdt(N, R, v_in_array, J_in_array_flat, params)]).get()

def _make_micrm(model_params:dict,
                logger:Optional[logging.Logger]=None) -> dict :
    """
    Make the dynamics of the system based on the MicroCRM model.
    
    :return: A callable representing the RHS of the MicroCRM state equations.
    :rtype: Callable
    """
    # Set model parameters
    S, M = model_params['C'].shape
    
    # FIXME this could be bugged
    def verify_likage(params) :
        if np.isscalar(model_params['sigma_max']) :
            params['sigma_max'] = np.full(shape=(M,), fill_value=params['sigma_max'], dtype=np.float64)
        if np.isscalar(model_params['l']) :
            params['l'] = np.full(shape=(M,), fill_value=params['l'], dtype=np.float64)

        l_max_array = np.zeros(shape=(S,M))
        flag_viable = False
        for i in range(S-1) :   # -1 to skip the env node
            consumed = np.where(params['C'][i, :] > 0)[0]
            non_toxic = np.where(ensure_dense(params['E'][i, :] > 0))[0]
            consumed = np.intersect1d(consumed, non_toxic)
            for r in consumed :
                others = np.setdiff1d(consumed, r)
                l_max_array[i, r] = 1 + (np.sum((1 - params['l'][others]) * params['E'][i, others] * params['sigma_max'][others]) - params['m'][i]) / (params['E'][i, r] * params['sigma_max'][r])
                if params['l'][r] > l_max_array[i, r] :
                    params['l'][r] = l_max_array[i, r] * 0.99
                    logger.info(f"Taxon N{i} not viable, changing l(M{r}) to: {l_max_array[i, r] * 0.99:.2f}")
                    flag_viable = True
        if np.any(l_max_array < 0) and logger is not None :
            logger.warning(f"Maximum likage fraction is negative for some taxa. Making no changes, note though that some taxa will not be able to survive.")
        if flag_viable and logger is not None :
            logger.warning(f"Some resources have too high likage fraction to have viable growth for some taxa (set verbose=True in the Experiment to see more details).")
        return None

    # compute :
        # toxic_mask : boolean mask for toxic resources
        # nne : number of resources that are toxic for each taxa
        # nnz_D : number of nonzero elements in each taxa row of D
        # nnz_C : number of nonzero elements in each taxa row of C
    if isinstance(model_params['E'], sp.SparseArray) :
        toxic_mask = sp.any(model_params['E'] < 0, axis=0).todense()
        nne = sp.sum(model_params['E'] < 0, axis=1).todense()
        nnz_D = np.bincount(model_params['D'].coords[0], minlength=S)
        nnz_C = np.bincount(model_params['C'].coords[0], minlength=S)
    else :
        toxic_mask = np.any(model_params['E'] < 0, axis=0)
        nne = np.sum(model_params['E'] < 0, axis=1)
        nnz_D = np.count_nonzero(model_params['D'], axis=(1, 2))
        nnz_C = np.count_nonzero(model_params['C'], axis=1)

    # Add metabolic cost: nonzero entries in C and D represent a cost, negative elements in E dicrease the cost
    # because the taxa does not incour in the cost of resistance (2* because there is also the element in C)
    k = nnz_D + nnz_C - 2*nne
    k = np.where(k < 0, 0, k)
    model_params['m'] = _opt_cost[model_params['cost']](k, model_params) + model_params['m_d']

    # Check if the likeage is viable
    if model_params['intake'] != 'linear' :
        verify_likage(model_params)
        #max_in[-1, 0] = 1.                                # Safe for the env node that may have no resources consumed
        #max_viable_likeage = 1 - model_params['m'] / np.sum(max_in, axis=1)
        #idx_likeage = model_params['l'] > max_viable_likeage
        #if np.any(max_viable_likeage < 0) :
        #    logger.warning(f"Maximum viable likeage is negative for some taxa. Making no changes, note though that some taxa will not be able to survive.")
        #elif np.any(idx_likeage) :
        #    model_params['l'] = np.full(shape=(M,), fill_value=model_params['l'])  # if l is a scalar make it an array
        #    logger.warning(f"Some resources have too high likage fraction to have viable growth for some taxa. Setting <l> to the maximum viable likeage <{max_viable_likeage[idx_likeage]}>.")
        #    model_params['l'][idx_likeage] = max_viable_likeage[idx_likeage] * 0.99  # set to 99% of the maximum viable likeage
    
    # If the Rss is a scalar, make it an array
    if np.isscalar(model_params['Rss']) :
        model_params['Rss'] = np.full(shape=(M,), fill_value=model_params['Rss'], dtype=np.float64)
        model_params['Rss'][toxic_mask] = 0

    return model_params

def _make_LV(model_params:dict) -> Callable:
    """
    Make the dynamics of the system based on the Lotka Volterra model.
    
    :return: A callable representing the RHS of the Lotka Volterra state equations.
    :rtype: Callable
    """
    pass

"""
def _dydt(t, y, params, S) :

    def ensure_dense(arr) :
        return getattr(arr, 'todense', lambda : arr)()
    
    # Define RHS
    ## Define auxiliary functions
    def sigma(R, params) :
        opt = {'linear' : lambda R,params : params['C'] * R,
               'monod' : lambda R,params : params['C'] * R / (1 + params['C'] * R / params['sigma_max']),
               'hill' : lambda R,params : (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])}
        v_in = opt[params['intake']](R, params)
        idx = ensure_dense((np.sum(v_in, axis=0) > R) & (R > 0))    # resources for which the intake exceeds availability
        scale = R.copy()
        scale[idx] = ensure_dense(np.sum(v_in[:, idx], axis=0))
        scale[scale == 0] = 1.
        v_in = v_in * (R / scale)
        return v_in
    u = {'independent' : lambda x,params : 1.,
         'limiting' : lambda x,params : np.where(x==0, 0, np.min(np.where(x==0, np.inf, x), axis=1, keepdims=True) / x),
         'energy' : lambda x,params : (((params['w'] * x) ** params['nreg']).T / np.sum((params['w'] * x) ** params['nreg'], axis=1)).T,
         'mass' : lambda x,params : ((x ** params['nreg']).T / np.sum(x ** params['nreg'], axis=1)).T
        }
    h = {'off' : lambda R,params: 0.,
         'external' : lambda R,params : (params['Rss'] - R) / params['tau'],
         'self-renewing' : lambda R,params : params['r'] * R * (params['Rss'] - R),
         'predator' : lambda R,params : params['r'] * R * (params['Rss'] - R) - params['u'] * R
         }

    ## Define fluxes
    # NOTE as implemented now the limiting regulation is not exactly the Leibig law since the regulation factors are not computed on the actual
    # inward fluxes but on the potential ones before applying sigma. This is done to avoid circular dependencies.
    v_in = lambda R,params : u[params['regulation']](params['C']*R,params) * sigma(R, params)
    J_in = lambda v_in_array,params : params['E'] * params['w'] * v_in_array
    v_out = lambda v_in_array,params : params['l'] * np.sum(np.transpose(params['D'], axes=(0, 2, 1)) * (params['w'] * v_in_array)[:, :, np.newaxis], axis=1) / params['w']
    J_growth = lambda J_in_array,params : (1 - params['l']) * J_in_array

    def dNdt(N, J_in_array, params) :
        dN = N * (params['g'] * np.sum(J_growth(J_in_array, params), axis=1) - params['m'])
        #idx = (N + dN) < 0 # NOTE this code seams useless
        #dN[idx] = -N[idx]
        return dN
    def dRdt(N, R, v_in_array, params) :
        return h[params['supply']](R, params) - (v_in_array.T).dot(N) + ((v_out(v_in_array, params)).T).dot(N)
    
    y[y < 0] = 0.
    v_in_array = v_in(y[S:], params)
    J_in_array = J_in(v_in_array, params)
    return np.hstack([dNdt(y[:S], J_in_array, params),
                      dRdt(y[:S], y[S:], v_in_array, params)])
                    
class MicroCRM(exq.Module) :
    # Dynamic arguments (jnp.arrays)
    C : jnp.ndarray
    D : jnp.ndarray
    E : jnp.ndarray
    g : jnp.ndarray
    m : jnp.ndarray
    Rss : jnp.ndarray
    r : jnp.ndarray
    tau : jnp.ndarray
    sigma_max : jnp.ndarray
    nhill : jnp.ndarray
    l : jnp.ndarray

    # Static arguments
    S : int = exq.field(static=True)
    opts : tuple = exq.field(static=True)

    def sigma(self, R, intake) :
        if intake == 'linear' :
            return self.C * R
        elif intake == 'monod' :
            return self.C * R / (1 + self.C * R / self.sigma_max)
        elif intake == 'hill' :
            return (self.C * R) ** self.nhill / (1 + (self.C * R) ** self.nhill / self.sigma_max)
    
    def u(self, R, reg) :
        if reg == 'independent' :
            return jnp.ones_like(R)
        elif reg == 'mass' :
            return ((self.C * R ** self.nhill).T / jnp.sum(self.C * R ** self.nhill, axis=1)).T
        elif reg == 'limiting' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the JAX version of the MicroCRM model.")
        
    def h(self, R, supply) :
        if supply == 'off' :
            return 0.
        elif supply == 'external' :
            return (self.Rss - R) / self.tau
        elif supply == 'self-renewing' :
            return self.r * R * (self.Rss - R)
        
    def v_in(self, R) :
        return self.u(R, self.opts[0]) * self.sigma(R, self.opts[1])
    def J_in(self, v_in_array) :
        return self.E * v_in_array
    def v_out(self, J_in_array) :
        return self.l * jax.lax.dot_general(self.D, J_in_array, dimension_numbers=(((2,), (1,)), ((0), (0))))
    def J_growth(self, J_in_array) :
        return (1 - self.l) * J_in_array
    
    def dNdt(self, N, J_in_array) :
        dN = self.g * N * (self.J_growth(J_in_array).sum(axis=1) - self.m)
        return dN
    def dRdt(self, N, R, v_in_array, J_in_array) :
        return self.h(R, self.opts[2]) - v_in_array.T @ N + self.v_out(J_in_array).T @ N
    
    def __call__(self, t, y, args) :
        N = y[:self.S]
        R = y[self.S:]
        v_in_array = self.v_in(R)
        J_in_array = self.J_in(v_in_array)
        return jnp.hstack([self.dNdt(N, J_in_array),
                           self.dRdt(N, R, v_in_array, J_in_array)])

if False :    
class MicroCRM_sp(exq.Module) :
    # Dynamic arguments (sparse arrays)
    C : jsp.BCOO
    D : jsp.BCOO
    E : jsp.BCOO
    g : jnp.ndarray
    m : jnp.ndarray
    Rss : jnp.ndarray
    r : jnp.ndarray
    tau : jnp.ndarray
    sigma_max : jnp.ndarray
    nhill : jnp.ndarray
    l : jnp.ndarray

    # Static arguments
    S : int = exq.field(static=True)
    opts : tuple = exq.field(static=True)

    def sigma(self, R, intake) :
        if intake == 'linear' :
            return self.C * R
        elif intake == 'monod' :
            return self.C * R / (1 + self.C * R / self.sigma_max)
        elif intake == 'hill' :
            return (self.C * R) ** self.nhill / (1 + (self.C * R) ** self.nhill / self.sigma_max)
    
    def u(self, R, reg) :
        if reg == 'independent' :
            return jnp.ones_like(R)
        elif reg == 'mass' :
            return ((self.C * R ** self.nhill).T / jnp.sum(self.C * R ** self.nhill, axis=1)).T
        elif reg == 'limiting' :
            raise NotImplementedError("Limiting regulation is not implemented yet in the JAX version of the MicroCRM model.")
        
    def h(self, R, supply) :
        if supply == 'off' :
            return 0.
        elif supply == 'external' :
            return (self.Rss - R) / self.tau
        elif supply == 'self-renewing' :
            return self.r * R * (self.Rss - R)
        
    def v_in(self, R) :
        return self.u(R, self.opts[0]) * self.sigma(R, self.opts[1])
    def J_in(self, v_in_array) :
        return self.E * v_in_array
    def v_out(self, J_in_array) :
        return self.l * (self.D.transpose((0, 2, 1)) * J_in_array[:, :, None]).sum(axis=1)
    def J_growth(self, J_in_array) :
        return (1 - self.l) * J_in_array
    
    def dNdt(self, N, J_in_array) :
        dN = self.g * N * (self.J_growth(J_in_array).sum(axis=1).todense() - self.m)
        return dN
    def dRdt(self, N, R, v_in_array, J_in_array) :
        return self.h(R, self.opts[2]) - v_in_array.T @ N + self.v_out(J_in_array).T @ N
    
    def __call__(self, t, y, args) :
        N = y[:self.S]
        R = y[self.S:]
        v_in_array = self.v_in(R)
        J_in_array = self.J_in(v_in_array)
        return jnp.hstack([self.dNdt(N, J_in_array),
                           self.dRdt(N, R, v_in_array, J_in_array)])
"""