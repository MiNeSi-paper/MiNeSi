import copy
import numpy as np
import sparse as sp

from .._backend import ARRAY_TYPES
from .._backend import cp, cps

def _load_params_to_gpu(params:dict) -> dict :
        """
        Internal method to load the parameters to the GPU.
        """
        params_gpu = copy.deepcopy(params)
        # Make all parameters arrays
        num_taxa, num_resources = params['C'].shape
        for key in ['r', 'tau', 'sigma_max', 'nhill', 'l', 'Rss'] :
            if not isinstance(params[key], np.ndarray) :
                params_gpu[key] = np.full((num_resources,), params[key])
        if not isinstance(params['g'], np.ndarray) :
            params_gpu['g'] = np.full((num_taxa,), params['g'])

        for key, value in params_gpu.items() :
            if isinstance(value, np.ndarray) :
                params_gpu[key] = cp.asarray(value)
            elif isinstance(value, sp.SparseArray) :
                if key == 'C' :
                    params_gpu[key] = cps.csr_matrix((cp.asarray(value.data, dtype=float), (cp.asarray(value.coords[0]), cp.asarray(value.coords[1]))), shape=value.shape)
                elif key == 'E' :   # cupy does not support fill values different from 0, so add the -1 and perform an additional sum in J_in
                    params_gpu[key] = cps.csr_matrix((cp.asarray(value.data, dtype=float)-1, (cp.asarray(value.coords[0]), cp.asarray(value.coords[1]))), shape=value.shape)
                else :
                    # Load tensor D as a flattened 2d sparse matrix (and transpose axis 1 and 2)
                    coords_x = cp.asarray(value.coords[1])
                    coords_y = cp.asarray(value.coords[0] * value.shape[1] + value.coords[2])
                    params_gpu[key] = cps.csr_matrix((cp.asarray(value.data, dtype=float), (coords_y, coords_x)), shape=(value.shape[0] * value.shape[2], value.shape[1]))
            elif isinstance(value, str) :
                params_gpu[key] = value
            
        return params_gpu  

def _compress_params(params:dict, dimensions:dict,
                     not_extinct_consumers:np.ndarray, not_extinct_resources:np.ndarray) -> dict :
    """
    Compress the model parameters based on the non-extinct consumers and resources.

    :param dimensions: A dictionary defining the dimensions of the parameters.
    :type dimensions: dict
    :param not_extinct_consumers: A boolean array indicating which consumers are to be considered in the community.
    :type not_extinct_consumers: np.ndarray
    :param not_extinct_resources: A boolean array indicating which resources are to be considered in the community.
    :type not_extinct_resources: np.ndarray
    :param params: The model parameters to compress.
    :type params: dict
    
    :return: A dictionary containing the compressed model parameters.
    :rtype: dict
    """
    params_compress = params    # Shallow copy, deep copy is done before invocation of this function
    M = len(not_extinct_resources)
    S = len(not_extinct_consumers)
    M_zip = np.sum(not_extinct_resources)
    S_zip = np.sum(not_extinct_consumers)

    if ('S','M','M') in dimensions.keys() :
        for item in dimensions[('S','M','M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S,M,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][:,not_extinct_resources,:][:,:,not_extinct_resources][not_extinct_consumers,:,:]
    if ('S','M') in dimensions.keys() :
        for item in dimensions[('S','M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_consumers,:][:,not_extinct_resources]
    if ('M','M') in dimensions.keys():
        for item in dimensions[('M','M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (M,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_resources,:][:,not_extinct_resources]
    if ('S','S') in dimensions.keys():
        for item in dimensions[('S','S')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S,S), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_consumers,:][:,not_extinct_consumers]
    if ('S',) in dimensions.keys():
        for item in dimensions[('S',)] :
            if item in params_compress.keys() :
                if isinstance(params_compress[item], ARRAY_TYPES) and params_compress[item].ndim == 1 :
                    assert len(params_compress[item]) == S, f'Invalid length for {item}. Please update dimensions dictionary with correct dimensions.'
                    params_compress[item] = params_compress[item][not_extinct_consumers]
                elif isinstance(params_compress[item], (int, float)) :
                    params_compress[item] = np.full((S_zip,), params_compress[item])
    if ('M',) in dimensions.keys():
        for item in dimensions[('M',)] :
            if item in params_compress.keys() :
                if isinstance(params_compress[item], ARRAY_TYPES) and params_compress[item].ndim == 1 :
                    assert len(params_compress[item]) == M, f'Invalid length for {item}. Please update dimensions dictionary with correct dimensions.'
                    params_compress[item]=params_compress[item][not_extinct_resources]
                elif isinstance(params_compress[item], (int, float)) :
                    params_compress[item] = np.full((M_zip,), params_compress[item])

    return params_compress

def _compress_params_cupy(params:dict, dimensions:dict,
                          not_extinct_consumers:np.ndarray, not_extinct_resources:np.ndarray) -> dict :
    params_compress = params    # Shallow copy, deep copy is done before invocation of this function
    idx_consumers = np.where(not_extinct_consumers)[0]
    idx_resources = np.where(not_extinct_resources)[0]
    S = len(not_extinct_consumers)
    M = len(not_extinct_resources)

    # Add the flattened D shape
    dimensions.update({('SxM', 'M') : ['D']})

    if ('SxM', 'M') in dimensions.keys() :
        for item in dimensions[('SxM', 'M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S*M,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                rows = np.repeat(idx_consumers * M, len(idx_resources)) + np.tile(idx_resources, len(idx_consumers))
                params_compress[item] = params_compress[item][:, idx_resources][rows, :]
    if ('S','M') in dimensions.keys() :
        for item in dimensions[('S','M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_consumers,:][:,not_extinct_resources]
    if ('M','M') in dimensions.keys():
        for item in dimensions[('M','M')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (M,M), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_resources,:][:,not_extinct_resources]
    if ('S','S') in dimensions.keys():
        for item in dimensions[('S','S')] :
            if item in params_compress.keys() :
                assert params_compress[item].shape == (S,S), f'Invalid shape for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_consumers,:][:,not_extinct_consumers]
    if ('S',) in dimensions.keys():
        for item in dimensions[('S',)] :
            if item in params_compress.keys() :
                assert len(params_compress[item]) == S, f'Invalid length for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item] = params_compress[item][not_extinct_consumers]
    if ('M',) in dimensions.keys():
        for item in dimensions[('M',)] :
            if item in params_compress.keys() :
                assert len(params_compress[item]) == M, f'Invalid length for {item}. Please update dimensions dictionary with correct dimensions.'
                params_compress[item]=params_compress[item][not_extinct_resources]
    
    return params_compress