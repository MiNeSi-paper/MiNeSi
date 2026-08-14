import logging
from typing import Optional

import math
import numpy as np

from .._utils._loader import _load_preset, _load_copy_number_db

def _generate_libsize(method:str, preset:str,
                      abundance_matrix:np.ndarray,
                      logger:Optional[logging.Logger]=None,
                      rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    Generate library sizes for the samples based on the preset file.
    """
    METHODS = ["interpolate", "sampling"]
    df = _load_preset(preset)
    libsizes_raw = df['libsize'].dropna().values
    intensities_raw = df['intensity'][~df['variability'].isna()]
    n_samples = abundance_matrix.shape[1]

    # Sample the raw intensities from the preset file
    match method :
        case "sampling" :
            new_libsizes = rng.choice(libsizes_raw, size=n_samples, replace=True)
        case "interpolate" :
            if n_samples <= len(libsizes_raw) :
                new_libsizes = rng.choice(libsizes_raw, size=n_samples, replace=False)
            else :
                hist, bin_edges = np.histogram(libsizes_raw, bins='auto')
                prob = hist / len(libsizes_raw)

                new_libsizes = np.vectorize(lambda x: rng.uniform(low=bin_edges[x], high=bin_edges[x+1]))(rng.choice(range(len(bin_edges) - 1), size=n_samples - len(libsizes_raw), p=prob, replace=True))
                new_libsizes = np.append(libsizes_raw, new_libsizes)
                new_libsizes = rng.choice(new_libsizes, size=len(new_libsizes))
        case _ :
            raise ValueError(f"Method <{method}> not recognized. Please choose one of {METHODS}.")

    # Scale the new libsizes based on the final abundance 
    new_libsizes = np.round(new_libsizes * (np.sum(abundance_matrix, axis=0) / np.sum(intensities_raw))).astype(int)

    # Scale the raw librisizes if the abundances were initialized from a preset file
    #if not np.all(taxa_names == 'NP') :
    #    intensities = np.vectorize(lambda x: intensities_raw[x] if x in intensities_raw.index else 0)(taxa_names)
    #    new_libsizes = np.round(new_libsizes * (np.sum(intensities, axis=0) / np.sum(intensities_raw))).astype(int)
    #else :
    #    new_libsizes = np.round(new_libsizes).astype(int)

    return new_libsizes

def _simulate_rescaling(abund_matrix:np.ndarray, rescale_to:int,
                        method:str,
                        method_params:dict,
                        logger:Optional[logging.Logger]=None,
                        rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    Rescale the abundances in the matrix to a given number of amplicons.
    """
    METHODS = ["uniform", "copy_number"]
    match method :
        case "uniform" :
            pass
        case "copy_number" :
            assert 'db_name' in method_params.keys(), r"<db_name> Name of the database to use for the copy number not provided, please provide a value for <db_name> \
                                                       i.e., _simulate_rescaling(..., method_params= \{'db_name':<str>, ...\}, ...)"
            prob, bins = _load_copy_number_db(db_name=method_params['db_name'], prob=True)
            factors = rng.choice(bins[:-1], size=(abund_matrix.shape[0], 1), replace=True, p=prob)
            abund_matrix = abund_matrix * factors
        case _ :
            raise ValueError(f"Method <{method}> not implemented. Please choose one from: {METHODS}.")
        
    colsum = np.sum(abund_matrix, axis=0)
    colsum[colsum == 0] = 1
    scaled_abund_matrix = (abund_matrix * (rescale_to / colsum)).astype(np.int64)

    if np.isscalar(rescale_to):
        rescale_to = np.repeat(rescale_to, scaled_abund_matrix.shape[1])
    # Correct rounding
    for i in range(scaled_abund_matrix.shape[1]) :
        # If vector of all zeros no correction possible
        if np.sum(scaled_abund_matrix[:, i]) == 0 :
            continue
        else :
            diff_lib = np.sum(scaled_abund_matrix[:, i]) - rescale_to[i]
            # If the colsum is lower than the libsize add +1 to the most abbundant taxa
            if diff_lib < 0 :
                ind_mod = np.argsort(scaled_abund_matrix[:, i])[-math.ceil(abs(diff_lib)):]
                scaled_abund_matrix[ind_mod, i] += 1
            # If the colsum is higher than the libsize subtract -1 from the most abbundant taxa
            elif diff_lib > 0 :
                ind_mod = np.argsort(scaled_abund_matrix[:, i])[-math.ceil(abs(diff_lib)):]
                scaled_abund_matrix[ind_mod, i] -= 1
    scaled_abund_matrix = scaled_abund_matrix.astype(np.int64)

    return scaled_abund_matrix

def _simulate_hypeold(vector:np.ndarray, libsize:int, digits:int,
                      logger:Optional[logging.Logger]=None,
                      rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    This is the core function to simulate sequencing. It uses the hypergeometric distribution to simulate the sequencing of a given vector.
    """
    ind_zero = np.where(vector == 0)[0]        # ind_zero where input abundance is 0
    ind_non_zero = np.where(vector != 0)[0]    # ind_non_zero where input abundance is not 0
    if len(ind_zero) > 0 :
        vector_mod = np.delete(vector, ind_zero)
    else:
        vector_mod = vector

    cumulative = np.cumsum(vector_mod)
    count = np.zeros(shape=(len(vector),), dtype=np.int64)
    if len(cumulative) > 0 :
        index = rng.integers(0, 10**digits, size=libsize)
        index = index[index < cumulative[-1]]

        while len(np.unique(index)) < libsize :
            index = np.unique(index)
            new_index = rng.integers(0, 10**digits, size=libsize - len(index))
            new_index = new_index[new_index < cumulative[-1]]
            index = np.concatenate((index, new_index))

        check = np.searchsorted(cumulative, index, side='left')
        to_change_idx, to_change_counts = np.unique(check, return_counts=True)
        count[ind_non_zero[to_change_idx]] = to_change_counts

    else :
        logger.warning('The sample is empty, the community died out. Returning an all-zero vector.')
    
    return count.astype(np.int64)

def _simulate_hyper(abund_matrix:np.ndarray, libsizes:np.ndarray, total:int,
                    logger:Optional[logging.Logger]=None,
                    rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    Simulate the sequencing of an abundance matrix using the hypergeometric distribution.

    :param abund_matrix: 2D numpy array of shape (num_taxa, num_samples) representing the abundance matrix.
    :param libsizes: 1D numpy array of shape (num_samples,) representing the library sizes for each sample.
    :param total: Total number of amplicons in each sample.
    """
    count_matrix = np.zeros_like(abund_matrix, dtype=np.int64)
    for i in range(abund_matrix.shape[1]) :                     # iterate over samples
        ind_zero = np.where(abund_matrix[:, i] == 0)[0]         # ind_zero where input abundance is 0
        ind_non_zero = np.where(abund_matrix[:, i] != 0)[0]     # ind_non_zero where input abundance is not 0
        if len(ind_zero) > 0 :
            vector = np.delete(abund_matrix[:, i], ind_zero)
        else :
            vector = abund_matrix[:, i]
        
        if len(vector) == 0 :                                   # if the samples contains only zeros
            logger.warning(f'Sample {i} is empty, the community died out. Returning an all-zero vector.')
        elif np.sum(vector) < libsizes[i] :                     # if the number of amplicons in the sample is less than the library size
            count_matrix[ind_non_zero, i] = vector
            logger.warning(f'The number of amplicons in the {i+1} are less than the required library size (meaning that all the amplicons in the sample were sequenced).')
        else :
            # TODO this can give an error if the vector is too large (not been able to repoduce it)
            extractions = rng.choice(ind_non_zero, size=libsizes[i], replace=True, p=(vector / total))
            taxa, counts = np.unique_counts(extractions)
            count_matrix[taxa, i] = counts

    return count_matrix